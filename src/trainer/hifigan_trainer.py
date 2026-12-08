"""GAN training, experiment logging and resumable checkpoints."""

import itertools
import os
import random
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from src.loss.hifigan import GeneratorLoss, discriminator_loss


class HiFiGANTrainer:
    def __init__(self, config, dataloaders, device, writer=None):
        self.config = config
        self.dataloaders = dataloaders
        self.device = torch.device(device)
        self.writer = writer
        if config.dataloader.num_workers != 0:
            raise ValueError("resumable training requires dataloader.num_workers=0")
        if config.generator.hop_length != config.mel.hop_length:
            raise ValueError("generator and mel hop_length must match")
        self.generator = instantiate(config.generator).to(self.device)
        self.mpd = instantiate(config.mpd).to(self.device)
        self.msd = instantiate(config.msd).to(self.device)
        self.discriminators = (self.mpd, self.msd)
        self.criterion = GeneratorLoss(
            instantiate(config.mel), config.loss.feature_weight, config.loss.mel_weight
        ).to(self.device)
        self.optimizer_g = instantiate(config.optimizer_g, params=self.generator.parameters())
        self.optimizer_d = instantiate(
            config.optimizer_d,
            params=itertools.chain(self.mpd.parameters(), self.msd.parameters()),
        )
        self.scheduler_g = instantiate(config.scheduler_g, optimizer=self.optimizer_g)
        self.scheduler_d = instantiate(config.scheduler_d, optimizer=self.optimizer_d)
        self.epoch = 0  # Last completed epoch.
        self.batch_in_epoch = 0  # Completed batches in the next epoch.
        self.global_step = 0
        self.last_media = None

    def train_step(self, batch):
        self.generator.train()
        for discriminator in self.discriminators:
            discriminator.train()
        real = batch["audio"].to(self.device)
        mel = batch["mel"].to(self.device)
        self.optimizer_g.zero_grad(set_to_none=True)
        self.optimizer_d.zero_grad(set_to_none=True)
        fake = self.generator(mel)
        d_loss = discriminator_loss(self.discriminators, real, fake)["loss"]
        if not torch.isfinite(d_loss):
            raise FloatingPointError("non-finite discriminator loss")
        d_loss.backward()
        self.optimizer_d.step()
        self.optimizer_d.zero_grad(set_to_none=True)

        # GeneratorLoss freezes discriminator parameters and performs fresh forwards.
        losses = self.criterion(self.discriminators, real, fake)
        if not all(torch.isfinite(value) for value in losses.values()):
            raise FloatingPointError("non-finite generator loss")
        losses["loss"].backward()
        self.optimizer_g.step()
        self.global_step += 1
        self.last_media = (real[:1].detach(), fake[:1].detach())
        return {"d_loss": d_loss.detach(), **{k: v.detach() for k, v in losses.items()}}

    def _log_scalars(self, values, mode):
        if self.writer is None:
            return
        self.writer.set_step(self.global_step, mode)
        self.writer.add_scalars({name: float(value) for name, value in values.items()})
        self.writer.add_scalars({
            "global_step": self.global_step,
            "lr_generator": self.optimizer_g.param_groups[0]["lr"],
            "lr_discriminator": self.optimizer_d.param_groups[0]["lr"],
        })

    @torch.no_grad()
    def _log_media(self):
        if self.writer is None or self.last_media is None:
            return
        self.writer.set_step(self.global_step, "train")
        for name, audio in zip(("real", "generated"), self.last_media):
            self.writer.add_audio(name, audio[0].cpu(), sample_rate=self.config.mel.sample_rate)
            mel = self.criterion.mel_transform(audio.squeeze(1))[0].cpu()
            normalized = (mel - mel.min()) / (mel.max() - mel.min()).clamp_min(1e-8)
            image = (normalized.flip(0).numpy() * 255).astype(np.uint8)
            self.writer.add_image(f"mel_{name}", image)

    def _epoch_loader(self, epoch):
        """Use epoch-derived order and per-item crop seeds without consuming global RNG."""
        loader = self.dataloaders["train"]
        dataset = loader.dataset
        dataset.set_epoch(epoch, self.config.trainer.seed)
        order_gen = torch.Generator().manual_seed(self.config.trainer.seed + epoch)
        order = torch.randperm(len(dataset), generator=order_gen).tolist()
        size = loader.batch_size
        batches = [order[i:i + size] for i in range(0, len(order), size)]
        if loader.drop_last and batches and len(batches[-1]) != size:
            batches.pop()
        if self.batch_in_epoch > len(batches):
            raise ValueError("checkpoint position exceeds epoch length")
        # A separate generator prevents DataLoader iterator setup changing model RNG.
        loader_gen = torch.Generator().manual_seed(self.config.trainer.seed + epoch + 1000000)
        return DataLoader(dataset, batch_sampler=batches[self.batch_in_epoch:],
                          collate_fn=loader.collate_fn, num_workers=0, generator=loader_gen)

    @torch.no_grad()
    def validate(self):
        self.generator.eval()
        for discriminator in self.discriminators:
            discriminator.eval()
        totals = {}
        count = 0
        for batch in self.dataloaders["val"]:
            real = batch["audio"].to(self.device)
            fake = self.generator(batch["mel"].to(self.device))
            losses = self.criterion(self.discriminators, real, fake)
            d_loss = discriminator_loss(self.discriminators, real, fake)["loss"]
            values = {"d_loss": d_loss, **losses}
            if not all(torch.isfinite(value) for value in values.values()):
                raise FloatingPointError("non-finite validation loss")
            for name, value in values.items():
                totals[name] = totals.get(name, 0.0) + value.item() * real.size(0)
            count += real.size(0)
        if not count:
            raise ValueError("validation loader is empty")
        return {name: value / count for name, value in totals.items()}

    def _split_ids(self):
        return {name: list(loader.dataset.ids) for name, loader in self.dataloaders.items()}

    def save_checkpoint(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "version": 2,
            "generator": self.generator.state_dict(), "mpd": self.mpd.state_dict(),
            "msd": self.msd.state_dict(),
            "optimizer_g": self.optimizer_g.state_dict(), "optimizer_d": self.optimizer_d.state_dict(),
            "scheduler_g": self.scheduler_g.state_dict(), "scheduler_d": self.scheduler_d.state_dict(),
            "epoch": self.epoch, "batch_in_epoch": self.batch_in_epoch,
            "global_step": self.global_step,
            "comet_run_id": getattr(self.writer, "run_id", None),
            "config": OmegaConf.to_container(self.config, resolve=True),
            "split_ids": self._split_ids(),
            "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None,
        }
        temporary = path.with_name(path.name + ".tmp")
        torch.save(state, temporary)
        os.replace(temporary, path)

    def load_checkpoint(self, path):
        # Checkpoints contain Python and NumPy RNG state; load only trusted files.
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state.get("version") not in (1, 2):
            raise ValueError("unsupported checkpoint format")
        if state["split_ids"] != self._split_ids():
            raise ValueError("checkpoint split IDs do not match current dataset")
        current = OmegaConf.to_container(self.config, resolve=True)
        for key in ("generator", "mpd", "msd", "mel", "optimizer_g", "optimizer_d",
                    "scheduler_g", "scheduler_d", "loss", "collate", "dataloader"):
            if state["config"][key] != current[key]:
                raise ValueError(f"checkpoint configuration differs: {key}")
        if state["config"]["trainer"]["seed"] != current["trainer"]["seed"]:
            raise ValueError("checkpoint configuration differs: trainer.seed")
        self.generator.load_state_dict(state["generator"])
        self.mpd.load_state_dict(state["mpd"])
        self.msd.load_state_dict(state["msd"])
        self.optimizer_g.load_state_dict(state["optimizer_g"])
        self.optimizer_d.load_state_dict(state["optimizer_d"])
        self.scheduler_g.load_state_dict(state["scheduler_g"])
        self.scheduler_d.load_state_dict(state["scheduler_d"])
        self.epoch, self.global_step = state["epoch"], state["global_step"]
        self.batch_in_epoch = state.get("batch_in_epoch", 0)
        random.setstate(state["rng_python"])
        np.random.set_state(state["rng_numpy"])
        torch.set_rng_state(state["rng_torch"])
        if state["rng_cuda"] is not None and self.device.type == "cuda":
            torch.cuda.set_rng_state_all(state["rng_cuda"])

    def fit(self):
        if self.config.trainer.log_step < 1:
            raise ValueError("trainer.log_step must be positive")
        if self.config.trainer.checkpoint_step < 0 or self.config.trainer.media_step < 0:
            raise ValueError("checkpoint_step and media_step must be nonnegative")
        if self.config.trainer.resume_from:
            self.load_checkpoint(self.config.trainer.resume_from)
        for epoch in range(self.epoch + 1, self.config.trainer.n_epochs + 1):
            for batch in self._epoch_loader(epoch):
                losses = self.train_step(batch)
                self.batch_in_epoch += 1
                if self.global_step % self.config.trainer.log_step == 0:
                    print(f"epoch={epoch} step={self.global_step} "
                          + " ".join(f"{key}={value.item():.4f}" for key, value in losses.items()))
                    self._log_scalars(losses, "train")
                if self.config.trainer.media_step and self.global_step % self.config.trainer.media_step == 0:
                    self._log_media()
                if self.config.trainer.checkpoint_step and self.global_step % self.config.trainer.checkpoint_step == 0:
                    self.save_checkpoint(Path(self.config.trainer.save_dir) / "last.pt")
            validation = self.validate()
            self._log_scalars(validation, "val")
            self.scheduler_g.step()
            self.scheduler_d.step()
            self.epoch = epoch
            self.batch_in_epoch = 0
            print(f"epoch={epoch} validation={validation}")
            self.save_checkpoint(Path(self.config.trainer.save_dir) / "last.pt")
