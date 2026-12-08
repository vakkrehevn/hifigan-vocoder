import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torchaudio
from hydra import compose, initialize

from src.datasets.data_utils import get_dataloaders
from src.datasets.ljspeech import create_split
from src.trainer.hifigan_trainer import HiFiGANTrainer


class FakeWriter:
    def __init__(self):
        self.run_id = "fake-run"
        self.events = []

    def set_step(self, step, mode):
        self.step, self.mode = step, mode

    def add_scalars(self, values):
        self.events.append(("scalars", self.step, self.mode, values))

    def add_audio(self, name, audio, sample_rate):
        self.events.append(("audio", self.step, self.mode, name, tuple(audio.shape), sample_rate))

    def add_image(self, name, image):
        self.events.append(("image", self.step, self.mode, name, image.shape))


class GANTrainerTests(unittest.TestCase):
    def test_mid_epoch_resume_and_offline_logging(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            (root / "wavs").mkdir(parents=True)
            ids = [f"LJ001-{i:04d}" for i in range(5)]
            (root / "metadata.csv").write_text(
                "".join(f"{name}|text|text\n" for name in ids), encoding="utf-8"
            )
            for i, name in enumerate(ids):
                wave = torch.linspace(-0.2, 0.2, 1500).unsqueeze(0) + i * 0.01
                torchaudio.save(str(root / "wavs" / f"{name}.wav"), wave, 22050)
            split = Path(tmp) / "split.json"
            create_split(root, split, val_count=1, seed=42)
            env = {"LJSPEECH_ROOT": str(root), "LJSPEECH_SPLIT": str(split),
                   "HIFIGAN_SAVE_DIR": str(Path(tmp) / "checkpoints")}
            with patch.dict(os.environ, env), initialize(version_base=None, config_path="../src/configs"):
                cfg = compose(config_name="hifigan", overrides=[
                    "generator.initial_channels=32", "mpd.channel_multiplier=0.125",
                    "msd.channel_multiplier=0.125", "collate.segment_frames=3",
                    "dataloader.batch_size=1", "trainer.device=cpu", "trainer.n_epochs=1",
                    "trainer.log_step=1", "trainer.media_step=1", "trainer.checkpoint_step=1",
                ])
                torch.manual_seed(55)
                loaders, _ = get_dataloaders(cfg, "cpu")
                writer = FakeWriter()
                trainer = HiFiGANTrainer(cfg, loaders, "cpu", writer)
                step = trainer.train_step
                def stop_before_second(batch):
                    if trainer.global_step == 1:
                        raise RuntimeError("simulated interruption")
                    return step(batch)
                trainer.train_step = stop_before_second
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    trainer.fit()
                path = Path(tmp) / "checkpoints" / "last.pt"
                state = torch.load(path, map_location="cpu", weights_only=False)
                self.assertEqual((state["epoch"], state["batch_in_epoch"], state["global_step"]), (0, 1, 1))
                self.assertEqual(state["comet_run_id"], "fake-run")
                self.assertEqual(len(list(path.parent.iterdir())), 1)
                events = writer.events
                metrics = [e[3] for e in events if e[0] == "scalars"]
                self.assertTrue(any({"d_loss", "loss", "adversarial", "feature_matching", "mel"} <= set(m) for m in metrics))
                self.assertTrue(any({"global_step", "lr_generator", "lr_discriminator"} <= set(m) for m in metrics))
                self.assertEqual({e[3] for e in events if e[0] == "audio"}, {"real", "generated"})
                self.assertEqual({e[3] for e in events if e[0] == "image"}, {"mel_real", "mel_generated"})

                expected_next = next(iter(trainer._epoch_loader(1)))
                cfg.trainer.resume_from = str(path)
                resumed_loaders, _ = get_dataloaders(cfg, "cpu")
                resumed_writer = FakeWriter()
                resumed = HiFiGANTrainer(cfg, resumed_loaders, "cpu", resumed_writer)
                resumed.load_checkpoint(path)
                actual_next = next(iter(resumed._epoch_loader(1)))
                self.assertEqual(expected_next["id"], actual_next["id"])
                self.assertTrue(torch.equal(expected_next["start_sample"], actual_next["start_sample"]))
                self.assertTrue(torch.equal(expected_next["audio"], actual_next["audio"]))
                resumed.fit()
                self.assertEqual((resumed.epoch, resumed.batch_in_epoch, resumed.global_step), (1, 0, 4))
                self.assertTrue(any(e[0] == "scalars" and e[2] == "val" for e in resumed_writer.events))
                self.assertEqual(min(e[1] for e in resumed_writer.events), 2)
                self.assertEqual(len(list(path.parent.iterdir())), 1)
                print("mid-epoch checkpoint step=1; next ID and crop match; resumed steps=2..4")
                print("fake logger: losses, LR, step, validation, audio and mel images OK")

    def test_one_step_validation_and_resume(self):
        torch.set_num_threads(2)
        torch.manual_seed(10)
        random.seed(10)
        np.random.seed(10)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            (root / "wavs").mkdir(parents=True)
            names = [f"LJ001-{i:04d}" for i in range(4)]
            (root / "metadata.csv").write_text(
                "".join(f"{name}|text|text\n" for name in names), encoding="utf-8"
            )
            for name in names:
                torchaudio.save(str(root / "wavs" / f"{name}.wav"),
                                torch.randn(1, 1200).clamp(-1, 1), 22050)
            split_path = Path(tmp) / "split.json"
            create_split(root, split_path, val_count=2, seed=42)
            env = {"LJSPEECH_ROOT": str(root), "LJSPEECH_SPLIT": str(split_path)}
            with patch.dict(os.environ, env), initialize(version_base=None, config_path="../src/configs"):
                cfg = compose(config_name="hifigan", overrides=[
                    "generator.initial_channels=32", "mpd.channel_multiplier=0.125",
                    "msd.channel_multiplier=0.125", "collate.segment_frames=3",
                    "dataloader.batch_size=1", "trainer.device=cpu",
                ])
                loaders, _ = get_dataloaders(cfg, "cpu")
                trainer = HiFiGANTrainer(cfg, loaders, "cpu")
                batch = next(iter(loaders["train"]))
                models = (trainer.generator, trainer.mpd, trainer.msd)
                before = [next(m.parameters()).detach().clone() for m in models]
                seen = []
                hook = trainer.mpd.register_forward_pre_hook(
                    lambda module, args: seen.append(next(module.parameters()).detach().clone())
                )
                losses = trainer.train_step(batch)
                hook.remove()
                self.assertTrue(all(torch.isfinite(v) for v in losses.values()))
                self.assertTrue(all(not torch.equal(p, next(m.parameters()))
                                    for p, m in zip(before, models)))
                self.assertEqual(len(seen), 4)
                self.assertTrue(torch.equal(seen[0], seen[1]))
                self.assertFalse(torch.equal(seen[1], seen[2]))
                self.assertTrue(all(p.grad is None for d in trainer.discriminators for p in d.parameters()))
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in trainer.generator.parameters()))
                validation = trainer.validate()
                self.assertTrue(all(np.isfinite(v) for v in validation.values()))
                self.assertTrue(all(p.grad is None for d in trainer.discriminators for p in d.parameters()))

                trainer.scheduler_g.step()
                trainer.scheduler_d.step()
                trainer.epoch = 1
                checkpoint = Path(tmp) / "checkpoints" / "last.pt"
                trainer.save_checkpoint(checkpoint)
                expected_rng = (random.random(), np.random.rand(), torch.rand(3))
                restored = HiFiGANTrainer(cfg, loaders, "cpu")
                restored.load_checkpoint(checkpoint)
                actual_rng = (random.random(), np.random.rand(), torch.rand(3))
                self.assertEqual(expected_rng[:2], actual_rng[:2])
                self.assertTrue(torch.equal(expected_rng[2], actual_rng[2]))
                self.assertEqual((restored.epoch, restored.global_step), (1, 1))
                for original, new in zip(models, (restored.generator, restored.mpd, restored.msd)):
                    for key, value in original.state_dict().items():
                        self.assertTrue(torch.equal(value, new.state_dict()[key]), key)
                for original, new in ((trainer.optimizer_g, restored.optimizer_g),
                                      (trainer.optimizer_d, restored.optimizer_d)):
                    self.assertEqual(original.state_dict()["param_groups"], new.state_dict()["param_groups"])
                    for key, state in original.state_dict()["state"].items():
                        for item, value in state.items():
                            self.assertTrue(torch.equal(value, new.state_dict()["state"][key][item]))
                self.assertEqual(trainer.scheduler_g.state_dict(), restored.scheduler_g.state_dict())
                self.assertEqual(trainer.scheduler_d.state_dict(), restored.scheduler_d.state_dict())
                print("smoke D/G losses:", {k: round(v.item(), 5) for k, v in losses.items()})
                print("validation:", {k: round(v, 5) for k, v in validation.items()})
                print("models, optimizers, schedulers, counters and RNG restored")


if __name__ == "__main__":
    unittest.main()
