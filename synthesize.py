"""Hydra CLI: transcripts or a text prompt -> WAV using our trained HiFi-GAN."""

import json
import random
import time
from pathlib import Path

import hydra
import numpy as np
import soundfile as sf
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.tts import SpeechSynthesizer


@hydra.main(version_base=None, config_path="src/configs", config_name="synthesize")
def main(config):
    if not config.checkpoint:
        raise ValueError("Set checkpoint=/path/to/last.pt")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    if config.text is not None:
        if config.resynthesize:
            raise ValueError("resynthesize requires dataset.root, not text")
        records = [{"id": config.utterance_id, "text": str(config.text)}]
    else:
        if config.dataset.root is None:
            raise ValueError("Set text='English text' or dataset.root=/path/to/data")
        records = list(instantiate(config.dataset))
    out = Path(config.output_dir).expanduser().resolve()
    for record in records:
        identifier = record["id"]
        if not identifier or identifier in (".", "..") or any(c in identifier for c in "/\\"):
            raise ValueError(f"Invalid utterance ID: {identifier}")
        if (out / f"{identifier}.wav").exists() and not config.overwrite:
            raise FileExistsError(f"{identifier}.wav exists; set overwrite=true to replace")
    out.mkdir(parents=True, exist_ok=True)
    synthesizer = SpeechSynthesizer(config.checkpoint, config.device, config.expected_step)
    print(f"Loaded OUR HiFi-GAN, step {synthesizer.step}, device {synthesizer.device}", flush=True)
    if not config.resynthesize:
        synthesizer.load_acoustic(config.acoustic)
        print("Tacotron2 loaded (text -> mel only)", flush=True)
    report = {"global_step": synthesizer.step, "sample_rate": synthesizer.sample_rate,
              "device": str(synthesizer.device),
              "mode": "resynthesis" if config.resynthesize else "tts",
              "settings": OmegaConf.to_container(config, resolve=True), "utterances": []}
    for record in records:
        started = time.monotonic()
        if config.resynthesize:
            root = Path(config.dataset.root)
            candidates = [root / folder / f'{record["id"]}.wav'
                          for folder in ("gt_audio", "wavs", "audio")]
            found = [p for p in candidates if p.is_file()]
            if len(found) != 1:
                raise FileNotFoundError(f"Need one reference WAV for {record['id']}: {found}")
            waveform, details = synthesizer.resynthesize(found[0])
        else:
            waveform, details = synthesizer.text_to_audio(
                record["text"], config.acoustic.max_chars, config.acoustic.pause_seconds)
        target = out / f'{record["id"]}.wav'
        sf.write(target, waveform.numpy(), synthesizer.sample_rate, subtype="PCM_16")
        result = dict(record, **details, seconds=waveform.numel() / synthesizer.sample_rate,
                      inference_seconds=time.monotonic() - started, file=target.name)
        report["utterances"].append(result)
        temporary = out / "manifest.json.tmp"
        temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(out / "manifest.json")
        print(f"Saved {target.name}: {result['seconds']:.2f} s", flush=True)
    print(f"Done: {out}", flush=True)


if __name__ == "__main__":
    main()
