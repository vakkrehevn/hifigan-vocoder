"""Export only the trained generator and its config; never overwrite training state."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf


def export_vocoder(checkpoint, output, expected_step=51664):
    checkpoint = Path(checkpoint).resolve()
    output = Path(output).resolve()
    if checkpoint == output or output.exists():
        raise FileExistsError("Choose a new output file; training state must be preserved")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if int(state["global_step"]) != expected_step:
        raise ValueError(f"Expected step {expected_step}, found {state['global_step']}")
    config = {key: state["config"][key] for key in ("generator", "mel")}
    generator = instantiate(OmegaConf.create(config["generator"]))
    generator.load_state_dict(state["generator"], strict=True)
    compact = dict(format="hifigan_inference_v1", global_step=expected_step,
                   generator=generator.state_dict(), config=config)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    torch.save(compact, temporary)
    # Verify a safe tensor/config-only load before publishing the local result.
    loaded = torch.load(temporary, map_location="cpu", weights_only=True)
    generator.load_state_dict(loaded["generator"], strict=True)
    temporary.replace(output)
    digest = hashlib.sha256()
    with output.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    report = dict(file=output.name, bytes=output.stat().st_size,
                  sha256=digest.hexdigest(), global_step=expected_step,
                  format=compact["format"], training_resume_supported=False)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-step", type=int, default=51664)
    args = parser.parse_args()
    print(json.dumps(export_vocoder(args.checkpoint, args.output, args.expected_step), indent=2))
