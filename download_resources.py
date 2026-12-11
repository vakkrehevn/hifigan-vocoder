"""Download and verify the trained vocoder; optionally cache all inference models."""

import argparse
import gc
import json
from pathlib import Path

import requests

from src.datasets.public_download import sha256_file

VOCODER = {
    "public_url": "https://disk.360.yandex.ru/d/3bU1YmEHadVu_g",
    "file": "hifigan_vocoder_51664.pt",
    "bytes": 55825483,
    "sha256": "2a1a24dd825c9abb51efa907be9402d1e495f75acd0ae379f1cdc47c4d082b16",
    "global_step": 51664,
}
ACOUSTIC_SOURCE = "speechbrain/tts-tacotron2-ljspeech"
ACOUSTIC_REVISION = "d01e530d6d8e1b388c04b882305867addbed4389"
UTMOS_SHA256 = "38aa51ab79e2a4e09a1449758a4b37e9cbb2e8235a49662a732d33a9ba1e9bff"


def download_vocoder(output_dir):
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output / VOCODER["file"]
    if not (target.is_file() and target.stat().st_size == VOCODER["bytes"]
            and sha256_file(target) == VOCODER["sha256"]):
        api = "https://cloud-api.yandex.net/v1/disk/public/resources"
        params = {"public_key": VOCODER["public_url"]}
        response = requests.get(api, params=params, timeout=30)
        response.raise_for_status()
        metadata = response.json()
        if (metadata.get("type") != "file"
                or metadata.get("size") != VOCODER["bytes"]
                or metadata.get("sha256") != VOCODER["sha256"]):
            raise ValueError("The published vocoder differs from the verified checkpoint")
        response = requests.get(api + "/download", params=params, timeout=30)
        response.raise_for_status()
        temporary = target.with_suffix(".pt.part")
        try:
            with requests.get(response.json()["href"], stream=True,
                              timeout=(30, 60)) as data:
                data.raise_for_status()
                with temporary.open("wb") as file:
                    for block in data.iter_content(1024 * 1024):
                        if block:
                            file.write(block)
            if (temporary.stat().st_size != VOCODER["bytes"]
                    or sha256_file(temporary) != VOCODER["sha256"]):
                raise ValueError("Downloaded vocoder failed its size/SHA256 check")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    report = dict(VOCODER, checkpoint=str(target), format="hifigan_inference_v1",
                  training_resume_supported=False)
    (output / "resources.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Verified vocoder: {target} (step {VOCODER['global_step']})", flush=True)
    return target


def cache_auxiliary_models(output_dir):
    import torch
    from huggingface_hub import snapshot_download

    output = Path(output_dir).expanduser().resolve()
    acoustic_dir = output / "tacotron2-ljspeech"
    snapshot_download(repo_id=ACOUSTIC_SOURCE, revision=ACOUSTIC_REVISION,
                      local_dir=acoustic_dir,
                      allow_patterns=["hyperparams.yaml", "model.ckpt"])
    # This is a metric, not a pretrained vocoder. The only vocoder is ours.
    model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong",
                           trust_repo=True, skip_validation=True)
    del model
    gc.collect()
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints/utmos22_strong_step7459_v1.pt"
    if sha256_file(checkpoint) != UTMOS_SHA256:
        raise ValueError("UTMOS checkpoint SHA256 mismatch")
    report = dict(acoustic_source=ACOUSTIC_SOURCE, acoustic_revision=ACOUSTIC_REVISION,
                  acoustic_dir=str(acoustic_dir),
                  acoustic_checkpoint_sha256=sha256_file(acoustic_dir / "model.ckpt"),
                  utmos_source="tarepan/SpeechMOS:v1.2.0", utmos_sha256=UTMOS_SHA256)
    (output / "auxiliary_models.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Acoustic model and neural-MOS model cached", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="resources")
    parser.add_argument("--all", action="store_true", help="Also cache Tacotron2 and UTMOS")
    args = parser.parse_args()
    download_vocoder(args.output_dir)
    if args.all:
        cache_auxiliary_models(args.output_dir)
