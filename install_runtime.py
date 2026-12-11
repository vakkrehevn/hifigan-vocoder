"""Install requirements while preserving the runtime's existing binary stack."""

import argparse
import importlib.metadata as metadata
import subprocess
import sys
import tempfile
from pathlib import Path


def install(inference_only=False, dry_run=False):
    versions = {}
    for package in ("torch", "torchaudio", "torchvision", "numpy"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    requirements = Path(__file__).parent / (
        "requirements-tts.txt" if inference_only else "requirements.txt")
    with tempfile.TemporaryDirectory() as directory:
        constraints = Path(directory) / "constraints.txt"
        constraints.write_text("".join(f"{name}=={version}\n" for name, version in versions.items()))
        command = [sys.executable, "-m", "pip", "install", "--constraint",
                   str(constraints), "--requirement", str(requirements)]
        if dry_run:
            command.append("--dry-run")
        subprocess.run(command, check=True)
    for package, version in versions.items():
        if metadata.version(package) != version:
            raise RuntimeError(f"Binary stack changed: {package}")
    print("Preserved binary versions:", versions, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    install(args.inference_only, args.dry_run)
