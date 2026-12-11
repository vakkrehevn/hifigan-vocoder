"""One-command dataset and prompt TTS demonstration with downloads and neural MOS."""

import argparse
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from download_resources import cache_auxiliary_models, download_vocoder
from src.datasets.public_download import download_yandex_zip

DEFAULT_DATASET_URL = "https://disk.360.yandex.ru/d/Mzh9T9OEZKSsww"
DEFAULT_PROMPT = "Hello. This is my own trained voice generator. It can turn text into speech."


def run_demo(dataset_url, output_dir, resources_dir, prompt=DEFAULT_PROMPT, device="auto"):
    project = Path(__file__).resolve().parent
    output = Path(output_dir).expanduser().resolve()
    resources = Path(resources_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = download_vocoder(resources)
    cache_auxiliary_models(resources)
    dataset = download_yandex_zip(dataset_url, output / "downloads")
    download = json.loads((output / "downloads/download_manifest.json").read_text())
    result = output / download["sha256"][:16]
    result.mkdir(parents=True, exist_ok=True)
    summary = dict(status="running", started_utc=datetime.now(timezone.utc).isoformat(),
                   dataset=download, checkpoint=json.loads((resources / "resources.json").read_text()),
                   prompt=prompt, requested_device=device, python=sys.version,
                   package_versions={p: importlib.metadata.version(p) for p in
                                     ("torch", "torchaudio", "numpy", "speechbrain",
                                      "HyperPyYAML", "ruamel.yaml")})
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project,
                              capture_output=True, text=True, check=False)
    summary["git_commit"] = revision.stdout.strip() if revision.returncode == 0 else None
    manifest = result / "run_summary.json"
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def execute(arguments, log_name):
        with (result / log_name).open("w", encoding="utf-8") as log:
            process = subprocess.Popen([sys.executable, *arguments], cwd=project,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1,
                                       env=dict(os.environ, PYTHONUNBUFFERED="1"))
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if process.wait() != 0:
                raise subprocess.CalledProcessError(process.returncode, arguments)

    common = [f"checkpoint={checkpoint}", f"device={device}", "overwrite=true",
              f"acoustic.cache_dir={resources / 'tacotron2-ljspeech'}"]
    try:
        execute(["synthesize.py", *common, f"dataset.root={dataset}",
                 f"output_dir={result / 'dataset_tts'}"], "dataset_synthesis.log")
        execute(["synthesize.py", *common, "text=" + json.dumps(prompt),
                 f"output_dir={result / 'prompt'}"], "prompt_synthesis.log")
        execute(["evaluate_mos.py", "--input-dir", str(result / "dataset_tts"),
                 "--output-dir", str(result / "mos"), "--device", "cpu"], "neural_mos.log")
        tts = json.loads((result / "dataset_tts/manifest.json").read_text())
        ids = sorted(row["id"] for row in tts["utterances"])
        expected = sorted(p.stem for p in (dataset / "transcriptions").glob("*.txt"))
        actual = sorted(p.stem for p in (result / "dataset_tts").glob("*.wav"))
        if ids != expected or actual != expected:
            raise RuntimeError("Output utterance IDs differ from dataset transcriptions")
        scores = json.loads((result / "mos/utmos_results.json").read_text())
        if len(scores["utterances"]) != len(expected):
            raise RuntimeError("Neural MOS did not cover the full dataset")
        summary.update(status="succeeded", finished_utc=datetime.now(timezone.utc).isoformat(),
                       utterance_count=len(expected), global_step=tts["global_step"],
                       actual_device=tts["device"],
                       dataset_utmos_mean=scores["means_by_directory"]["."],
                       evaluation_note="Neural naturalness estimate; not human MOS or a course grade.")
    except Exception as error:
        summary.update(status="failed", error=str(error))
        manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        raise
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.copyfile(resources / "auxiliary_models.json", result / "auxiliary_models.json")
    archive = output / f"hifigan_demo_{download['sha256'][:16]}.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as zipped:
        for path in sorted(result.rglob("*")):
            if path.is_file():
                zipped.write(path, str(path.relative_to(result)))
    with ZipFile(archive) as zipped:
        if zipped.testzip() is not None:
            raise RuntimeError("Result archive has a CRC error")
    print(f"Dataset UTMOS mean: {summary['dataset_utmos_mean']:.4f}", flush=True)
    print(f"Results: {result}\nArchive: {archive}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-url", default=DEFAULT_DATASET_URL)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--output-dir", default="outputs/demo")
    parser.add_argument("--resources-dir", default="resources")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    run_demo(args.dataset_url, args.output_dir, args.resources_dir, args.prompt, args.device)
