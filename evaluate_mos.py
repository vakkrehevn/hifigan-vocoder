"""UTMOS22 strong evaluation of full WAVs (no reference, no loudness normalization)."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

import soundfile as sf
import torch

MODEL_REPO = 'tarepan/SpeechMOS:v1.2.0'
MODEL_NAME = 'utmos22_strong'
CHECKPOINT_NAME = 'utmos22_strong_step7459_v1.pt'


def evaluate(input_dir, output, device='cpu'):
    root = Path(input_dir).resolve()
    paths = sorted(root.rglob('*.wav'))
    if not paths:
        raise FileNotFoundError(f'No WAV files in {root}')
    torch.manual_seed(42)
    if device == 'cpu':
        torch.set_num_threads(min(2, torch.get_num_threads()))
    print(f'Loading {MODEL_REPO} / {MODEL_NAME}', flush=True)
    model = torch.hub.load(MODEL_REPO, MODEL_NAME, trust_repo=True,
                           skip_validation=True).to(device).eval()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in paths:
        audio, rate = sf.read(path, dtype='float32', always_2d=True)
        wave = torch.from_numpy(audio.mean(axis=1).copy()).unsqueeze(0).to(device)
        if wave.numel() < rate:
            raise ValueError(f'Speech shorter than one second: {path}')
        if not torch.isfinite(wave).all():
            raise ValueError(f'Non-finite audio: {path}')
        with torch.inference_mode():
            # The predictor internally resamples the complete waveform to 16 kHz.
            score = float(model(wave, sr=rate).item())
        if not torch.isfinite(torch.tensor(score)):
            raise RuntimeError(f'Non-finite score: {path}')
        rows.append(dict(file=str(path.relative_to(root)),
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         input_sample_rate=rate, duration_seconds=len(audio)/rate,
                         utmos22_strong=score))
        print(f'{path.name}: {score:.4f}', flush=True)
        (output/'utmos_progress.json').write_text(json.dumps(rows, indent=2))
    checkpoint = Path(torch.hub.get_dir()) / 'checkpoints' / CHECKPOINT_NAME
    groups = sorted({str(Path(x['file']).parent) for x in rows})
    means = {group: sum(x['utmos22_strong'] for x in rows
                       if str(Path(x['file']).parent) == group)
                   / sum(str(Path(x['file']).parent) == group for x in rows)
             for group in groups}
    report = dict(predictor=MODEL_NAME, source=MODEL_REPO,
                  checkpoint=CHECKPOINT_NAME,
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  preprocessing='Full waveform; channel mean; predictor resamples to 16000 Hz; no amplitude normalization or trimming',
                  device=str(device),
                  package_versions={p: importlib.metadata.version(p)
                                    for p in ('torch','torchaudio','numpy','soundfile')},
                  means_by_directory=means, utterances=rows,
                  interpretation='Neural prediction of naturalness, not a human listening-test MOS or a homework grade. Five grading sentences are a small sample.')
    (output/'utmos_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (output/'utmos_results.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(means, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',required=True)
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    evaluate(args.input_dir,args.output_dir,args.device)
