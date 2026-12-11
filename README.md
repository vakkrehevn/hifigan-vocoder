# HiFi-GAN V1 — checkpoint 51 664

Own implementation of the HiFi-GAN generator, multi-period and multi-scale
discriminators, losses and training loop, based on the provided project template.
Trained on LJSpeech; text synthesis uses a permitted pretrained Tacotron2 acoustic
model and **our own trained vocoder**.

## Current verification

- Successful Kaggle training output: step 51 664, Version 3 of
  https://www.kaggle.com/code/daryaelvira/notebook50004b6c07.
- Full resynthesis of three validation and five external utterances; full TTS on
  the same three LJ and five grading transcripts; one additional typed prompt.
- User listening: LJ examples sound good; external resynthesis is noisier but
  broadly intelligible. This is informal feedback, not a human MOS study.
- UTMOS22 strong: grading full TTS **3.0418**, LJ full TTS **3.3277**;
  LJ resynthesis **2.6682**, external resynthesis **1.3942**. These are neural
  naturalness predictions on small specified sets, not homework grades.
- Actual local end-to-end run with the public compact weights succeeded: five dataset WAVs, one prompt, all neural scores and result ZIP.
- All 15 local tests pass, including training/resume, data handling, TTS,
  Yandex ZIP extraction and compact checkpoint equivalence.

## Installation

Use matching torch/torchaudio/torchvision builds. In a Colab/Kaggle runtime
with a working binary stack:

```bash
python install_runtime.py
```

This installs all dependencies from the root requirements while preserving
installed torch, torchaudio, torchvision and NumPy versions. For inference only:

```bash
python install_runtime.py --inference-only
```

Tested CPU stack: Python 3.12.16, torch/torchaudio 2.2.0+cpu, torchvision0.17.0+cpu,
NumPy1.26.4. The real inference pipeline also ran on the user's Kaggle Python3.13,
torch/torchaudio2.11 runtime after the documented YAML/backend compatibility fixes.
A full requirements resolver dry-run passed locally. A fresh Colab verification
of the final submission notebook is still pending.

## Download the verified resources and run the demo

```bash
python download_resources.py --output-dir resources --all
python run_demo.py --dataset-url 'https://disk.360.yandex.ru/d/Mzh9T9OEZKSsww'
```

The first command downloads our own compact vocoder, the pinned Tacotron2
acoustic model and UTMOS. The second runs the complete dataset/prompt/metric
pipeline and writes WAVs, manifests, per-file scores, logs and a result ZIP.
No API key or Kaggle session is required for inference.

Our [inference weights](https://disk.360.yandex.ru/d/3bU1YmEHadVu_g) are
55,825,483 bytes, step 51,664; verified SHA256:
`2a1a24dd825c9abb51efa907be9402d1e495f75acd0ae379f1cdc47c4d082b16`.
The real public download and a safe weights-only load were checked.

Open `demo.ipynb` in a fresh Google Colab runtime and change only DATASET_URL.
It clones this repository, installs root requirements, downloads the resources,
runs both dataset and typed-prompt synthesis, computes neural MOS and displays
the audio. Before the deadline, the author's private-clone check can use a
Colab Secret named GITHUB_TOKEN with read access; do not put a token in the
notebook. After the required publication, graders need no token.

## Synthesis

Use our trusted training checkpoint, or its compact inference export.

```bash
python synthesize.py checkpoint=/path/to/last.pt \
  "text='Hello. This is a speech synthesis test.'" output_dir=outputs/prompt
python synthesize.py checkpoint=/path/to/last.pt \
  dataset.root=/path/to/test_data output_dir=outputs/tts
python synthesize.py checkpoint=/path/to/last.pt \
  dataset.root=/path/to/test_data resynthesize=true output_dir=outputs/resynthesis
```

Input layout: `test_data/transcriptions/<ID>.txt`. Reference WAVs for resynthesis:
`test_data/gt_audio/<ID>.wav`. Output WAVs retain the IDs, mono22050 PCM16.
Hydra overrides include device, output_dir, text, dataset.root and expected_step.
See [README_TTS.md](README_TTS.md) for all commands, model/mel provenance and limits.

## Public test ZIP and neural MOS

```bash
python download_dataset.py --url 'https://disk.360.yandex.ru/d/Mzh9T9OEZKSsww' --output-dir data/external
python evaluate_mos.py --input-dir outputs/tts --output-dir outputs/mos
```

The downloader prints the extracted root for `dataset.root`. UTMOS is computed
on complete WAVs without gain normalization; the predictor resamples to16kHz.
The report packet stores per-file scores, hashes, model provenance and figures.

## Training and resuming

Set `LJSPEECH_ROOT` to a directory with metadata.csv/wavs and `LJSPEECH_SPLIT`
to the saved split JSON. The split must contain the same 12600/500 train/val IDs.
For a new experiment, create it with
`src.datasets.ljspeech.create_split(root, split_path, val_count=500, seed=42)`.
Set COMET_API_KEY in the environment or an authorized Kaggle Secret.

```bash
python train.py -cn hifigan
python train.py -cn hifigan trainer.resume_from=/path/to/last.pt
```

The original Kaggle notebook controlled wall-clock session limits. The CLI uses
the configured epoch limit; the saved full training checkpoint includes the exact
configuration, split, global step, batch position, optimizers and RNG state.
The compact inference checkpoint does not resume training. The writer is
instantiated without recursively instantiating the project configuration.

## Export the vocoder only

```bash
python export_vocoder.py --checkpoint /path/to/last.pt --output /new/path/hifigan_vocoder_51664.pt
```

This creates a separate generator/config file plus SHA256 JSON. It preserves the
full training checkpoint and verifies a weights-only load before finishing.

## Checks

```bash
python -m pytest -q tests
```

## Submission steps still pending

The source changes are currently delivered as an archive and have not yet been
integrated into the private GitHub repository. The compact model resource and final demo.ipynb with fixed links are prepared.
Its actual fresh Colab run and publishing the final Comet report remain pending. Do not treat the Kaggle
check notebooks as the required final Colab demonstration. Before the deadline
keep the repository private; make it public after the deadline per the task.

## Credits

Project scaffold: [Blinorot/pytorch_project_template](https://github.com/Blinorot/pytorch_project_template).
Original template documentation/attribution is retained in TEMPLATE_README.md.
Acoustic model: [SpeechBrain Tacotron2 LJSpeech](https://huggingface.co/speechbrain/tts-tacotron2-ljspeech).
Metric implementation: [SpeechMOS v1.2.0](https://github.com/tarepan/SpeechMOS).
