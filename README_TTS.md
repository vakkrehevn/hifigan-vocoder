# Text-to-speech with our HiFi-GAN

The vocoder is the project's own `HiFiGANGenerator`, loaded strictly from our
trusted `last.pt` at step **51 664**. Only the acoustic model is pretrained:
[SpeechBrain Tacotron2 LJSpeech](https://huggingface.co/speechbrain/tts-tacotron2-ljspeech),
revision `d01e530d6d8e1b388c04b882305867addbed4389`.
No ready-made vocoder is downloaded. The checkpoint is read without modification.

## Install for this inference check

Use a Python environment with matching torch and torchaudio builds. CPU checks
were run with Python 3.12.16 and torch/torchaudio 2.2.0+cpu, NumPy 1.26.4.
For Kaggle, use the accompanying check notebook: it keeps the installed torch,
torchaudio, torchvision and NumPy versions fixed during installation.

```bash
python -m pip install -r requirements-tts.txt
```

All dependencies are listed through the root `requirements.txt`. In Kaggle/Colab,
`python install_runtime.py` installs them with constraints that preserve the
preinstalled torch/torchaudio/torchvision/NumPy stack. For inference only, use
`python install_runtime.py --inference-only`. Matching binary builds are required.
The full requirements resolver dry-run passed in the documented CPU stack;
this does not substitute for the still-pending fresh Colab verification.
Internet is needed once to fetch the acoustic checkpoint (about 112 MB).
No GitHub or Comet key is needed for synthesis.

`ruamel.yaml==0.18.6` is pinned alongside HyperPyYAML 1.2.2. Without this pin,
newer ruamel versions can fail with `Loader has no attribute max_depth` while
loading the acoustic configuration. If dependencies were already installed,
install that exact ruamel version, then rerun the synthesis cell; the subprocess
will import the corrected package without restarting the notebook kernel.

## Weights

Use the successful **Version 3** output of
[the training notebook](https://www.kaggle.com/code/daryaelvira/notebook50004b6c07).
In Kaggle connect that notebook output as Input. The path is:

```text
/kaggle/input/notebooks/daryaelvira/notebook50004b6c07/hifigan_training/last.pt
```

On your own computer, point `checkpoint` to the extracted `hifigan_training/last.pt`.
The private Kaggle output currently requires the owner's access. A public
downloadable checkpoint and a fresh Colab demo are still needed for final
submission; this package is the next validation step, not a finished submission.

## One English text

```bash
python synthesize.py checkpoint=/path/to/last.pt \
  "text='Hello. This is a speech synthesis test.'" \
  output_dir=outputs/prompt
```

This writes `prompt.wav` (mono, 22050 Hz, PCM16) and `manifest.json`.
`device=auto` uses CUDA if available, otherwise CPU. An explicit device is accepted.
Existing WAV files are protected; add `overwrite=true` to replace them.

## Directory of transcripts

Create UTF-8 files `DATA/transcriptions/UtteranceID.txt`, one full text per file.
File contents are read directly, and outputs retain those IDs.

```bash
python synthesize.py checkpoint=/path/to/last.pt \
  dataset.root=/path/to/DATA output_dir=outputs/tts
```

The `examples/transcriptions` directory contains the five grading texts verbatim.
They can be run with `dataset.root=examples`.

## Resynthesize reference audio

Put reference WAVs with matching IDs in `DATA/gt_audio` (or `wavs`, or `audio`).
The original audio is mixed to mono and resampled to 22050 Hz before mel
extraction. The result is trimmed to exactly the resampled reference length.

```bash
python synthesize.py checkpoint=/path/to/last.pt \
  dataset.root=/path/to/DATA resynthesize=true output_dir=outputs/resynthesis
```

## Mel compatibility and limitations

Both transforms use sample rate 22050, FFT/window 1024, hop 256, 80 channels,
0–8000 Hz, Hann window, magnitude power 1, Slaney scale and filter normalization,
centered STFT with reflect padding, and natural log with floor 1e-5. The
[SpeechBrain v1.0.3 recipe](https://github.com/speechbrain/speechbrain/blob/v1.0.3/recipes/LJSpeech/TTS/tacotron2/hparams/train.yaml)
and its `mel_spectogram` implementation specify these settings. A numerical
comparison on one synthetic waveform gave maximum absolute error **0.0** in the
tested torch/torchaudio 2.2 environment. This validates preprocessing equivalence,
not the perceptual quality or distribution of predicted mels.

Long texts are split into chunks of at most 160 characters, with 150 ms pauses.
If the acoustic decoder hits its 1000-frame cap, the chunk is divided and retried;
an unfinished phrase is never silently accepted. English numbers are expanded
explicitly because this SpeechBrain cleaner otherwise drops digits. The manifest
records normalized text, chunks, output durations, settings and checkpoint step.
Chunk boundaries can change prosody; dates, names and acronyms may be pronounced
imperfectly. Tacotron2 may also omit or repeat words without hitting its frame cap;
listening and text alignment are still necessary.

## Checks completed / remaining

- Four focused CPU tests: dataset parsing, text/number preservation, decoder-limit
  retry and checkpoint/stereo-resampling behavior.
- The actual pinned acoustic weights were downloaded and loaded strictly;
  English text produced finite mel with 80 channels.
- The CLI was exercised with a small synthetic generator checkpoint to check
  control flow and output files. This is not a quality evaluation.
- Full TTS using the real 51 664 vocoder checkpoint was successfully run on Kaggle
  CPU (Python 3.13); the user reported intelligible speech for the prompt and all
  five grading texts. The exported WAVs and manifests were checked separately.
  Those trained weight bytes remain in the user's Kaggle output, not this archive.
- UTMOS22 strong was computed on exported full WAVs: grading TTS mean 3.0418
  (n=5), paired LJSpeech originals 4.3955 and resynthesis 2.6682 (n=3 each).
  These are model predictions of naturalness, not human MOS or a homework grade.
- External-data analysis and LJ full-TTS comparisons are now complete. The final
  Comet publication and fresh Colab demo remain to do.

The exported code package contains source/config/tests only; it contains no API
keys, pretrained acoustic weights or copy of the large training checkpoint.

### torchaudio backend discovery compatibility

SpeechBrain 1.0.3 calls a backend-listing API removed in newer torchaudio.
The adapter supplies that discovery function only during SpeechBrain imports.
Tacotron2 is imported eagerly inside that protected section, before YAML's
lazy imports. Without the eager import, a first import of `speechbrain.nnet`
can fail with `torchaudio has no attribute list_audio_backends`.
The exact missing-API scenario was reproduced locally, then verified with
the real acoustic checkpoint after this fix; this does not substitute for
a complete test in Kaggle's Python 3.13 / torch 2.11 environment.

## Reproduce neural MOS

```bash
python evaluate_mos.py --input-dir /path/to/wav_directory --output-dir outputs/mos
```

This downloads SpeechMOS v1.2.0 / utmos22_strong on first run, reads complete
WAVs without loudness normalization, and saves per-file scores with SHA256,
package versions and checkpoint provenance. Directory means use equal weight
per utterance. Keep the same files/preprocessing when comparing runs.

## Public Yandex Disk dataset

```bash
python download_dataset.py --url 'https://disk.360.yandex.ru/d/Mzh9T9OEZKSsww' --output-dir data/external
```

The script prints the dataset root for `dataset.root=...`. The provided public
ZIP was actually downloaded and checked against the uploaded copy: SHA256
`0c085493c72493564df3a4c7b296ae7069d69887421f2d4bbcbd19517ec7dc1f`.
It contains the five matching grading transcripts and five stereo reference
WAVs. DLA is 44100 Hz PCM16; the other references are 22050 Hz PCM24.
The resynthesis path mixes channels and resamples without gain normalization.
The downloader supports a nested or flat transcriptions directory, checks
the archive hash when provided by the API, and validates paths before extraction.

## Compact inference resource

```bash
python export_vocoder.py --checkpoint /path/to/last.pt --output /new/path/hifigan_vocoder_51664.pt
```

The new resource contains the exact generator state and only generator/mel
configuration. It is for inference and cannot resume training. The complete
training checkpoint stays intact. The exporter checks strict state loading,
safe weights-only loading and writes a JSON with SHA256. A regression test
verifies exact output equality before/after export with a small test model.
The real compact export is now public at
https://disk.360.yandex.ru/d/3bU1YmEHadVu_g. Its 55,825,483 bytes were downloaded
and checked against SHA256
`2a1a24dd825c9abb51efa907be9402d1e495f75acd0ae379f1cdc47c4d082b16`.
Use `python download_resources.py --output-dir resources --all`, then
`python run_demo.py --dataset-url '<public Yandex ZIP URL>'`.
`demo.ipynb` provides the clone/install/download/dataset/prompt/UTMOS workflow.
A separate actual fresh Google Colab verification is still pending.

## Completed evaluation of the external run

Received hifigan_external_and_lj_51664.zip with five external references, five
resyntheses and three LJ text syntheses. Exact length/rate/hash checks passed,
no clipping. All reference preprocessing bytes match the earlier prepared files.
UTMOS means: external reference3.3475, external resynthesis1.3942, external
fullTTS3.0418; LJ reference4.3955, resynthesis2.6682, fullTTS3.3277.
External reconstruction generalization is limited; listening feedback reports
some noise but broad intelligibility. LJ full TTS was reported good.
All fifteen local tests passed; the root requirements resolver dry-run also passed.
