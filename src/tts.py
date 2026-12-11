"""Text-to-mel adapter and inference with the project's own trained generator."""

import gc
import math
import re
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from hydra.utils import instantiate
from omegaconf import OmegaConf


ACOUSTIC_MEL = dict(sample_rate=22050, n_fft=1024, win_length=1024,
                    hop_length=256, n_mels=80, f_min=0.0, f_max=8000.0,
                    log_floor=1e-5)


def split_text(text, max_chars=160):
    """Split at sentence/clause boundaries, then at whitespace. Keep every word."""
    if max_chars < 20:
        raise ValueError("max_chars must be at least 20")
    text = " ".join(text.split())
    if not text:
        raise ValueError("Text is empty")
    chunks = []
    for sentence in re.split(r"(?<=[.!?;:])\s+", text):
        words = sentence.split()
        current = []
        for word in words:
            if len(word) > max_chars:
                raise ValueError(f"Word exceeds max_chars: {word[:40]}")
            if current and len(" ".join(current + [word])) > max_chars:
                chunks.append(" ".join(current))
                current = []
            current.append(word)
        if current:
            chunks.append(" ".join(current))
    return chunks


def normalize_english(text):
    # SpeechBrain 1.0.3's english_cleaners drops digits; expand them explicitly.
    from num2words import num2words
    from unidecode import unidecode

    text = unidecode(text)
    def number(match):
        value = match.group()
        if "." not in value and len(value) == 4 and 1000 <= int(value) <= 2099:
            return num2words(int(value), to="year", lang="en")
        return num2words(value, lang="en")
    return " ".join(re.sub(r"\d+(?:\.\d+)?", number, text).split())


class AcousticModel:
    """Pinned SpeechBrain Tacotron2 acoustic model; no pretrained vocoder."""

    def __init__(self, source, revision, cache_dir, device):
        # SpeechBrain 1.0.3 checks a removed torchaudio discovery API at import.
        # Our audio I/O uses soundfile; this compatibility hook only supplies the
        # old backend listing while importing SpeechBrain, then restores it.
        missing_backend_api = not hasattr(torchaudio, "list_audio_backends")
        if missing_backend_api:
            torchaudio.list_audio_backends = lambda: ["soundfile"]
        try:
            from hyperpyyaml import load_hyperpyyaml
            from huggingface_hub import snapshot_download
            from speechbrain.utils.text_to_sequence import text_to_sequence
            # HyperPyYAML imports this lazily. Import it before restoring the
            # backend API, because its nnet dependencies also check backends.
            from speechbrain.lobes.models.Tacotron2 import Tacotron2  # noqa: F401
        finally:
            if missing_backend_api:
                del torchaudio.list_audio_backends

        directory = Path(snapshot_download(
            repo_id=source, revision=revision, local_dir=cache_dir,
            allow_patterns=["hyperparams.yaml", "model.ckpt"],
        ))
        with (directory / "hyperparams.yaml").open(encoding="utf-8") as file:
            parameters = load_hyperpyyaml(file)
        self.model = parameters["model"]
        state = torch.load(directory / "model.ckpt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        del state, parameters
        self.model.to(device).eval()
        self.device = device
        self.text_to_sequence = text_to_sequence
        self.max_frames = self.model.decoder.max_decoder_steps

    @torch.inference_mode()
    def encode(self, text):
        sequence = self.text_to_sequence(text, ["english_cleaners"])
        if not sequence:
            raise ValueError("Text contains no supported English symbols")
        sequence = torch.tensor([sequence], dtype=torch.long, device=self.device)
        lengths = torch.tensor([sequence.shape[1]], device=self.device)
        mel, mel_lengths, _ = self.model.infer(sequence, lengths)
        if mel.shape[-1] >= self.max_frames:
            raise RuntimeError("decoder_limit")
        length = int(mel_lengths[0])
        if length <= 0 or not torch.isfinite(mel).all():
            raise RuntimeError("Acoustic model returned an invalid mel")
        return mel[..., :length]


class SpeechSynthesizer:
    def __init__(self, checkpoint, device="auto", expected_step=51664):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        ) if device == "auto" else torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 2))
        # This is the user's trusted training checkpoint, not an arbitrary upload.
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.step = int(state["global_step"])
        if expected_step is not None and self.step != int(expected_step):
            raise ValueError(f"Expected step {expected_step}, found {self.step}")
        self.config = state["config"]
        self.generator = instantiate(OmegaConf.create(self.config["generator"]))
        self.generator.load_state_dict(state["generator"], strict=True)
        self.val_ids = list(state.get("split_ids", {}).get("val", []))
        del state
        gc.collect()
        self.generator.to(self.device).eval()
        self.mel = instantiate(OmegaConf.create(self.config["mel"])).to(self.device).eval()
        self.sample_rate = int(self.config["mel"]["sample_rate"])
        self.hop = int(self.config["mel"]["hop_length"])
        self.acoustic = None

    def load_acoustic(self, config):
        for key, value in ACOUSTIC_MEL.items():
            if self.config["mel"].get(key) != value:
                raise ValueError(f"Incompatible mel setting: {key}")
        self.acoustic = AcousticModel(config.source, config.revision,
                                     config.cache_dir, self.device)

    @torch.inference_mode()
    def vocode(self, mel):
        audio = self.generator(mel.to(self.device))[0, 0].cpu()
        if not torch.isfinite(audio).all():
            raise RuntimeError("Generator returned NaN/Inf")
        return audio

    def text_to_audio(self, text, max_chars=160, pause_seconds=0.15):
        if self.acoustic is None:
            raise RuntimeError("Load the acoustic model first")
        if not 0 <= pause_seconds <= 2:
            raise ValueError("pause_seconds must be in [0, 2]")
        normalized = normalize_english(text)
        pending = split_text(normalized, max_chars)
        waveforms, details = [], []
        while pending:
            chunk = pending.pop(0)
            try:
                mel = self.acoustic.encode(chunk)
            except RuntimeError as error:
                if str(error) != "decoder_limit":
                    raise
                words = chunk.split()
                if len(words) < 4:
                    raise RuntimeError(f"Acoustic model did not finish: {chunk}") from error
                midpoint = len(words) // 2
                pending[:0] = [" ".join(words[:midpoint]), " ".join(words[midpoint:])]
                continue
            waveforms.append(self.vocode(mel))
            details.append({"text": chunk, "mel_frames": mel.shape[-1]})
        silence = torch.zeros(round(pause_seconds * self.sample_rate))
        joined = []
        for index, waveform in enumerate(waveforms):
            if index:
                joined.append(silence)
            joined.append(waveform)
        return torch.cat(joined), {"normalized_text": normalized, "chunks": details}

    @torch.inference_mode()
    def resynthesize(self, path):
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        audio = torch.from_numpy(samples.mean(axis=1).copy())
        if rate != self.sample_rate:
            audio = torchaudio.functional.resample(audio, rate, self.sample_rate)
        if audio.numel() <= self.mel.n_fft // 2:
            raise ValueError(f"Audio too short for mel transform: {path}")
        frames = math.ceil(audio.numel() / self.hop)
        mel = self.mel(audio.unsqueeze(0).to(self.device))[..., :frames]
        generated = self.vocode(mel)[:audio.numel()]
        return generated, {"source": str(path), "original_sample_rate": rate,
                           "samples": audio.numel(), "mel_frames": frames}
