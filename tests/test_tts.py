import pytest
import soundfile as sf
import torch

from src.datasets.custom_dir import CustomDirDataset
from src.model.hifigan_generator import HiFiGANGenerator
from src.tts import SpeechSynthesizer, normalize_english, split_text


def test_transcripts_and_empty_input(tmp_path):
    transcripts = tmp_path / "transcriptions"
    transcripts.mkdir()
    (transcripts / "b.txt").write_text("Second\nphrase.")
    (transcripts / "a.txt").write_text("\ufeffFirst phrase.", encoding="utf-8")
    data = CustomDirDataset(tmp_path)
    assert list(data) == [{"id": "a", "text": "First phrase."},
                          {"id": "b", "text": "Second phrase."}]
    (transcripts / "empty.txt").write_text(" ")
    with pytest.raises(ValueError, match="Empty"):
        CustomDirDataset(tmp_path)


def test_chunking_preserves_all_words_and_numbers():
    text = normalize_english("In 1926, Shostakovich wrote music. " + "Another word " * 40)
    chunks = split_text(text, 60)
    assert " ".join(chunks) == text
    assert all(len(chunk) <= 60 for chunk in chunks)
    assert "nineteen twenty-six" in text
    assert not any(c.isdigit() for c in text)


def test_acoustic_limit_retries_without_losing_words():
    class LimitedAcoustic:
        def encode(self, text):
            if len(text.split()) > 4:
                raise RuntimeError("decoder_limit")
            return torch.zeros(1, 80, 3)
    synth = SpeechSynthesizer.__new__(SpeechSynthesizer)
    synth.acoustic = LimitedAcoustic()
    synth.sample_rate = 22050
    synth.vocode = lambda mel: torch.zeros(mel.shape[-1] * 256)
    text = "Every single word must remain in this entire generated sentence."
    audio, info = synth.text_to_audio(text, pause_seconds=0)
    assert " ".join(row["text"] for row in info["chunks"]) == text
    assert audio.numel() == len(info["chunks"]) * 3 * 256


def make_checkpoint(path):
    generator = dict(_target_="src.model.HiFiGANGenerator", initial_channels=32,
                     resblock_kernels=[3], resblock_dilations=[1])
    model = HiFiGANGenerator(initial_channels=32, resblock_kernels=[3],
                            resblock_dilations=[1])
    mel = dict(_target_="src.transforms.mel_spectrogram.MelSpectrogram",
               sample_rate=22050, n_fft=1024, win_length=1024, hop_length=256,
               n_mels=80, f_min=0.0, f_max=8000.0, log_floor=1e-5)
    torch.save(dict(global_step=51664, generator=model.state_dict(),
                    config=dict(generator=generator, mel=mel)), path)


def test_checkpoint_and_stereo_resampling(tmp_path):
    torch.set_num_threads(2)
    checkpoint = tmp_path / "last.pt"
    make_checkpoint(checkpoint)
    synth = SpeechSynthesizer(checkpoint, device="cpu")
    t = torch.arange(4410) / 44100
    x = .1 * torch.sin(2 * torch.pi * 220 * t)
    sf.write(tmp_path / "reference.wav", torch.stack([x, x], dim=1).numpy(), 44100)
    audio, info = synth.resynthesize(tmp_path / "reference.wav")
    assert info["original_sample_rate"] == 44100
    assert audio.shape == (2205,)
    assert torch.isfinite(audio).all()
    with pytest.raises(ValueError, match="Expected step"):
        SpeechSynthesizer(checkpoint, device="cpu", expected_step=1)


def test_compact_export_preserves_generator_and_protects_training_state(tmp_path):
    from export_vocoder import export_vocoder

    checkpoint = tmp_path / "training.pt"
    compact = tmp_path / "inference.pt"
    make_checkpoint(checkpoint)
    original_bytes = checkpoint.read_bytes()
    export_vocoder(checkpoint, compact)
    safe_state = torch.load(compact, map_location="cpu", weights_only=True)
    assert safe_state["format"] == "hifigan_inference_v1"
    a = SpeechSynthesizer(checkpoint, "cpu")
    b = SpeechSynthesizer(compact, "cpu")
    with torch.inference_mode():
        mel = torch.randn(1, 80, 4)
        torch.testing.assert_close(a.generator(mel), b.generator(mel), rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        export_vocoder(checkpoint, checkpoint)
    assert checkpoint.read_bytes() == original_bytes
