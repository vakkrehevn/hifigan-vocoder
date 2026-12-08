import torch
from torch import nn
from torchaudio.transforms import MelSpectrogram as AudioMelSpectrogram


class MelSpectrogram(nn.Module):
    """Log-mel features for floating-point mono waveforms at sample_rate.

    Input has shape [time] or [batch, time]. Loading, channel conversion and
    resampling belong to the caller; this module does not change loudness.
    """

    def __init__(
        self,
        sample_rate=22050,
        n_fft=1024,
        win_length=1024,
        hop_length=256,
        n_mels=80,
        f_min=0.0,
        f_max=8000.0,
        log_floor=1e-5,
    ):
        super().__init__()
        if log_floor <= 0:
            raise ValueError("log_floor must be positive")
        self.log_floor = log_floor
        self.n_fft = n_fft
        self.transform = AudioMelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            power=1.0,
            normalized=False,
            center=True,
            pad_mode="reflect",
            norm="slaney",
            mel_scale="slaney",
        )

    def forward(self, audio):
        if audio.ndim not in (1, 2):
            raise ValueError("audio must have shape [time] or [batch, time]")
        if not torch.is_floating_point(audio):
            raise TypeError("audio must contain floating-point samples")
        if audio.shape[-1] <= self.n_fft // 2:
            raise ValueError("audio is too short for reflect padding")
        return self.transform(audio).clamp_min(self.log_floor).log()
