import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm, weight_norm


def _validate_audio(audio):
    if audio.ndim != 3 or audio.shape[1] != 1 or audio.shape[-1] == 0:
        raise ValueError("audio must have shape [batch, 1, positive samples]")
    if not torch.is_floating_point(audio):
        raise TypeError("audio must contain floating-point samples")


def _scaled(value, multiplier):
    result = int(value * multiplier)
    if result < 1 or result != value * multiplier:
        raise ValueError("channel_multiplier must produce positive integer channel sizes")
    return result


class PeriodDiscriminator(nn.Module):
    """Examine a waveform reshaped into columns separated by one period."""

    def __init__(self, period, negative_slope=0.1, channel_multiplier=1.0):
        super().__init__()
        if period < 2:
            raise ValueError("period must be at least 2")
        self.period = period
        self.negative_slope = negative_slope
        channels = (1,) + tuple(_scaled(c, channel_multiplier) for c in (32, 128, 512, 1024, 1024))
        self.layers = nn.ModuleList(
            weight_norm(
                nn.Conv2d(
                    channels[i], channels[i + 1], (5, 1),
                    stride=(3 if i < 4 else 1, 1), padding=(2, 0),
                )
            )
            for i in range(len(channels) - 1)
        )
        self.output = weight_norm(nn.Conv2d(channels[-1], 1, (3, 1), padding=(1, 0)))

    def forward(self, audio):
        _validate_audio(audio)
        batch, _, length = audio.shape
        padding = (-length) % self.period
        if padding:
            # Reflection needs pad < length; replicate also handles tiny inputs.
            mode = "reflect" if padding < length else "replicate"
            audio = F.pad(audio, (0, padding), mode=mode)
        x = audio.reshape(batch, 1, -1, self.period)
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), self.negative_slope)
            features.append(x)
        return self.output(x).flatten(1), features


class MultiPeriodDiscriminator(nn.Module):
    """Return a score and hidden feature list for each period."""

    def __init__(self, periods=(2, 3, 5, 7, 11), negative_slope=0.1, channel_multiplier=1.0):
        super().__init__()
        if not periods or len(set(periods)) != len(periods):
            raise ValueError("periods must be nonempty and distinct")
        self.discriminators = nn.ModuleList(
            PeriodDiscriminator(period, negative_slope, channel_multiplier) for period in periods
        )

    def forward(self, audio):
        results = [discriminator(audio) for discriminator in self.discriminators]
        return [score for score, _ in results], [features for _, features in results]


class ScaleDiscriminator(nn.Module):
    """Score one temporal scale; return scores and post-activation features."""

    def __init__(self, use_spectral_norm=False, negative_slope=0.1, channel_multiplier=1.0):
        super().__init__()
        self.negative_slope = negative_slope
        normalize = spectral_norm if use_spectral_norm else weight_norm
        # (input channels, output channels, kernel, stride, groups)
        specs = (
            (1, 128, 15, 1, 1),
            (128, 128, 41, 2, 4),
            (128, 256, 41, 2, 16),
            (256, 512, 41, 4, 16),
            (512, 1024, 41, 4, 16),
            (1024, 1024, 41, 1, 16),
            (1024, 1024, 5, 1, 1),
        )
        self.layers = nn.ModuleList()
        for cin, cout, kernel, stride, groups in specs:
            in_channels = 1 if cin == 1 else _scaled(cin, channel_multiplier)
            out_channels = _scaled(cout, channel_multiplier)
            scaled_groups = max(1, int(groups * channel_multiplier)) if groups > 1 else 1
            self.layers.append(normalize(nn.Conv1d(
                in_channels, out_channels, kernel, stride=stride,
                groups=scaled_groups, padding=kernel // 2,
            )))
        self.output = normalize(nn.Conv1d(_scaled(1024, channel_multiplier), 1, 3, padding=1))

    def forward(self, audio):
        _validate_audio(audio)
        features = []
        x = audio
        for layer in self.layers:
            x = F.leaky_relu(layer(x), self.negative_slope)
            features.append(x)
        return self.output(x).flatten(1), features


class MultiScaleDiscriminator(nn.Module):
    """Evaluate raw audio and two successively average-pooled scales."""

    def __init__(self, negative_slope=0.1, channel_multiplier=1.0):
        super().__init__()
        self.discriminators = nn.ModuleList(
            ScaleDiscriminator(use_spectral_norm=(i == 0), negative_slope=negative_slope,
                               channel_multiplier=channel_multiplier)
            for i in range(3)
        )
        self.pool = nn.AvgPool1d(kernel_size=4, stride=2, padding=2)

    def forward(self, audio):
        _validate_audio(audio)
        results = []
        x = audio
        for i, discriminator in enumerate(self.discriminators):
            if i:
                x = self.pool(x)
            results.append(discriminator(x))
        return [score for score, _ in results], [features for _, features in results]
