from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


@contextmanager
def _freeze_parameters(modules):
    """Keep the input gradient while avoiding discriminator parameter gradients."""
    parameters = list(dict.fromkeys(p for module in modules for p in module.parameters()))
    previous = [p.requires_grad for p in parameters]
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, requires_grad in zip(parameters, previous):
            parameter.requires_grad_(requires_grad)


def _check_audio_pair(real_audio, generated_audio):
    if real_audio.ndim != 3 or real_audio.shape[1] != 1:
        raise ValueError("real_audio must have shape [batch, 1, samples]")
    if real_audio.shape != generated_audio.shape:
        raise ValueError("real and generated audio must have identical shapes and lengths")


def discriminator_loss(discriminators, real_audio, generated_audio):
    """LSGAN discriminator objective; generated audio cannot update the generator."""
    _check_audio_pair(real_audio, generated_audio)
    if not discriminators:
        raise ValueError("at least one discriminator is required")
    loss = real_audio.new_zeros(())
    for discriminator in discriminators:
        real_scores, _ = discriminator(real_audio.detach())
        fake_scores, _ = discriminator(generated_audio.detach())
        loss = loss + sum((score - 1).square().mean() for score in real_scores)
        loss = loss + sum(score.square().mean() for score in fake_scores)
    return {"loss": loss}


class GeneratorLoss(nn.Module):
    """Adversarial, feature matching and waveform-derived mel L1 objectives."""

    def __init__(self, mel_transform, feature_weight=2.0, mel_weight=45.0):
        super().__init__()
        self.mel_transform = mel_transform
        self.feature_weight = feature_weight
        self.mel_weight = mel_weight

    def forward(self, discriminators, real_audio, generated_audio):
        _check_audio_pair(real_audio, generated_audio)
        if not discriminators:
            raise ValueError("at least one discriminator is required")
        adversarial = generated_audio.new_zeros(())
        feature_matching = generated_audio.new_zeros(())
        # Do not keep a reference graph, but retain the fake path to the waveform.
        with _freeze_parameters(discriminators):
            for discriminator in discriminators:
                with torch.no_grad():
                    _, real_features = discriminator(real_audio.detach())
                fake_scores, fake_features = discriminator(generated_audio)
                if len(real_features) != len(fake_features):
                    raise ValueError("discriminator feature branch counts do not match")
                adversarial = adversarial + sum(
                    (score - 1).square().mean() for score in fake_scores
                )
                for real_branch, fake_branch in zip(real_features, fake_features):
                    if len(real_branch) != len(fake_branch):
                        raise ValueError("discriminator feature layer counts do not match")
                    for real_feature, fake_feature in zip(real_branch, fake_branch):
                        if real_feature.shape != fake_feature.shape:
                            raise ValueError("discriminator feature shapes do not match")
                        feature_matching = feature_matching + F.l1_loss(
                            fake_feature, real_feature.detach()
                        )
        with torch.no_grad():
            real_mel = self.mel_transform(real_audio.detach().squeeze(1))
        fake_mel = self.mel_transform(generated_audio.squeeze(1))
        if real_mel.shape != fake_mel.shape:
            raise ValueError("real and generated mel shapes do not match")
        mel = F.l1_loss(fake_mel, real_mel)
        return {
            "loss": adversarial + self.feature_weight * feature_matching + self.mel_weight * mel,
            "adversarial": adversarial,
            "feature_matching": feature_matching,
            "mel": mel,
        }
