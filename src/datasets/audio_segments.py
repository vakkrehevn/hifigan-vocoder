import torch
from torch.nn import functional as F


class AudioSegmentCollator:
    """Prepare aligned fixed-length mono waveform segments and conditioning mel.

    Each item contains a floating-point mono ``audio`` tensor [samples], already
    at the mel transform's sample rate. Optional ``start_sample`` fixes the crop
    start; otherwise a uniformly random valid sample offset is used. Short audio
    is zero-padded on the right, and ``valid_samples`` records its real length.
    """

    def __init__(self, mel_transform, segment_frames, hop_length):
        if not isinstance(segment_frames, int) or segment_frames < 1:
            raise ValueError("segment_frames must be a positive integer")
        if not isinstance(hop_length, int) or hop_length < 1:
            raise ValueError("hop_length must be a positive integer")
        transform = mel_transform.transform
        if transform.spectrogram.hop_length != hop_length:
            raise ValueError("hop_length must match the mel transform")
        if not transform.spectrogram.center or transform.spectrogram.pad != 0:
            raise ValueError("segment alignment requires center=True and pad=0")
        if transform.spectrogram.n_fft % 2:
            raise ValueError("segment alignment requires an even n_fft")
        self.mel_transform = mel_transform
        self.segment_frames = segment_frames
        self.hop_length = hop_length
        self.segment_samples = segment_frames * hop_length
        if self.segment_samples <= mel_transform.n_fft // 2:
            raise ValueError("segment too short for mel reflect padding")

    def __call__(self, items):
        if not items:
            raise ValueError("cannot collate an empty batch")
        segments, starts, lengths = [], [], []
        for item in items:
            audio = item["audio"]
            if not isinstance(audio, torch.Tensor) or audio.ndim != 1:
                raise ValueError("each audio must be a mono tensor [samples]")
            if not torch.is_floating_point(audio) or audio.numel() == 0:
                raise ValueError("audio must contain floating-point samples")
            max_start = max(audio.numel() - self.segment_samples, 0)
            start = item.get("start_sample")
            if start is None:
                generator = None
                if "crop_seed" in item:
                    generator = torch.Generator().manual_seed(item["crop_seed"])
                start = torch.randint(max_start + 1, (), generator=generator).item()
            if not isinstance(start, int) or not 0 <= start <= max_start:
                raise ValueError("start_sample must be a valid crop offset")
            segment = audio[start : start + self.segment_samples]
            valid = segment.numel()
            segment = F.pad(segment, (0, self.segment_samples - valid))
            segments.append(segment)
            starts.append(start)
            lengths.append(valid)

        audio_batch = torch.stack(segments)
        full_mel = self.mel_transform(audio_batch)
        if full_mel.shape[-1] != self.segment_frames + 1:
            raise ValueError("mel frame count does not match the alignment rule")
        # The final frame is centered at segment_samples, outside [0, T).
        result = {
            "audio": audio_batch.unsqueeze(1),
            "mel": full_mel[..., :-1],
            "start_sample": torch.tensor(starts, dtype=torch.long),
            "valid_samples": torch.tensor(lengths, dtype=torch.long),
        }
        if any("id" in item for item in items):
            if not all("id" in item for item in items):
                raise ValueError("either every item or no item must contain an id")
            result["id"] = [item["id"] for item in items]
        return result
