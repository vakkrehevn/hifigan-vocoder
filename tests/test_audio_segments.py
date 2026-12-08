import unittest

import torch

from src.datasets.audio_segments import AudioSegmentCollator
from src.transforms.mel_spectrogram import MelSpectrogram


class AudioSegmentTests(unittest.TestCase):
    def test_crop_and_frame_centers(self):
        torch.manual_seed(1)
        mel = MelSpectrogram()
        collate = AudioSegmentCollator(mel, segment_frames=8, hop_length=256)
        audio = torch.randn(4096)
        result = collate([{"audio": audio, "start_sample": 768}])
        self.assertTrue(torch.equal(result["audio"][0, 0], audio[768:2816]))
        segment_mel = result["mel"][0]
        whole_mel = mel(audio)
        # Frames 2..6 have full windows inside the crop, without boundary padding.
        torch.testing.assert_close(segment_mel[:, 2:7], whole_mel[:, 5:10])
        self.assertEqual(tuple(segment_mel.shape), (80, 8))
        self.assertEqual(tuple(mel(result["audio"].squeeze(1)).shape), (1, 80, 9))

    def test_short_audio_padding_and_validation(self):
        collate = AudioSegmentCollator(MelSpectrogram(), segment_frames=3, hop_length=256)
        audio = torch.arange(20, dtype=torch.float32)
        result = collate([{"audio": audio}])
        self.assertEqual(result["valid_samples"].tolist(), [20])
        self.assertEqual(result["start_sample"].tolist(), [0])
        self.assertTrue(torch.equal(result["audio"][0, 0, :20], audio))
        self.assertEqual(result["audio"][0, 0, 20:].count_nonzero().item(), 0)
        self.assertTrue(torch.isfinite(result["mel"]).all())
        with self.assertRaises(ValueError):
            collate([{"audio": torch.empty(0)}])
        with self.assertRaises(ValueError):
            AudioSegmentCollator(MelSpectrogram(), segment_frames=3, hop_length=128)


if __name__ == "__main__":
    unittest.main()
