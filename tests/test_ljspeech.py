import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torchaudio
from hydra import compose, initialize

from src.datasets.data_utils import get_dataloaders
from src.datasets.ljspeech import LJSpeechDataset, create_split


class LJSpeechTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "LJSpeech-1.1"
        (self.root / "wavs").mkdir(parents=True)
        self.split_path = Path(self.temp.name) / "split.json"
        lines = []
        for i in range(6):
            identifier = f"LJ001-{i:04d}"
            lines.append(f"{identifier}|Text {i}|Text {i}\n")
            waveform = torch.linspace(-0.5, 0.5, 2048).unsqueeze(0)
            torchaudio.save(str(self.root / "wavs" / f"{identifier}.wav"), waveform, 22050)
        (self.root / "metadata.csv").write_text("".join(lines), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_splits_and_hydra_loaders(self):
        split = create_split(self.root, self.split_path, val_count=2, seed=42)
        self.assertEqual(split, create_split(self.root, self.split_path, val_count=2, seed=42))
        self.assertEqual(json.loads(self.split_path.read_text(encoding="utf-8")), split)
        self.assertFalse(set(split["train"]) & set(split["val"]))
        self.assertEqual(len(split["train"]), 4)
        self.assertEqual(len(split["val"]), 2)
        with self.assertRaises(ValueError):
            create_split(self.root, self.split_path, val_count=2, seed=99)

        env = {"LJSPEECH_ROOT": str(self.root), "LJSPEECH_SPLIT": str(self.split_path)}
        with patch.dict(os.environ, env), initialize(version_base=None, config_path="../src/configs"):
            cfg = compose(
                config_name="baseline",
                overrides=["datasets=ljspeech", "dataloader=ljspeech", "dataloader.batch_size=2",
                           "+mel=default", "+collate=hifigan", "collate.segment_frames=3"],
            )
            loaders, _ = get_dataloaders(cfg, "cpu")
            train_batch = next(iter(loaders["train"]))
            val_first = next(iter(loaders["val"]))
            val_second = next(iter(loaders["val"]))
        self.assertEqual(tuple(train_batch["audio"].shape), (2, 1, 768))
        self.assertEqual(tuple(train_batch["mel"].shape), (2, 80, 3))
        self.assertTrue(set(train_batch["id"]).issubset(split["train"]))
        self.assertEqual(val_first["id"], val_second["id"])
        self.assertEqual(val_first["start_sample"].tolist(), [0, 0])
        self.assertTrue(torch.equal(val_first["audio"], val_second["audio"]))
        self.assertTrue(torch.equal(val_first["mel"], val_second["mel"]))
        torch.manual_seed(2)
        starts = [next(iter(loaders["train"]))["start_sample"].tolist() for _ in range(3)]
        self.assertGreater(len({value for batch in starts for value in batch}), 1)

    def test_audio_format_and_manifest_validation(self):
        split = create_split(self.root, self.split_path, val_count=2)
        data = LJSpeechDataset(self.root, self.split_path, "val")
        path = self.root / "wavs" / f"{split['val'][0]}.wav"
        torchaudio.save(str(path), torch.zeros(1, 1024), 16000)
        with self.assertRaisesRegex(ValueError, "expected 22050 Hz"):
            data[0]
        torchaudio.save(str(path), torch.zeros(2, 1024), 22050)
        with self.assertRaisesRegex(ValueError, "expected mono"):
            data[0]
        split["val"].append(split["train"][0])
        self.split_path.write_text(json.dumps(split), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unique IDs"):
            LJSpeechDataset(self.root, self.split_path, "train")


if __name__ == "__main__":
    unittest.main()
