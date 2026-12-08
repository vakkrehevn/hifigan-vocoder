"""LJSpeech WAV loading and explicit, reproducible train/validation splits."""

import csv
import hashlib
import json
import random
from pathlib import Path

import torchaudio
from torch.utils.data import Dataset


def read_metadata(root):
    root = Path(root)
    records = {}
    with (root / "metadata.csv").open(encoding="utf-8", newline="") as file:
        for line, row in enumerate(csv.reader(file, delimiter="|"), start=1):
            if len(row) != 3 or not row[0] or Path(row[0]).name != row[0]:
                raise ValueError(f"Invalid metadata row {line}")
            identifier, text, normalized_text = row
            if identifier in records:
                raise ValueError(f"Duplicate utterance ID: {identifier}")
            records[identifier] = {"text": text, "normalized_text": normalized_text}
    if not records:
        raise ValueError("metadata.csv is empty")
    return records


def create_split(root, output_path, val_count=500, seed=42):
    """Persist one explicit split; reject changing an existing split in place."""
    ids = sorted(read_metadata(root))
    if not 0 < val_count < len(ids):
        raise ValueError("val_count must leave at least one train and validation item")
    random.Random(seed).shuffle(ids)
    split = {"seed": seed, "train": sorted(ids[val_count:]), "val": sorted(ids[:val_count])}
    output_path = Path(output_path)
    if output_path.exists():
        with output_path.open(encoding="utf-8") as file:
            if json.load(file) != split:
                raise ValueError("existing split differs; choose another output path")
        return split
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(split, file, ensure_ascii=False, indent=2)
        file.write("\n")
    return split


class LJSpeechDataset(Dataset):
    """Read a saved split; train crops are random, validation starts at zero."""

    def __init__(self, root, split_path, split, sample_rate=22050):
        if split not in ("train", "val"):
            raise ValueError("split must be train or val")
        self.root = Path(root)
        self.records = read_metadata(self.root)
        with Path(split_path).open(encoding="utf-8") as file:
            partitions = json.load(file)
        train, val = partitions["train"], partitions["val"]
        if not isinstance(train, list) or not isinstance(val, list):
            raise ValueError("split lists must be arrays")
        if not train or not val or len(set(train + val)) != len(train) + len(val):
            raise ValueError("split lists must be nonempty and contain unique IDs")
        if set(train + val) != set(self.records):
            raise ValueError("split IDs must match metadata.csv exactly")
        self.ids = partitions[split]
        self.split = split
        self.sample_rate = sample_rate
        self.crop_epoch = None
        self.crop_seed = None

    def set_epoch(self, epoch, seed):
        self.crop_epoch, self.crop_seed = epoch, seed

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        identifier = self.ids[index]
        path = self.root / "wavs" / f"{identifier}.wav"
        audio, sample_rate = torchaudio.load(path, normalize=True)
        if sample_rate != self.sample_rate:
            raise ValueError(f"{path}: expected {self.sample_rate} Hz, got {sample_rate} Hz")
        if audio.ndim != 2 or audio.shape[0] != 1:
            raise ValueError(f"{path}: expected mono audio")
        item = {"id": identifier, "audio": audio.squeeze(0)}
        if self.split == "val":
            item["start_sample"] = 0
        elif self.crop_epoch is not None:
            key = f"{self.crop_seed}:{self.crop_epoch}:{identifier}".encode("utf-8")
            item["crop_seed"] = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
        return item
