from pathlib import Path

from torch.utils.data import Dataset


class CustomDirDataset(Dataset):
    """UTF-8 transcripts in root/transcriptions/<utterance_id>.txt."""

    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.paths = sorted((self.root / "transcriptions").glob("*.txt"))
        if not self.paths:
            raise FileNotFoundError(f"No transcriptions/*.txt in {self.root}")
        self.records = []
        for path in self.paths:
            text = " ".join(path.read_text(encoding="utf-8-sig").split())
            if not text:
                raise ValueError(f"Empty transcription: {path}")
            self.records.append({"id": path.stem, "text": text})

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return dict(self.records[index])
