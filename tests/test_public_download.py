from zipfile import ZipFile

import pytest

from src.datasets.custom_dir import CustomDirDataset
from src.datasets.public_download import extract_dataset_zip


@pytest.mark.parametrize("prefix", ["", "test_data/"])
def test_finds_flat_or_nested_dataset(tmp_path, prefix):
    archive = tmp_path / "data.zip"
    with ZipFile(archive, "w") as zipped:
        zipped.writestr(prefix + "transcriptions/example.txt", "Hello world.")
    root = extract_dataset_zip(archive, tmp_path / "extracted")
    assert CustomDirDataset(root)[0] == {"id": "example", "text": "Hello world."}


def test_archive_cannot_write_outside_destination(tmp_path):
    archive = tmp_path / "data.zip"
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("../escaped.txt", "unexpected")
        zipped.writestr("transcriptions/example.txt", "Hello.")
    with pytest.raises(ValueError, match="Invalid ZIP entry"):
        extract_dataset_zip(archive, tmp_path / "extracted")
    assert not (tmp_path / "escaped.txt").exists()
