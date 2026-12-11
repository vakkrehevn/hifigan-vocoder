"""Download a public Yandex Disk ZIP and locate its transcription dataset."""

import hashlib
import json
import shutil
import stat
from pathlib import Path
from urllib.parse import urlparse
from zipfile import ZipFile

import requests


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_dataset_zip(archive, destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as zipped:
        members = zipped.infolist()
        if len(members) > 10000 or sum(x.file_size for x in members) > 2 * 1024**3:
            raise ValueError("Dataset ZIP exceeds the supported size")
        for member in members:
            relative = Path(member.filename)
            target = (destination / relative).resolve()
            if (relative.is_absolute() or ".." in relative.parts
                    or not target.is_relative_to(destination)
                    or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError(f"Invalid ZIP entry: {member.filename}")
        if zipped.testzip() is not None:
            raise ValueError("Dataset ZIP has a CRC error")
        for member in members:
            target = destination / member.filename
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
    roots = [p.parent for p in destination.rglob("transcriptions")
             if p.is_dir() and any(p.glob("*.txt"))]
    if len(roots) != 1:
        raise ValueError(f"Expected one transcriptions directory, found {len(roots)}")
    return roots[0]


def download_yandex_zip(public_url, output_dir, expected_sha256=None):
    host = (urlparse(public_url).hostname or "").lower()
    if not any(host == suffix or host.endswith("." + suffix)
               for suffix in ("yandex.ru", "yandex.com", "yadi.sk")):
        raise ValueError("Expected a public Yandex Disk URL")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    base = "https://cloud-api.yandex.net/v1/disk/public/resources"
    response = requests.get(base, params={"public_key": public_url}, timeout=30)
    response.raise_for_status()
    metadata = response.json()
    if metadata.get("type") != "file" or not metadata.get("name", "").lower().endswith(".zip"):
        raise ValueError("Public URL must point to a ZIP file")
    remote_hash = metadata.get("sha256")
    if expected_sha256 and remote_hash and remote_hash != expected_sha256:
        raise ValueError("Public dataset has changed: SHA256 mismatch")
    expected_hash = expected_sha256 or remote_hash
    archive = output_dir / "dataset.zip"
    if not (archive.is_file() and expected_hash and sha256_file(archive) == expected_hash):
        response = requests.get(base + "/download", params={"public_key": public_url}, timeout=30)
        response.raise_for_status()
        download_url = response.json()["href"]
        temporary = archive.with_suffix(".zip.part")
        with requests.get(download_url, stream=True, timeout=(30, 60)) as data:
            data.raise_for_status()
            with temporary.open("wb") as file:
                for block in data.iter_content(1024 * 1024):
                    if block:
                        file.write(block)
        actual_hash = sha256_file(temporary)
        if expected_hash and actual_hash != expected_hash:
            temporary.unlink(missing_ok=True)
            raise ValueError("Downloaded dataset SHA256 mismatch")
        temporary.replace(archive)
    actual_hash = sha256_file(archive)
    # Each ZIP gets a separate root so a changed dataset cannot leave stale IDs.
    root = extract_dataset_zip(archive, output_dir / actual_hash[:16])
    manifest = dict(public_url=public_url, archive_name=metadata["name"],
                    archive_bytes=archive.stat().st_size, sha256=actual_hash,
                    dataset_root=str(root))
    (output_dir / "download_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return root
