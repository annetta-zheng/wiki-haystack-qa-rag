#!/usr/bin/env python3
"""Download enwiki-1gb.zip and put enwiki-1gb.xml where every entry point reads it
(data/enwiki/enwiki-1gb.xml, defined once in src/data_paths.py)."""
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from data_paths import DATA_DIR, DATA_XML, REPO_ROOT, XML_FILENAME  # noqa: E402

DATA_DOWNLOAD_URL = os.environ.get("DATA_DOWNLOAD_URL", "")


def _find_xml(root):
    """Path of XML_FILENAME anywhere under root, or None."""
    return next(Path(root).rglob(XML_FILENAME), None)


def install_from_zip(zip_path, target=DATA_XML):
    """Extract zip_path into a temp dir and move enwiki-1gb.xml to target,
    whatever folder the archive keeps it in. Raises if the archive lacks it."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp)
        found = _find_xml(tmp)
        if found is None:
            raise FileNotFoundError(f"{XML_FILENAME} not found inside {zip_path}")
        shutil.move(str(found), str(target))
    return target


def download_and_extract_data():
    rel = os.path.relpath(DATA_XML, REPO_ROOT)
    if os.path.exists(DATA_XML):
        print(f"✓ {rel} already exists")
        return

    if not DATA_DOWNLOAD_URL:
        print("ERROR: set DATA_DOWNLOAD_URL to a URL of enwiki-1gb.zip,")
        print(f"or place {XML_FILENAME} at {rel} yourself.")
        sys.exit(1)

    os.makedirs(DATA_DIR, exist_ok=True)
    zip_path = Path(DATA_DIR) / "enwiki-1gb.zip"
    print("Downloading Wikipedia data file (~1 GB)...")
    try:
        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                percent = min(100, (downloaded * 100) // total_size)
                print(f"\rDownloading: {percent}% ({downloaded // (1024*1024)}MB / "
                      f"{total_size // (1024*1024)}MB)", end="", flush=True)

        urllib.request.urlretrieve(DATA_DOWNLOAD_URL, zip_path, reporthook=show_progress)
        print("\n✓ Download completed")
        install_from_zip(zip_path)
        print(f"✓ Extracted to {rel}")
    except Exception as e:
        print(f"\nERROR downloading or extracting data: {e}")
        sys.exit(1)
    finally:
        if zip_path.exists():
            zip_path.unlink()


if __name__ == "__main__":
    print("=== Wikipedia Data Setup ===")
    download_and_extract_data()
    print("\nSetup complete. Run the examples with: cd src && python qa_agent.py")
