"""Where the data file lives. setup.py, qa_agent.py, run_dev.py and the verify
scripts all read the path from here, so they can't drift apart."""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
XML_FILENAME = "enwiki-1gb.xml"
DATA_XML = os.path.join(DATA_DIR, "enwiki", XML_FILENAME)


def missing_data_message():
    rel = os.path.relpath(DATA_XML, REPO_ROOT)
    return (f"Data file not found: {rel}\n"
            f"Run `DATA_DOWNLOAD_URL=... python setup.py` from the repo root, "
            f"or place {XML_FILENAME} at {rel} yourself.")
