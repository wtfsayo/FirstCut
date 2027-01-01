"""Fetch pinned data files once. Never download model code."""

import hashlib
import os
import shutil
import subprocess as sp
import sys
from contextlib import contextmanager
from pathlib import Path

WHISPER = (
    "https://huggingface.co/Systran/faster-whisper-base.en/resolve/3d3d5dee26484f91867d81cb899cfcf72b96be6c"
)
WHISPER_FILES = {
    "model.bin": "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef",
    "config.json": "f3bc3821e9fc76a27bae538e11ae5b677dcdd352b4600429ce7951d398569aeb",
    "tokenizer.json": "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df",
    "vocabulary.txt": "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf",
}
WORDNET = "https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora"
WORDNET_FILES = {"wordnet.zip": "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59"}


def fetch(group, base, files):
    root = Path(os.environ.get("FIRSTCUT_CACHE", Path.home() / ".cache" / "firstcut")).expanduser()
    folder = root.resolve() / group
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in files.items():
        target = folder / Path(name).name
        if target.is_file() and not target.with_name(target.name + ".aria2").exists():
            with target.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Checksum mismatch. Remove {target} and fetch the model again.")
            continue
        if not shutil.which("aria2c"):
            raise ValueError(
                f"Install aria2 to download {group} or point FIRSTCUT_CACHE to a prepared cache."
            )
        print(f"Downloading {group}/{target.name}", file=sys.stderr)
        sp.run(
            [
                "aria2c",
                "--no-conf",
                "-c",
                "--auto-file-renaming=false",
                "--max-tries=2",
                "--quiet=true",
                "--checksum=sha-256=" + digest,
                "-d",
                folder,
                "-o",
                target.name,
                f"{base}/{name}",
            ],
            check=True,
            timeout=240,
        )
    return folder


def whisper():
    return fetch("whisper", WHISPER, WHISPER_FILES)


def wordnet():
    return fetch("corpora", WORDNET, WORDNET_FILES) / "wordnet.zip"


@contextmanager
def english_nouns():
    from nltk import data
    from nltk.corpus import wordnet as corpus

    root = str(wordnet().parent.parent)
    data.path.insert(0, root)
    try:
        # WordNet opens data.noun lazily on the first synset lookup.
        yield corpus
    finally:
        data.path.remove(root)
