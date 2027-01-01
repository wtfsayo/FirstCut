"""Download a licensed recording, edit it, decode both exports and keep the measurements in SQLite."""

import argparse
import hashlib
import json
import sqlite3
import subprocess as sp
from contextlib import closing
from pathlib import Path

from firstcut import analyze, render, research, review


def example(root):
    root.mkdir(parents=True, exist_ok=True)
    catalog = Path(__file__).with_name("sources.json").read_bytes()
    credits = root / "sources.json"
    if credits.exists() and credits.read_bytes() != catalog:
        raise ValueError("Choose a demo directory without an existing source catalog.")
    credits.write_bytes(catalog)
    source = root / "sandra.webm"
    record = json.loads(catalog)[source.name]
    if not source.exists() or source.with_suffix(".webm.aria2").exists():
        sp.run(
            [
                "aria2c",
                "--no-conf",
                "-c",
                "--auto-file-renaming=false",
                "--quiet=true",
                "--checksum=sha-1=" + record["sha1"],
                "-d",
                root,
                "-o",
                source.name,
                record["url"],
            ],
            check=True,
        )
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha1").hexdigest() != record["sha1"]:
            raise ValueError("This is not the example recording. Choose a different folder.")
    return source


def measure(path, frames, credits):
    output = sp.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,nb_read_frames,duration:format_tags=comment",
            "-of",
            "json",
            path,
        ]
    )
    info = json.loads(output)
    streams = {s["codec_type"]: s for s in info["streams"]}
    video, audio = streams["video"], streams["audio"]
    dims = (960, 540) if path.stem == "landscape" else (540, 960)
    assert video["codec_name"] == "h264" and (video["width"], video["height"]) == dims
    assert int(video["nb_read_frames"]) == frames and abs(float(audio["duration"]) - frames / 30) < 0.05
    assert audio["codec_name"] == "aac" and all(c in info["format"]["tags"]["comment"] for c in credits)
    if path.stem == "landscape":
        assert streams["subtitle"]["codec_name"] == "mov_text"
    audio_hash = sp.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
            "-map",
            "0:a:0",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ],
        text=True,
    ).strip()
    return path.stem, *dims, frames, float(audio["duration"]), audio_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--web", action="store_true", help="search online with short transcript subjects")
    parser.add_argument("--engine", choices=("whisper", "vox"), default="whisper")
    args = parser.parse_args()
    source = example(args.folder.resolve())
    folder = source.parent / "cut"
    plan = analyze(str(source), str(folder), engine=args.engine)
    if args.web:
        research(str(folder), share_alike=True)
    audit = review(str(folder))
    assert not audit["missing"] and audit["credits"] and audit["transcript"]
    result = render(str(folder), size=540)
    assert (folder / "captions.srt").stat().st_size > 0
    with closing(sqlite3.connect(folder / "checks.sqlite")) as db, db:
        db.execute(
            "create table exports(aspect text primary key, width integer, height integer, frames integer, audio_seconds real, audio_hash text)"
        )
        db.execute(
            "create table edit(source_seconds real, edited_seconds real, cuts integer, flagged integer, cutaways integer)"
        )
        db.execute(
            "insert into edit values(?,?,?,?,?)",
            (
                plan["source_seconds"],
                audit["seconds"],
                len(audit["cuts"]),
                len(audit["flagged"]),
                len(audit["cutaways"]),
            ),
        )
        for path in result["videos"]:
            db.execute(
                "insert into exports values(?,?,?,?,?,?)",
                measure(Path(path), result["frames"], audit["credits"]),
            )
        assert db.execute("select count(*),count(distinct audio_hash) from exports").fetchone() == (2, 1)
    print(json.dumps({**result, "cutaways": audit["cutaways"], "skipped": audit["skipped"]}, indent=2))


if __name__ == "__main__":
    main()
