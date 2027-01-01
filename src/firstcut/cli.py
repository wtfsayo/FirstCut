"""Turn a single-speaker English recording into an editable video project."""

import argparse
import json
import shutil
import subprocess
from importlib.metadata import version
from typing import get_args

from . import api, models
from .clipmatch import weights


def doctor():
    tools = {name: shutil.which(name) for name in ("ffmpeg", "ffprobe", "aria2c", "pdftotext", "tesseract")}
    for name in ("ffmpeg", "ffprobe"):
        if not tools[name]:
            raise ValueError(f"Install FFmpeg with {name} on PATH.")
    for option, needed in (
        ("-filters", ("arnndn", "adynamicequalizer", "loudnorm")),
        ("-encoders", ("libx264", "aac")),
    ):
        available = subprocess.check_output(["ffmpeg", "-hide_banner", option], text=True)
        missing = set(needed) - set(available.split())
        if missing:
            raise ValueError(f"Install FFmpeg with {', '.join(sorted(missing))} support.")
    return {"version": version("firstcut-video"), "tools": tools}


def prepare(web=False):
    paths = {"whisper": str(models.whisper())}
    if web:
        paths.update(clip=str(weights()), wordnet=str(models.wordnet()))
    return paths


def main():
    parser = argparse.ArgumentParser(prog="firstcut", description=__doc__)
    parser.add_argument("--version", action="version", version="FirstCut " + version("firstcut-video"))
    commands = parser.add_subparsers(required=True)
    for fn in (api.analyze, api.edit, api.research, api.review, api.render):
        cmd = commands.add_parser(fn.__name__, help=fn.__doc__, description=fn.__doc__)
        cmd.set_defaults(run=fn)
        if fn in (api.analyze, api.edit):
            cmd.add_argument("source", help="recording, or a project with --restyle")
            cmd.add_argument("-o", "--output", help="new project directory")
            cmd.add_argument("--engine", choices=get_args(api.Engine), default="whisper")
            cmd.add_argument("--dialogue", help="full-length aligned audio track")
            cmd.add_argument("--review", dest="notes", help="source-time corrections and cuts in JSON")
            cmd.add_argument("--visuals", help="JSON with a hook, credits, inserts or a reviewed library")
            cmd.add_argument("--restyle", action="store_true", help="keep words and cuts, rebuild visuals")
        else:
            cmd.add_argument("project", help="project folder or edit.json")
        if fn == api.edit:
            cmd.add_argument(
                "--auto-broll", action="store_true", help="send subject queries to web providers"
            )
            cmd.add_argument("--plan-only", action="store_true", help="stop before rendering")
        if fn in (api.research, api.edit):
            cmd.add_argument(
                "--archive", action="append", help="reviewed local archive JSON; repeat for more"
            )
            cmd.add_argument("--share-alike", action="store_true", help="allow CC BY-SA 4.0 cutaways")
        if fn in (api.render, api.edit):
            cmd.add_argument("--aspect", choices=get_args(api.Aspect), default="both")
            cmd.add_argument(
                "--size", type=int, choices=get_args(api.Size), default=1080, help="short edge in pixels"
            )
            cmd.add_argument("--start", type=float, default=0, help="first source second")
            cmd.add_argument("--end", type=float, help="stop before this source second")
            cmd.add_argument("--quiet-graphics", action="store_true", help="mute optional graphic effects")
    commands.add_parser("doctor", help="check FFmpeg and list supporting tools").set_defaults(run=doctor)
    setup = commands.add_parser("models", help="download and verify the local speech model")
    setup.add_argument("--web", action="store_true", help="also prepare CLIP and WordNet for B-roll")
    setup.set_defaults(run=prepare)
    args = vars(parser.parse_args())
    fn = args.pop("run")
    try:
        print(json.dumps(fn(**args), indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"FirstCut: {exc}\n")
