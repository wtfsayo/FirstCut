"""The CLI and the local MCP server share these five project operations."""

import json
import os
import tempfile
from pathlib import Path
from typing import Literal

from .broll import source_inserts
from .director import picture_plan, plan
from .render import attribution, timeline, visible_words
from .render import render as export
from .speech import FPS
from .visuals import brief, placements

Engine = Literal["whisper", "vox"]
Aspect = Literal["both", "landscape", "vertical"]
Size = Literal[360, 540, 720, 1080]


def _project(project):
    path = Path(project).expanduser().resolve(strict=True)
    if path.is_dir():
        path /= "edit.json"
    if path.name != "edit.json":
        raise ValueError("Choose a project directory or its edit.json file.")
    return path.resolve(strict=True)


def _save(path, data):
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        draft = Path(temp) / path.name
        draft.write_text(text, encoding="utf-8")
        draft.replace(path)


def _load(path):
    project = json.loads(path.read_bytes())
    words = json.loads((path.parent / "words.json").read_bytes())
    spans = timeline(project, 0, None)
    return project, words, list(visible_words(words, spans)), sum(b - a for a, b in spans)


def _restyle(path, folder, hook):
    project, words, visible, _ = _load(path)
    kept = [word for word, _ in visible]
    for key in ("source", "dialogue"):
        if key in project:
            project[key] = os.path.relpath((path.parent / project[key]).resolve(strict=True), folder)
    with tempfile.TemporaryDirectory() as temp:
        project.update(picture_plan((folder / project["source"]).resolve(), kept, Path(temp), hook))
    for key in ("inserts", "broll_credit", "visual_credit"):
        project.pop(key, None)
    folder.mkdir(parents=True, exist_ok=False)
    _save(folder / "words.json", words)
    notes = path.parent / "review.json"
    if notes.exists():
        (folder / "review.json").write_bytes(notes.read_bytes())
    (folder / "transcript.txt").write_text(" ".join(w[2] for w in kept) + "\n", encoding="utf-8")
    _save(folder / "edit.json", project)
    return folder / "edit.json"


def _attach(path, visuals, online, share_alike, archive):
    project, _, visible, length = _load(path)
    timed = [timing for _, timing in visible]
    if "inserts" in visuals:
        project["inserts"] = visuals["inserts"]
    inserts = project.setdefault("inserts", [])
    rows = placements(inserts, timed, length, FPS)
    if credit := visuals.get("credit"):
        project["visual_credit"] = credit
    library = visuals.get("library", [])
    if online or library:
        if (path.parent / "broll.json").exists():
            raise ValueError(
                "This project already has a research report. Use edit --restyle -o NEW_FOLDER to start a new search."
            )
        catalog = [entry for file in archive or [] for entry in brief(Path(file), path.parent)["library"]]
        sourced, credit = source_inserts(
            path.parent, project, visible, length, FPS, rows, share_alike, library, online, catalog
        )
        inserts.extend(sourced)
        placements(inserts, timed, length, FPS)
        project["broll_credit"] = credit
    _save(path, project)
    credits = attribution(project)
    if credits:
        (path.parent / "credits.txt").write_text(credits + "\n", encoding="utf-8")


def _create(source, output, dialogue, notes, engine, visuals, restyle, auto_broll, share_alike, archive):
    raw = Path(source).expanduser().resolve(strict=True)
    folder = Path(output).expanduser().resolve() if output else raw.with_name(raw.stem + "-cut")
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise ValueError(f"Choose a new or empty project folder instead of {folder}.")
    hints = brief(Path(visuals) if visuals else None, folder)
    hook = hints.get("hook", "").strip()
    if restyle:
        if not output or dialogue or notes or folder.exists():
            raise ValueError("Restyling needs a new output folder, without a dialogue track or notes.")
        path = _restyle(_project(raw), folder, hook)
    else:
        path = plan(
            raw, folder, Path(dialogue) if dialogue else None, hook, Path(notes) if notes else None, engine
        )
    _attach(path, hints, auto_broll, share_alike, archive)
    return _summary(path)


def analyze(
    source: str,
    output: str | None = None,
    dialogue: str | None = None,
    notes: str | None = None,
    engine: Engine = "whisper",
    visuals: str | None = None,
    restyle: bool = False,
) -> dict:
    """Create an editable plan without rendering. Supply source-time corrections in notes or restyle an existing project in a new folder."""
    return _create(source, output, dialogue, notes, engine, visuals, restyle, False, False, None)


def _summary(path):
    project, words, visible, frames = _load(path)
    return {
        "project": str(path),
        "source_seconds": project["duration"],
        "seconds": frames / FPS,
        "words": len(words),
        "kept_words": len(visible),
        "shots": len(project["shots"]),
        "cuts": len(project["cuts"]),
        "cutaways": len(project.get("inserts", [])),
    }


def review(project: str) -> dict:
    """Inspect current cuts, retained speech, uncertain edits, cutaway times, credits and missing files. Does not write or search."""
    path = _project(project)
    data, _, visible, frames = _load(path)
    rows = placements(data.get("inserts", []), [t for _, t in visible], frames, FPS)
    files = [data["source"]]
    if "dialogue" in data:
        files.append(data["dialogue"])
    files.extend(s["broll"] for s in data["shots"] if "broll" in s)
    files.extend(row[key] for row in rows for key in ("file", "vertical") if key in row)
    notes = path.parent / "review.json"
    audit = json.loads(notes.read_bytes()) if notes.exists() else {}
    report = path.parent / "broll.json"
    research_rows = json.loads(report.read_bytes()) if report.exists() else []
    return {
        "project": str(path),
        "seconds": frames / FPS,
        "source": data["source"],
        "engine": audit.get("engine"),
        "transcript": " ".join(t[2] for _, t in visible),
        "cuts": data["cuts"],
        "flagged": audit.get("review", []),
        "cutaways": [
            {"phrase": r["phrase"], "file": r["file"], "start": r["start"] / FPS, "stop": r["stop"] / FPS}
            for r in rows
        ],
        "skipped": [{"query": r["query"], "reason": r["skipped"]} for r in research_rows if "skipped" in r],
        "credits": attribution(data).splitlines(),
        "missing": [f for f in dict.fromkeys(files) if not (path.parent / f).is_file()],
    }


def research(project: str, share_alike: bool = False, archive: list[str] | None = None) -> dict:
    """Search the web with short subjects including names. Add credited cutaways to a project once, preserving manual inserts."""
    path = _project(project)
    _attach(path, {}, True, share_alike, archive)
    return {**_summary(path), "report": str(path.parent / "broll.json")}


def render(
    project: str,
    aspect: Aspect = "both",
    size: Size = 1080,
    start: float = 0,
    end: float | None = None,
    quiet_graphics: bool = False,
) -> dict:
    """Render a local edit. Start and end are source seconds. Replaces the selected MP4s, captions and audio audit."""
    if aspect not in ("both", "landscape", "vertical") or size not in (360, 540, 720, 1080):
        raise ValueError("Choose both, landscape or vertical and a short edge of 360, 540, 720 or 1080.")
    return export(_project(project), aspect, size, start, end, not quiet_graphics)


def edit(
    source: str,
    output: str | None = None,
    dialogue: str | None = None,
    notes: str | None = None,
    engine: Engine = "whisper",
    visuals: str | None = None,
    restyle: bool = False,
    auto_broll: bool = False,
    share_alike: bool = False,
    archive: list[str] | None = None,
    plan_only: bool = False,
    aspect: Aspect = "both",
    size: Size = 1080,
    start: float = 0,
    end: float | None = None,
    quiet_graphics: bool = False,
) -> dict:
    """Plan and render a recording. Web research is off unless auto_broll is true. Use plan_only to review before encoding."""
    if archive and not auto_broll:
        raise ValueError("Use --auto-broll with --archive.")
    if share_alike and not (auto_broll or visuals):
        raise ValueError("Use --share-alike with automatic research or a visual library.")
    result = _create(
        source, output, dialogue, notes, engine, visuals, restyle, auto_broll, share_alike, archive
    )
    if not plan_only:
        result.update(render(result["project"], aspect, size, start, end, quiet_graphics))
    return result
