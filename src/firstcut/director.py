import json
import os
import re
import subprocess as sp
import tempfile
from pathlib import Path
from statistics import median

import numpy as np

from .analysis import faces, groups
from .models import whisper
from .speech import HZ, levels, mono, plan_edits, profile

TEMPLATES = {"camera", "push", "headline", "split", "board", "compare", "chapter", "takeaway"}
ROLES = [
    (
        "takeaway",
        r"\b(?:takeaway|bottom line|remember this|in summary|the lesson is|the point is|what matters is)\b",
    ),
    (
        "chapter",
        r"^(?:now |so |the )*(?:(?:step|rule|law|lesson|chapter|principle|part|number) (?:number )?(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)|(?:first|second|third|fourth|fifth) (?:step|rule|law|lesson|principle|thing))\b",
    ),
    (
        "comparison",
        r"\b(?:versus|vs|rather than|instead of|compared (?:to|with)|on the other hand|whereas|either .+ or |difference between .+ and )\b",
    ),
    ("example", r"\b(?:for example|for instance|imagine|suppose|let.s say|picture this)\b"),
    (
        "process",
        r"\b(?:leads? to|results? in|turns? into|followed by|next step|first .+ then|starts? with|works like this)\b",
    ),
    (
        "evidence",
        r"\b(?:research|study|data|percent|evidence|according to|million|billion|statistics)\b|\d+%|\$\d+|\b(?:19|20)\d\d\b",
    ),
    (
        "turn",
        r"^(?:but|however|yet|what if|so what|here(?:.s| is) (?:the|why)|the problem|the truth|why |how )|\?$",
    ),
    (
        "explanation",
        r"\b(?:because|means|the reason|there are|consists of|contains|is made of|you need|you can|in other words|that.s why|is when|is how)\b",
    ),
    ("story", r"\b(?:i was|i went|i.ve|i remember|my first|years ago|i had|i learned|i started)\b"),
]
GENERIC = {
    "thing",
    "things",
    "fact",
    "way",
    "time",
    "something",
    "anything",
    "people",
    "someone",
    "example",
    "lot",
    "bit",
    "point",
    "day",
    "year",
    "years",
    "today",
    "idea",
    "sort",
    "kind",
    "one",
    "part",
    "reason",
    "problem",
    "stuff",
    "number",
    "step",
    "rule",
    "law",
    "lesson",
    "chapter",
    "principle",
}


def transcribe(source, camera, work, engine):
    if engine == "whisper":
        from faster_whisper import WhisperModel

        model = WhisperModel(
            str(whisper()), device="cpu", compute_type="int8", cpu_threads=2, local_files_only=True
        )

        def recognize(files):
            for file in files:
                segments, _ = model.transcribe(
                    camera if file == source else mono(file),
                    language="en",
                    word_timestamps=True,
                    condition_on_previous_text=False,
                    vad_filter=True,
                )
                yield [
                    [w.start, w.end, w.word.strip()]
                    for segment in segments
                    for w in segment.words
                    if w.word.strip() and w.end > w.start
                ]
    elif engine == "vox":
        recognize = vox_recognizer(source, work)
    else:
        raise ValueError("Choose whisper or vox for transcription.")
    words = next(recognize([source]))
    if not words:
        raise ValueError("No speech detected. Check the first audio track.")
    return words, recognize


def vox_recognizer(source, work):
    route = json.loads(
        sp.check_output(["vox", "-l", "en", "-m", "ultra", "--offline", "--dry-run", "--json", source])
    )

    def recognize(files):
        sp.run(
            [
                "parakeet-mlx",
                "--model",
                route["model"]["path"],
                "--output-format",
                "json",
                "--output-dir",
                work,
                *files,
            ],
            check=True,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
            stdout=sp.DEVNULL,
        )
        for file in files:
            yield timed_words(work / (file.stem + ".json"))

    return recognize


def timed_words(path):
    result = json.loads(path.read_text())
    words = []
    for sentence in result["sentences"]:
        boundary = True
        for token in sentence["tokens"]:
            text = token["text"]
            if not text.strip():
                boundary = True
                continue
            if boundary or text[0].isspace():
                words.append([round(token["start"], 3), 0, ""])
            words[-1][1] = round(token["end"], 3)
            words[-1][2] += text.strip()
            boundary = False
    return words


def recover_gaps(words, samples, work, recognize):
    # Short, locally levelled windows give quiet questions a second pass
    # without changing the full-recording model's timestamps elsewhere.
    from scipy.io import wavfile

    gaps = []
    floor, voice = np.percentile(levels(samples, 320), [10, 85])
    for index in range(len(words) + 1):
        start = words[index - 1][1] if index else 0
        stop = words[index][0] if index < len(words) else len(samples) / HZ
        if stop - start < 1.6:
            continue
        gap = samples[round(start * HZ) : round(stop * HZ)]
        if np.percentile(levels(gap, 320), 95) < max(floor + 4, voice - 34):
            continue
        offset = max(0, start - 1.6)
        clip = samples[round(offset * HZ) : round((stop + 1.6) * HZ)]
        file = work / f"retry-{index}.wav"
        scale = min(80, 0.85 / max(1e-6, float(np.percentile(abs(gap), 99.95))))
        wavfile.write(file, HZ, (np.clip(clip * scale, -1, 1) * 32767).astype("<i2"))
        gaps.append((index, start, stop, offset, file))
    if not gaps:
        return []
    report = []
    retries = recognize([g[-1] for g in reversed(gaps)])
    for (index, start, stop, offset, _), retry in zip(reversed(gaps), retries, strict=True):
        extra = [
            [max(start, round(a + offset, 3)), min(stop, round(b + offset, 3)), t]
            for a, b, t in retry
            if start + 0.08 < (a + b) / 2 + offset < stop - 0.08 and b > a
        ]
        if len({t.lower() for _, _, t in extra}) >= 3:
            words[index:index] = extra
        else:
            extra = []
        report.append({"start": start, "stop": stop, "recovered": " ".join(w[2] for w in extra)})
    return report[::-1]


def inspect(source, words, work):
    sp.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "2",
            "-i",
            source,
            "-an",
            "-vf",
            "fps=2,scale=384:-2",
            "-filter_threads",
            "1",
            work / "face%08d.jpg",
        ],
        check=True,
    )
    return {**faces(work), "groups": list(groups(words))}


def sentences(words):
    start = 0
    for i, (at, end, text) in enumerate(words):
        elapsed = end - words[start][0]
        if (
            i + 1 == len(words)
            or words[i + 1][0] - end > 0.8
            or (elapsed >= 1.65 and re.search(r'[.!?][”"]?$', text))
            or (elapsed >= 6 and text.endswith((",", ";", ":")))
            or elapsed >= 12
        ):
            yield start, i + 1
            start = i + 1


def role_for(text):
    return next((role for role, pattern in ROLES if re.search(pattern, text, re.IGNORECASE)), "claim")


def topics(words, groups):
    phrases = {}
    for indices in groups:
        label = " ".join(words[i][2] for i in indices).strip(' .,:;?!“”"')
        if len(label) > 1 and any(c.isalpha() for c in label) and label.lower() not in GENERIC:
            phrases[indices[0]] = label[0].upper() + label[1:]
    return phrases


def relation(text, role, labels, words):
    # Pick the nouns on either side of the link, not the first two nouns in the sentence.
    if role == "comparison":
        pattern = r"\b(?:versus|vs|rather than|instead of|compared (?:to|with)|whereas)\b"
        if re.search(r"\bdifference between\b", text, re.IGNORECASE):
            pattern = r"\band\b"
        elif re.search(r"\beither\b", text, re.IGNORECASE):
            pattern = r"\bor\b"
    else:
        pattern = r"\b(?:leads? to|results? in|turns? into|followed by)\b"
    link = re.search(pattern, text, re.IGNORECASE)
    if not link:
        return []

    # A verb between the link and a noun changes the comparison:
    # “two weeks instead of switching hotels” doesn't compare weeks to hotels.
    def noun(phrase):
        return re.sub(r"^(?:a|an|the) ", "", phrase.strip(' .,:;?!“”"').casefold())

    before = noun(text[: link.start()])
    after = noun(text[link.end() :])
    pivot = words[len(text[: link.start()].split())][0]
    left = [
        (t, label) for label, t in labels.items() if t < pivot and (" " + before).endswith(" " + noun(label))
    ]
    right = [
        (t, label) for label, t in labels.items() if t > pivot and (after + " ").startswith(noun(label) + " ")
    ]
    if not left or not right:
        return []
    return [left[-1], right[0]]


def direct(words, groups, hook=""):
    phrases = topics(words, groups)
    shots = []
    chapter = 0
    for lo, hi in sentences(words):
        at, end = words[lo][0], words[hi - 1][1]
        text = " ".join(w[2] for w in words[lo:hi])
        role = role_for(text)
        shot = {"at": at if lo else 0, "role": role, "template": "camera", "speech": text}
        if not lo:
            shot["role"] = "hook"
            title = hook or (text if text.endswith("?") and len(text) <= 56 else "")
            if title:
                shot.update(template="headline", title=title)
        elif role == "chapter":
            chapter += 1
            title = re.sub(ROLES[1][1], "", text, flags=re.IGNORECASE).strip(" ,:;.-")
            title = re.sub(r"^is (?:to )?", "", title, flags=re.IGNORECASE)
            if title and len(title) <= 65 and end - at >= 1.5:
                shot.update(template="chapter", number=chapter, title=title[0].upper() + title[1:])
        elif role in ("turn", "takeaway") or text.endswith("?"):
            shot["template"] = "push"
        elif role in ("comparison", "process"):
            labels = {}
            for i in range(lo, hi):
                if i in phrases:
                    labels.setdefault(phrases[i], words[i][0])
            items = relation(text, role, labels, words[lo:hi])
            if items and items[-1][0] <= end - 0.85 and items[0][0] <= end - 2:
                pivot = next(i for i in range(lo, hi) if words[i][0] == items[0][0])
                if pivot > lo:
                    shots.append({**shot, "speech": " ".join(w[2] for w in words[lo:pivot])})
                shot.update(
                    at=items[0][0],
                    template="compare" if role == "comparison" else "board",
                    items=items,
                    speech=" ".join(w[2] for w in words[pivot:hi]),
                )
        elif role == "evidence":
            for when, _, token in words[lo:hi]:
                if match := re.fullmatch(r"((?:19|20)\d\d)[.,;:]?", token):
                    shot.update(year=match[1], year_at=when)
                    break
        if shot["template"] in ("headline", "chapter") and end - at > 3.5:
            pivot = next((i for i in range(lo + 1, hi) if words[i][0] >= at + 2.6), None)
            if pivot:
                shot["speech"] = " ".join(w[2] for w in words[lo:pivot])
                shots.append(shot)
                shot = {
                    "at": words[pivot][0],
                    "role": role,
                    "template": "camera",
                    "speech": " ".join(w[2] for w in words[pivot:hi]),
                }
        shots.append(shot)
    return shots


def picture_plan(source, kept, work, hook):
    if not kept:
        raise ValueError("No speech remains in the edit.")
    analysis = inspect(source, kept, work)
    track = analysis["track"]
    # Ignore isolated bystanders and small head movements. Never pan the wide frame.
    focus = analysis["focus"]
    points = []
    for i, (at, x) in enumerate(track):
        nearby = [v for t, v in track[max(0, i - 1) : i + 2] if abs(t - at) < 0.8]
        center = median(nearby)
        if abs(center - x) > 0.12:
            continue
        if points and abs(center - points[-1][1]) < 0.014:
            center = points[-1][1]
        points.append([at, round(center, 4)])
    return {
        "focus": round(focus, 4),
        "portrait_track": points,
        "keep_together": [kept[i][0] for group in analysis["groups"] for i in group[1:]],
        "subjects": [[kept[group[0]][0], len(group)] for group in analysis["groups"]],
        "shots": direct(kept, analysis["groups"], hook),
    }


def plan(source, folder, dialogue=None, hook="", notes=None, engine="whisper"):
    source = source.resolve(strict=True)
    info = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:format_tags=comment:stream=codec_type,duration",
                "-of",
                "json",
                source,
            ]
        )
    )
    if not {"video", "audio"} <= {s["codec_type"] for s in info["streams"]}:
        raise ValueError("Choose a video with a speech track.")
    duration = float(info["format"]["duration"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "edit.json"
    if path.exists() or (folder / "words.json").exists():
        raise ValueError(f"An edit already exists in {folder}. Render it or choose another output folder.")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        camera = mono(source)
        words, recognize = transcribe(source, camera, work, engine)
        # Some WebM headers include a phantom second after both streams end.
        video = next(s for s in info["streams"] if s["codec_type"] == "video")
        if "duration" not in video:
            duration = min(duration, len(camera) / 16000)
        samples = mono(dialogue) if dialogue else camera
        if len(samples) / HZ + 1 / 30 < duration:
            raise ValueError("The dialogue track ends early. Supply the full, uncut recording.")
        recovery = recover_gaps(words, samples[: round(duration * HZ)], work, recognize)
        review = json.loads(notes.read_text()) if notes else {}
        if notes and (not isinstance(review, dict) or review.get("source") != source.name):
            raise ValueError("The review does not match this source recording.")
        last = 0
        for start, stop, text in review.get("corrections", []):
            if not last <= start < stop <= duration or not text.strip():
                raise ValueError("Use ordered, non-overlapping caption corrections in source seconds.")
            last = stop
            first = next((i for i, w in enumerate(words) if sum(w[:2]) / 2 >= start), len(words))
            end = next((i for i in range(first, len(words)) if sum(words[i][:2]) / 2 >= stop), len(words))
            tokens = text.split()
            edges = np.linspace(start, stop, len(tokens) + 1).round(3).tolist()
            words[first:end] = [[edges[i], edges[i + 1], t] for i, t in enumerate(tokens)]
        kept, cuts, decisions = plan_edits(words, samples, duration, review.get("cuts", []))
        decisions["engine"] = engine
        decisions["source"] = profile(camera, 16000)
        decisions["gap_retries"] = recovery
        decisions["editor"] = review
        picture = picture_plan(source, kept, work, hook)
    (folder / "transcript.txt").write_text(" ".join(w[2] for w in kept) + "\n", encoding="utf-8")
    transcript = source.with_suffix(".txt")
    if not transcript.exists():
        with transcript.open("x", encoding="utf-8") as f:
            f.write(" ".join(w[2] for w in words) + "\n")
    edit = {
        "source": os.path.relpath(source, folder.resolve()),
        "duration": duration,
        **picture,
        "cuts": cuts,
        "graphic_sounds": False,
    }
    if dialogue:
        edit["dialogue"] = os.path.relpath(dialogue.resolve(strict=True), folder.resolve())
    tags = {k.lower(): v for k, v in info["format"].get("tags", {}).items()}
    catalog = source.parent / "sources.json"
    entry = json.loads(catalog.read_text()).get(source.name) if catalog.is_file() else None
    if entry:
        edit["credit"] = (
            f"{entry['title']} by {entry['author']}. {entry['source']} | "
            f"Re-edited, reframed and captioned. {entry['license']} {entry['license_url']}"
        )
    elif credit := tags.get("comment"):
        edit["credit"] = credit + " Re-edited, reframed and illustrated."
    (folder / "words.json").write_text(json.dumps(words, ensure_ascii=False, indent=1))
    (folder / "review.json").write_text(json.dumps(decisions, ensure_ascii=False, indent=1))
    path.write_text(json.dumps(edit, ensure_ascii=False, indent=2) + "\n")
    return path
