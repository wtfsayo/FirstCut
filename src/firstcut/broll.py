"""Place reviewed cutaways first, then research the remaining dialogue."""

import hashlib
import json
import re
import shutil
import subprocess as sp
import tempfile
from bisect import bisect_left
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .analysis import faces
from .clipmatch import Matcher
from .models import english_nouns
from .publishers import DISCLAIMER, event_films, legislation, museum_images
from .research import AGENT, Research, contains, license_link, terms
from .visuals import locate, normalize

REJECT = re.compile(
    r"\b(?:logo|flag|symbol|map|banner|flyer|poster|screenshot|diagram|icon|drawing|painting|portrait|posing|"
    r"interview|keynote|speech|webinar|tutorial|presentation|recording|concert|performance|music|song|singing|"
    r"dance|opera|orchestra|trailer|advertisement|barnstar|lunch|nsfw|nude|naked|sexual|explicit|porn)(?![a-z])",
    re.IGNORECASE,
)
DETAILS = {
    "library": "shelves",
    "airport": "terminal",
    "factory": "production",
    "hospital": "building",
    "market": "stalls",
    "school": "classroom",
    "farm": "field",
    "restaurant": "kitchen",
    "museum": "gallery",
    "football field": "stadium",
    "swimming pool": "swimming",
    "tambourine": "instrument",
    "bongos": "drums",
    "congas": "drums",
    "hammond b3": "organ",
    "ice box": "antique",
    "edit-a-thon": "wiki",
    "shot put": "athletics",
    "volleyball": "volleyball",
    "basketball": "basketball",
    "bowling alley": "bowling",
    "saxophone": "saxophone",
    "drum kit": "drum",
    "jazz band": "jazz",
    "coffee shop": "coffee",
    "ice cream truck": "ice",
    "construction site": "construction",
    "stock exchange": "exchange",
    "train station": "station",
    "wind turbine": "turbine",
    "solar panel": "solar",
    "data center": "server",
    "warehouse": "warehouse",
}
SPORTS = {
    "pool": "swimming",
    "swimming": "swimming",
    "track": "track and field",
    "mile": "runners on a track",
    "volleyball": "volleyball",
    "basketball": "basketball",
    "shot put": "shot put",
    "shooting skills": "target shooting with a rifle or pistol",
    "cycling": "cycling",
    "archery": "archery",
    "medals": "medals",
    "crowd": "crowd cheering",
    "athletes": "athletes competing",
    "teamwork": "sports team",
    "camaraderie": "teammates supporting each other",
}
CITY = {"skyline", "cityscape", "downtown", "skyscrapers", "aerial"}
CAMPUS = {"campus", "building", "quadrangle", "courtyard", "entrance"}
EVENT = {"editathon", "workshop", "wikimedia", "wikipedia", "conference", "participants", "editors"}


def subject_kind(raw, before):
    if any(len(word) < 2 or re.search(r"(?:[a-z]-){2}", word, re.IGNORECASE) for word in raw):
        return None
    if len(raw) < 2 or not all(w[0].isupper() or w in {"of", "and", "the"} for w in raw):
        return None
    if raw[0] in {"University", "College"} or raw[-1] in {"University", "College", "Academy"}:
        return "campus"
    if "and" in raw and before in {"with", "at", "founded", "started", "joined"}:
        return "event"
    if raw[-1] == "City" or before in {"in", "from", "near", "around"}:
        return "city"
    if all(w[0].isupper() for w in raw) and before not in {"is", "im", "name"}:
        return "named"
    return None


def relevant(query, kind, title, description):
    words = terms(title).split()
    subject = terms(query).split()
    if not any(words[i : i + len(subject)] == subject for i in range(len(words))):
        return False
    context = set(words + terms(description).split())
    if kind == "city":
        # A location suffix can name the state rather than the city on screen.
        if context & {"procession", "saint", "parade", "festival"}:
            return False
        name = " ".join(subject)
        title_text = " ".join(words)
        return any(
            f"{name} {view}" in title_text
            or f"{name} city {view}" in title_text
            or f"{view} {name}" in title_text
            or f"{view} of {name}" in title_text
            for view in CITY
        )
    if kind == "campus":
        return bool(set(words) & CAMPUS)
    if kind == "event":
        return bool(context & EVENT or "edit a thon" in terms(title))
    if kind == "illustration":
        return (
            len(words) <= 12
            and not context & {"model", "toy", "replica", "sculpture", "artwork"}
            and not set(words) & {"parts", "shadow", "miniature", "diorama"}
        )
    detail = DETAILS[query]
    if query == "ice box":
        return bool(set(words) & {detail, "vintage", "wooden", "historic"}) and not context & {
            "plastic",
            "electric",
            "freezer",
            "bottle",
        }
    if query in {"volleyball", "basketball"}:
        if context & {"beach", "sand", "construction", "maintenance", "empty"}:
            return False
        return bool(context & {"match", "players", "athletes", "tournament", "competition", "gameplay"})
    return detail in context or (detail == "wiki" and bool(context & EVENT))


def clear(start, stop, blocked):
    return all(stop <= a or b <= start for a, b in blocked)


def protected_windows(edit, original, timed, length, fps, manual):

    def frame(at):
        index = bisect_left(original, at)
        return timed[index][0] if index < len(timed) else length

    protected = [(0, 4 * fps), (length - 2 * fps, length)] + [(r["start"], r["stop"]) for r in manual]
    shots = edit["shots"]
    for j, shot in enumerate(shots):
        if shot["template"] != "camera" or shot["role"] in ("turn", "takeaway", "hook"):
            protected.append((frame(shot["at"]), frame(shots[j + 1]["at"]) if j + 1 < len(shots) else length))
        if "year_at" in shot:
            at = frame(shot["year_at"])
            protected.append((at, at + round(2.4 * fps)))
    return protected


def concrete_noun(lexicon, phrase):
    if not phrase.islower() or len(phrase) < 4 or len(phrase.split()) > 3:
        return None
    senses = lexicon.synsets(phrase.replace(" ", "_"), pos="n")
    if senses and senses[0].lexname() in {
        "noun.animal",
        "noun.artifact",
        "noun.food",
        "noun.plant",
        "noun.object",
    }:
        return senses[0].lemmas()[0].name().replace("_", " ").lower()
    return None


def subjects(edit, original, timed, tokens, fps, protected, event, documents, lexicon):
    options = []
    spans = set()
    for at, count in edit["subjects"]:
        i = bisect_left(original, at)
        if i + count <= len(timed) and original[i] == at:
            spans.add((i, count))
    for i, token in enumerate(tokens):
        if (
            i + 2 < len(tokens)
            and tokens[i + 1] == "and"
            and timed[i][2][:1].isupper()
            and timed[i + 2][2][:1].isupper()
        ):
            spans.add((i, 3))
        if token in {"university", "college"} and tokens[i + 1 : i + 2] == ["of"]:
            end = i + 2
            while end < min(len(tokens), i + 6) and timed[end][2][:1].isupper():
                end += 1
                if timed[end - 1][2].endswith((".", "!", "?", ",", ";")):
                    break
            if end > i + 2:
                spans.add((i, end - i))
        if (event and token in SPORTS) or token in documents:
            spans.add((i, 1))
        if i + 1 < len(tokens):
            pair = token + " " + tokens[i + 1]
            if pair in documents or pair in DETAILS or (event and pair in SPORTS):
                spans.add((i, 2))
    for i, count in sorted(spans):
        raw = [t[2].strip('.,:;!?“”"') for t in timed[i : i + count]]
        phrase = " ".join(raw)
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9 -]{2,54}", phrase) or not all(tokens[i : i + count]):
            continue
        query = phrase.lower()
        if query.endswith("ies") and query[:-3] + "y" in DETAILS:
            query = query[:-3] + "y"
        elif query.endswith("s") and query[:-1] in DETAILS:
            query = query[:-1]
        kind = "object" if query in DETAILS else subject_kind(raw, tokens[i - 1] if i else "")
        if query in {"school", "hospital", "university", "museum"}:
            if i and tokens[i - 1] in {"the", "this", "that", "our", "my", "his", "her", "their"}:
                continue
            if any(t[2][:1].isupper() for t in timed[i + count : i + count + 10] if t[2] not in {"I", "I'm"}):
                continue
        if kind == "object" and any(re.fullmatch(r"(?:18|19)\d{2}", t) for t in tokens[i : i + count + 12]):
            continue
        if kind == "named" and tokens[max(0, i - 2) : i] == ["out", "of"]:
            kind = "city"
        if event and query in SPORTS:
            # Event coverage is not proof of a particular result or opponent.
            if set(tokens[max(0, i - 9) : i + 1]) & {
                "lost",
                "lose",
                "beat",
                "defeated",
                "against",
                "versus",
                "vs",
            }:
                continue
            kind = "sport"
        elif query in documents:
            kind = "document"
        elif not kind and (noun := concrete_noun(lexicon, phrase)):
            kind = "illustration"
            query = noun
        elif not kind and count >= 2 and phrase.islower() and len(phrase) <= 30:
            kind = "topic"
        if not kind or (kind == "named" and len(phrase) > 30):
            continue
        anchor = timed[i][0]
        last = timed[i + count - 1][1]
        duration = max((4 if kind == "document" else 3) * fps, last - anchor + fps)
        left = max((b for _, b in protected if b <= anchor), default=0)
        right = min((a for a, _ in protected if a >= last), default=timed[-1][1])
        start = max(left, min(anchor - round(0.65 * fps), right - duration))
        stop = start + duration
        if duration > 5 * fps or not start <= anchor < last <= stop or not clear(start, stop, protected):
            continue
        score = 2 * count + {
            "document": 14,
            "sport": 10,
            "event": 8,
            "object": 6,
            "campus": 4,
            "topic": -8,
        }.get(kind, 0)
        options.append((score, i, count, query, kind, phrase, start, stop))
    options.sort(key=lambda opt: (-opt[0], opt[1]))
    for _, i, count, query, kind, phrase, start, stop in options:
        occurrence = sum(tokens[j : j + count] == tokens[i : i + count] for j in range(i + 1))
        yield (
            query,
            kind,
            start,
            stop,
            {
                "phrase": phrase,
                "occurrence": occurrence,
                "lead": (timed[i][0] - start) / fps,
                "tail": (stop - timed[i + count - 1][1]) / fps,
            },
        )


def check_picture(frame, path):
    h, w = frame.shape[:2]
    scale = 384 / max(h, w)
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if gray.std() < 12:
        raise ValueError("blank picture")
    if not cv2.imwrite(str(path), small):
        raise ValueError("cannot save preview")
    return cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA)


def download(asset, folder, seconds, matcher, prompt):
    video = bool(asset["duration"])
    key = asset.get("sha1") or hashlib.sha256(asset["url"].encode()).hexdigest()
    target = folder / (key + (".mp4" if video else ".jpg"))
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        source = Path(tmp) / "original"
        sp.run(
            [
                "aria2c",
                "--no-conf",
                "-c",
                "--quiet=true",
                "--max-tries=1",
                "--timeout=12",
                "--connect-timeout=8",
                "--user-agent=" + AGENT,
                *(["--checksum=sha-1=" + asset["sha1"]] if "sha1" in asset else []),
                "-d",
                tmp,
                "-o",
                source.name,
                asset["url"],
            ],
            check=True,
            timeout=75 if video else 40,
        )
        if video:
            if "bytes" in asset and source.stat().st_size != asset["bytes"]:
                raise ValueError("Incomplete publisher download")
            probe = cv2.VideoCapture(str(source))
            try:
                rate = probe.get(cv2.CAP_PROP_FPS)
                w, h = (
                    int(probe.get(prop)) for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)
                )
                if not rate or min(w, h) < 540 or max(w, h) < 960 or w * h > 40000000:
                    raise ValueError("Unsuitable video dimensions")
                asset.update(width=w, height=h, duration=probe.get(cv2.CAP_PROP_FRAME_COUNT) / rate)
            finally:
                probe.release()
            if asset["duration"] < seconds + 0.25:
                raise ValueError("clip too short")
            offset = matcher.excerpt(source, asset["duration"], seconds, prompt)
            out = Path(tmp) / "cut.mp4"
            sp.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-xerror",
                    "-threads",
                    "2",
                    "-ss",
                    str(offset),
                    "-i",
                    source,
                    "-t",
                    str(seconds + 0.25),
                    "-map",
                    "0:v:0",
                    "-an",
                    "-vf",
                    "fps=30,scale='min(iw,1920)':'min(ih,1920)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "17",
                    "-pix_fmt",
                    "yuv420p",
                    out,
                ],
                check=True,
                timeout=35,
            )
            clip = cv2.VideoCapture(str(out))
            try:
                if clip.get(cv2.CAP_PROP_FRAME_COUNT) < round(seconds * 30):
                    raise ValueError("clip too short")
                previous = None
                motion = 0
                for t in (0.15, 0.4, 0.65, 0.9):
                    clip.set(cv2.CAP_PROP_POS_MSEC, seconds * t * 1000)
                    ok, frame = clip.read()
                    if not ok:
                        raise ValueError("unreadable clip")
                    sample = check_picture(frame, Path(tmp) / f"face-{t}.jpg")
                    if previous is not None:
                        motion = max(motion, cv2.absdiff(previous, sample).mean())
                    previous = sample
                if motion < 1:
                    raise ValueError("static clip")
            finally:
                clip.release()
            asset["offset"] = offset
        else:
            out = Path(tmp) / "photo.jpg"
            with Image.open(source, formats=["JPEG"]) as im:
                if im.width * im.height > 40000000 or min(im.size) < 540 or max(im.size) < 960:
                    raise ValueError("unsuitable image dimensions")
                im.draft("RGB", (1920, 1080))
                photo = ImageOps.exif_transpose(im).convert("RGB")
                photo.thumbnail((2560, 2560))
                check_picture(np.asarray(photo)[:, :, ::-1], Path(tmp) / "face.jpg")
                photo.save(out, quality=95)
        # A close-up over another person's dialogue can misidentify the speaker.
        if "article" not in asset and faces(Path(tmp))["maxFaceHeight"] > 0.24:
            raise ValueError("prominent face")
        out.replace(target)
    return str(target.relative_to(folder.parent))


def archive_index(folder, archive, share_alike, tokens):
    media, documents = [], {}
    dialogue = " ".join(tokens)
    for entry in archive:
        asset = entry["asset"]
        if not all(asset.get(k) for k in ("title", "author", "source", "license", "license_url")):
            raise ValueError(f"Incomplete archive credit: {entry['file']}")
        name, url = asset["license"], asset["license_url"]
        if not (
            license_link(name.removesuffix(" 1.0"), url, share_alike)
            or (name == "Public domain" and url == "https://creativecommons.org/publicdomain/mark/1.0/")
            or (
                name == "US public domain"
                and url == "https://www.dvidshub.net/about/copyright"
                and asset["source"].startswith("https://www.dvidshub.net/video/")
            )
            or (name.startswith("Official legislative text,") and url.startswith("https://"))
        ):
            continue
        clip = {k: entry[k] for k in ("file", "vertical", "focus", "label") if k in entry}
        clip["asset"] = {**asset, "provider": "Reviewed archive"}
        if re.search(r"\bSection \d+", asset["title"]):
            if not contains(dialogue, asset["title"].split(",")[0]):
                continue
            # Threshold the coloured highlights so OCR retains the section headings.
            with Image.open(folder / clip["file"]) as page:
                ink = page.convert("L").point(lambda value: 255 if value > 165 else 0)
                ok, png = cv2.imencode(".png", np.asarray(ink))
                if not ok:
                    raise ValueError(f"Cannot prepare document: {clip['file']}")
            text = sp.check_output(
                ["tesseract", "stdin", "stdout", "--psm", "6"], input=png.tobytes(), timeout=15
            ).decode()
            for line in text.splitlines():
                words = terms(line).split()
                for i, word in enumerate(words):
                    if len(word) >= 5 and word not in {
                        "section",
                        "subject",
                        "information",
                        "personal",
                        "person",
                        "other",
                        "party",
                        "which",
                        "there",
                        "including",
                        "their",
                        "under",
                        "where",
                        "terms",
                        "above",
                        "responsible",
                        "about",
                        "shall",
                    }:
                        documents.setdefault(word, []).append((clip, line.strip()))
                        if i and len(words[i - 1]) >= 5:
                            documents.setdefault(words[i - 1] + " " + word, []).append((clip, line.strip()))
            continue
        media.append(clip)
    return media, documents


def framed_still(folder, item):
    path = folder / item["file"]
    with Image.open(path) as photo:
        for key, size in (("file", (1600, 900)), ("vertical", (900, 1600))):
            background = ImageOps.fit(photo, (size[0] // 10, size[1] // 10)).filter(
                ImageFilter.GaussianBlur(7)
            )
            frame = Image.blend(Image.new("RGB", size), background.resize(size), 0.38)
            image = ImageOps.contain(photo, size, Image.Resampling.LANCZOS)
            frame.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
            target = (
                path.with_stem(path.stem + "-v") if key == "vertical" else path.with_stem(path.stem + "-wide")
            )
            frame.save(target, quality=94)
            item[key] = str(target.relative_to(folder))
    path.unlink()


def _motion_focus(path, seconds):
    """Move the portrait crop only when sustained action is clearly off-center."""
    video = cv2.VideoCapture(str(path))
    try:
        w = round(90 * video.get(cv2.CAP_PROP_FRAME_WIDTH) / video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        crop = round(90 * 9 / 16)
        if w <= crop:
            return 0.5
        previous = None
        activity = []
        rate = video.get(cv2.CAP_PROP_FPS)
        index = -1
        for t in np.linspace(0.05, 0.95, 9):
            target = int(t * seconds * rate)
            while index < target:
                if not video.grab():
                    raise ValueError(f"Short cutaway: {path}")
                index += 1
            ok, frame = video.retrieve()
            if not ok:
                raise ValueError(f"Cannot sample portrait framing for {path}")
            small = cv2.resize(frame, (w, 90), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if previous is not None:
                columns = np.count_nonzero(cv2.absdiff(gray, previous) > 20, axis=0)
                total = np.cumsum(np.r_[0, columns])
                activity.append(total[crop:] - total[:-crop])
            previous = gray
        motion = np.median(activity, axis=0)
        best = int(motion.argmax())
        if motion[best] < max(0.15 * crop * 90, 2 * motion[(w - crop) // 2]):
            return 0.5
        return (best + crop / 2) / w
    finally:
        video.release()


def event_reels(assets, query):
    cues = {
        "mile": ("1500", "1500m", "race", "track and field selects"),
        "track": ("track and field selects", "track and field prime cuts", "1500"),
        "teamwork": ("volleyball", "basketball"),
        "camaraderie": ("basketball", "volleyball"),
        "athletes": ("shotput", "shot put", "basketball", "volleyball"),
        "crowd": ("cheering", "crowd"),
        "shooting skills": ("pistol shooting", "shooting pistols"),
        "shot put": ("shot put", "shotput"),
    }.get(query, (SPORTS[query],))
    matches = []
    for film in assets:
        title = film["title"]
        if query == "crowd":
            title += " " + film["description"]
        for priority, cue in enumerate(cues):
            if contains(title, cue):
                matches.append((priority, film))
                break
    matches.sort(key=lambda pair: (pair[0], pair[1]["bytes"]))
    return [film.copy() for _, film in matches[:2]]


def shortlist(assets, query, kind, event):
    choices = []
    for asset in assets:
        if asset["provider"] == "DVIDS":
            if kind == "sport" and contains(asset["title"], event) and not REJECT.search(asset["title"]):
                choices.append(asset)
            continue
        w, h = asset["width"], asset["height"]
        if (
            not w
            or not h
            or min(w, h) < 540
            or max(w, h) < 960
            or max(w / h, h / w) > 2.15
            or w * h > 40000000
        ):
            continue
        title = asset["title"].replace("_", " ")
        description = asset["description"]
        if "article" in asset:
            if asset["duration"] or REJECT.search(re.sub("portrait", "", title, flags=re.IGNORECASE)):
                continue
        elif REJECT.search(title) or (asset["duration"] and REJECT.search(description)):
            continue
        elif kind == "sport":
            # Event boilerplate often lists every sport, not the one pictured.
            lead = re.split(r"(?:(?<=\d)|(?<=[a-z]{3}))\.\s+|DVIDS Tags:", description, maxsplit=1)[0]
            text = title + " " + lead
            if not contains(text, event) or (asset["year"] and not event.startswith(asset["year"])):
                continue
            cues = {
                "mile": ("sprint", "sprints", "running", "runners"),
                "track": ("sprint", "running", "track and field"),
                "teamwork": ("team", "teammates"),
                "camaraderie": ("teammates", "gather", "celebrate"),
                "shooting skills": ("shooting", "pistol", "rifle"),
                "shot put": ("shot put", "shotput"),
            }.get(query, (SPORTS[query].split()[0],))
            if not any(contains(lead or title, cue) for cue in cues):
                continue
            if re.search(
                r"\b(?:practice|practices|preparing|training camp|opening ceremony|will compete|awards|earned)\b",
                text,
                re.IGNORECASE,
            ):
                continue
        elif asset["provider"] == "Smithsonian Open Access":
            if kind != "object":
                continue
        elif not relevant(query, kind, title, description):
            continue
        choices.append(asset)

    def priority(asset):
        if asset["duration"]:
            return (0, 0)
        # A short title led by the subject is less likely to describe a detail or a background object.
        if kind == "illustration":
            title = terms(asset["title"])
            return (1, not title.startswith(terms(query) + " "), len(title.split()))
        return (1, abs(asset["width"] / asset["height"] - 1.35))

    return sorted(choices, key=priority)


def research(
    folder, edit, original, timed, tokens, protected, occupied, seen, share_alike, archive, fps, limit, report
):
    media = folder / "broll"
    media.mkdir(exist_ok=True)
    catalog, documents = archive_index(folder, archive, share_alike, tokens)
    title = edit.get("credit", "").partition(" by ")[0].partition(":")[0]
    event = (
        title
        if re.fullmatch(r"(?:19|20)\d\d [\w -]{2,45}(?:Games|Championships|Olympics|Cup|Marathon)", title)
        else ""
    )
    if limit <= 0:
        return []
    if not shutil.which("aria2c"):
        raise ValueError("Install aria2 to fetch and verify media.")
    law_log = {"errors": []}
    if not documents:
        documents = legislation(media, " ".join(t[2] for t in timed), law_log)
    with english_nouns() as lexicon:
        slots = list(subjects(edit, original, timed, tokens, fps, protected, event, documents, lexicon))
    if law_log["errors"]:
        report.append(
            {"kind": "document", "query": "legislation", "skipped": law_log["errors"][-1], **law_log}
        )
    if not slots:
        return []
    matcher = Matcher()
    web = Research(share_alike)

    def consider(clip, row, choices, seconds):
        asset = clip["asset"]
        evidence = {"title": asset["title"], "source": asset["source"], "provider": asset["provider"]}
        if "offset" in asset:
            evidence["offset"] = asset["offset"]
        row["candidates"].append(evidence)
        duration = asset.get("duration", 0)
        if duration and duration < seconds:
            evidence["rejected"] = "Clip too short"
            return
        frames = matcher.frames(folder / clip["file"], seconds if duration else 0)
        score = float((frames @ matcher.prompt(row["prompt"])).mean())
        evidence["similarity"] = round(score, 4)
        negatives = ["a billboard or advertising sign", "a product logo"]
        if row["query"] == "ice box":
            negatives.append("a modern refrigerator in a kitchen")
        if score < (0.22 if row["kind"] in {"event", "campus", "named"} else 0.24):
            evidence["rejected"] = "Weak visual match"
        elif row["kind"] in {"object", "illustration"} and any(
            float((frames @ matcher.prompt(negative)).mean()) >= score for negative in negatives
        ):
            evidence["rejected"] = "A competing visual description fits better"
        elif any((frames @ previous.T).max() > 0.96 for previous in selected):
            evidence["rejected"] = "Visually repeats a selected shot"
        else:
            choices.append((score, clip, frames))

    names = list(dict.fromkeys(item["phrase"] for _, kind, _, _, item in slots if kind in {"named", "topic"}))
    batch = {"errors": []}
    dialogue = set(tokens)
    leads = web.leads(names, dialogue, batch)
    museum_log = {"errors": []}
    museum = {}
    objects = {
        "bongos": "bongo drum",
        "congas": "conga drum",
        "tambourine": "tambourine",
        "hammond b3": "hammond organ",
    }
    instruments = {objects[q]: kind for q, kind, *_ in slots if kind == "object" and q in objects}
    if instruments:
        museum.update(museum_images(web, instruments, dialogue, museum_log))
    people = list(dict.fromkeys(q for q, kind, *_ in slots if kind == "named" and len(q.split()) == 2))
    for i in range(0, min(len(people), 40), 10):
        museum.update(museum_images(web, dict.fromkeys(people[i : i + 10], "named"), dialogue, museum_log))
    inserts, selected = [], []
    used = {r["asset"]["source"] for r in report if "asset" in r}
    searches = 0
    collection = films = None
    event_log = {"errors": []}

    def providers(query, kind, row):
        nonlocal collection, films, searches
        if kind == "named" or query in objects:
            row.update({key: list(values) for key, values in museum_log.items()})
            yield museum.get(objects.get(query, query), [])
        if kind in {"named", "topic"}:
            for key, values in batch.items():
                row.setdefault(key, []).extend(values)
            if query in leads:
                yield [leads[query]]
            return
        if kind == "document":
            return
        if kind == "event":
            yield from web.event_images(row["phrase"], row)
        if kind == "sport":
            if films is None:
                films = event_films(event, event_log)
            row.update({key: list(values) for key, values in event_log.items()})
            yield event_reels(films, query)
            if collection is None:
                collection = web.collection(event, event_log)
            row["searches"] = event_log.get("searches", []).copy()
            row["errors"].extend(error for error in event_log["errors"] if error not in row["errors"])
            yield collection
        if searches >= 10:
            row["errors"].append("Search budget reached")
            return
        detail = {"city": "skyline", "campus": "campus", "event": "editathon"}.get(
            kind, DETAILS.get(query, "")
        )
        term = f'"{event}" "{query}"' if kind == "sport" else f'"{query}"'
        if detail and detail not in query and kind != "sport":
            term += f' "{detail}"'
        searches += 1
        yield from web.find(term, row)

    for query, kind, start, stop, item in slots:
        if len(inserts) >= limit:
            break
        if query in seen or not clear(start, stop, occupied):
            continue
        if (
            kind == "topic"
            and query not in leads
            and not any(
                contains(clip["asset"]["title"], query) or contains(clip.get("label", ""), query)
                for clip in catalog
            )
        ):
            continue
        seen.add(query)
        seconds = (stop - start) / fps
        row = {
            "query": query,
            "kind": kind,
            "phrase": item["phrase"],
            "start": start / fps,
            "stop": stop / fps,
            "errors": [],
            "candidates": [],
        }
        report.append(row)
        prompt = {
            "sport": SPORTS.get(query),
            "event": f"{query} editing workshop",
            "campus": f"{query} campus",
            "city": f"{query} skyline",
        }.get(kind, "antique wooden ice box" if query == "ice box" else query)
        row["prompt"] = prompt
        choices = []

        if kind == "document":
            row.update({key: list(values) for key, values in law_log.items()})
            hits = documents[query]
            if len({clip["file"] for clip, _ in hits}) == 1 and hits[0][0]["file"] not in used:
                clip, line = hits[0]
                choices.append((1, clip, None))
                row["evidence"] = line
        for clip in catalog:
            asset = clip["asset"]
            if asset["source"] in used:
                continue
            if kind == "sport":
                if not contains(asset["title"], event):
                    continue
                sport = {"mile": "track", "shot put": "shotput", "shooting skills": "shooting"}.get(
                    query, SPORTS[query]
                )
                if query not in {"athletes", "crowd", "teamwork", "camaraderie"} and not contains(
                    asset["title"], sport
                ):
                    continue
            else:
                label = clip.get("label", "")
                if kind == "named":
                    if terms(label.split(",")[0]) != terms(query) and (
                        label or not contains(asset["title"], query)
                    ):
                        continue
                elif kind == "document" or not (contains(label, query) or contains(asset["title"], query)):
                    continue
            consider(clip, row, choices, seconds)
        if not choices:
            tried = set()
            for assets in providers(query, kind, row):
                for asset in shortlist(assets, query, kind, event):
                    if asset["source"] in used or asset["source"] in tried:
                        continue
                    tried.add(asset["source"])
                    try:
                        file = download(asset, media, seconds, matcher, prompt)
                        label = (
                            item["phrase"]
                            if "article" in asset
                            else event
                            if kind == "sport"
                            else "Illustration"
                        )
                        if asset["year"] and asset["year"] not in label:
                            label += " / " + asset["year"]
                        consider({"asset": asset, "file": file, "label": label}, row, choices, seconds)
                    except (OSError, ValueError, sp.SubprocessError, Image.DecompressionBombError) as exc:
                        row["errors"].append(f"{asset['title']}: {exc}")
                    if len(tried) >= 3 or (choices and asset["provider"] == "DVIDS"):
                        break
                if choices or len(tried) >= 3:
                    break
        if not choices:
            row["skipped"] = "No verified match" if not row["errors"] else row["errors"][-1]
            continue
        score, clip, frames = max(choices, key=lambda choice: choice[0])
        asset = clip["asset"]
        item.update({k: v for k, v in clip.items() if k != "asset"})
        if frames is not None:
            selected.append(frames)
            row["similarity"] = round(score, 4)
            if asset["provider"] != "Reviewed archive":
                if asset["duration"]:
                    item["focus"] = _motion_focus(folder / item["file"], seconds)
                else:
                    framed_still(folder, item)
        row.update(file=item["file"], asset=asset)
        inserts.append(item)
        used.add(asset["source"] if kind != "document" else clip["file"])
        occupied.append((start - 2 * fps, stop + 2 * fps))
    return inserts


def source_inserts(folder, edit, visible, length, fps, manual, share_alike, library, online, archive=()):
    original = [word[0] for word, _ in visible]
    timed = [timing for _, timing in visible]
    tokens = [normalize(t[2]) for t in timed]
    protected = protected_windows(edit, original, timed, length, fps, manual)
    inserts, report, occupied = [], [], []
    seen = set()
    for entry in library:
        match = locate(entry, tokens, timed, length, fps)
        if match is None:
            continue
        start, stop = match["start"], match["stop"]
        asset = entry["asset"]
        if not all(asset.get(k) for k in ("title", "author", "source", "license", "license_url")):
            raise ValueError(f"Incomplete archive credit: {entry['file']}")
        query = entry["phrase"].casefold()
        row = {
            "query": query,
            "kind": "library",
            "phrase": entry["phrase"],
            "start": start / fps,
            "stop": stop / fps,
        }
        report.append(row)
        if "BY-SA" in asset["license"] and not share_alike:
            row["skipped"] = "Requires --share-alike"
        elif not clear(start, stop, protected) or not clear(start, stop, occupied):
            row["skipped"] = "Protected or occupied shot"
        elif asset.get("duration") and asset["duration"] * fps < stop - start:
            row["skipped"] = "Clip too short"
        else:
            row.update(file=entry["file"], asset=asset)
            inserts.append({k: v for k, v in entry.items() if k != "asset"})
            occupied.append((start - 2 * fps, stop + 2 * fps))
            seen.add(query)

    if online:
        limit = min(20, max(1, length // (10 * fps))) - len(inserts)
        inserts.extend(
            research(
                folder,
                edit,
                original,
                timed,
                tokens,
                protected,
                occupied,
                seen,
                share_alike,
                archive,
                fps,
                limit,
                report,
            )
        )
    (folder / "broll.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    credits = []
    if inserts:
        credits.append("Cutaways cropped, highlighted, reframed or excerpted without audio.")
        for row in report:
            if "asset" in row:
                a = row["asset"]
                line = f"{a['title']} by {a['author']}. {a['source']} | {a['license']} {a['license_url']}"
                if line not in credits:
                    credits.append(line)
        if any(r.get("asset", {}).get("provider") == "DVIDS" for r in report):
            credits.append(DISCLAIMER)
        if any("BY-SA" in r.get("asset", {}).get("license", "") for r in report):
            credits.append("Adaptation: CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/")
    return inserts, "\n".join(credits)
