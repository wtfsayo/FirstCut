import json
import math
import subprocess as sp
import tempfile
from bisect import bisect_right
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .art import Canvas
from .captions import phrases
from .director import TEMPLATES
from .mix import soundtrack
from .speech import FPS, midpoint, tick
from .visuals import placements


def keep_ranges(cuts, first, last):
    cursor = first
    for start, stop in sorted(cuts):
        if start >= last:
            break
        if start > cursor:
            yield cursor, start
        cursor = max(stop, cursor)
    if cursor < last:
        yield cursor, last


def timeline(edit, start, end):
    duration = edit["duration"]
    end = duration if end is None else end
    if not 0 <= start < end <= duration:
        raise ValueError(f"Choose a source range inside 0–{duration:g} seconds.")
    if not 0 <= edit["focus"] <= 1:
        raise ValueError("Horizontal focus must be between 0 and 1.")
    cuts = []
    for a, b in edit["cuts"]:
        if not 0 <= a < b <= duration:
            raise ValueError(f"Invalid cut: {a}–{b}")
        if tick(a) < tick(b):
            cuts.append((tick(a), tick(b)))
    spans = list(keep_ranges(cuts, tick(start), tick(end)))
    if not spans:
        raise ValueError("The cuts remove the entire selected range.")
    shots = edit["shots"]
    if not shots or shots[0]["at"] != 0:
        raise ValueError("Start the first shot at 0.")
    prev = -1
    for i, shot in enumerate(shots):
        at, mode = shot["at"], shot["template"]
        if mode not in TEMPLATES or not prev < at < duration:
            raise ValueError(f"Invalid template or out-of-order shot at {at}: {mode}")
        prev = at
        if not 0 <= shot.get("focus", edit["focus"]) <= 1:
            raise ValueError(f"Invalid focus at {at}.")
        if (
            mode in ("headline", "chapter", "takeaway") or (mode == "split" and not shot.get("items"))
        ) and not shot.get("title", "").strip():
            raise ValueError(f"Give the {mode} at {at} a title.")
        if mode == "chapter" and "number" not in shot:
            raise ValueError(f"Give the chapter at {at} a number.")
        items = shot.get("items", [])
        if (
            mode == "compare"
            and len(items) != 2
            or mode == "board"
            and not 2 <= len(items) <= 3
            or mode == "split"
            and len(items) > 4
        ):
            raise ValueError(f"At {at}, use 2 comparison labels, 2–3 board steps or up to 4 split rows.")
        until = shots[i + 1]["at"] if i + 1 < len(shots) else duration
        cue = at
        for t, label in items:
            if not cue <= t < until or not label.strip():
                raise ValueError(f"Check the label or reveal time at {t} in shot {at}.")
            cue = t
    return spans


def visible_words(words, spans):
    offset = index = 0
    for a, b in spans:
        while index < len(words):
            word = words[index]
            t, end, label = word
            center = midpoint(word)
            if center >= b:
                break
            index += 1
            if center >= a:
                first = min(b - 1, max(a, tick(t)))
                last = min(b, max(first + 1, tick(end)))
                yield word, (offset + first - a, offset + last - a, label)
        offset += b - a


def clock(frame):
    seconds, ms = divmod(round(frame * 1000 / FPS), 1000)
    minutes, s = divmod(seconds, 60)
    h, m = divmod(minutes, 60)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


class Cutaway:
    def __init__(self, path):
        self.video = None
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            with Image.open(path) as im:
                self.still = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        else:
            self.video = cv2.VideoCapture(str(path))
            if not self.video.isOpened():
                raise ValueError(f"Cannot read cutaway: {path}")
            self.fps = self.video.get(cv2.CAP_PROP_FPS)
            self.index = -1

    def frame(self, age):
        if self.video is None:
            return self.still
        target = math.floor(age * self.fps)
        if target > self.index:
            if target != self.index + 1:
                self.video.set(cv2.CAP_PROP_POS_FRAMES, target)
            ok, image = self.video.read()
            if not ok:
                raise ValueError(
                    "Cutaway is shorter than its shot. Shorten the shot or choose a longer clip."
                )
            self.still = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            self.index = target
        return self.still

    def close(self):
        if self.video is not None:
            self.video.release()


def encode(size, audio, target, credit, subtitles):
    w, h = size
    return sp.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-i",
            audio,
            *(["-i", subtitles] if subtitles else []),
            "-map",
            "0:v",
            "-map",
            "1:a",
            *(
                [
                    "-map",
                    "2:s",
                    "-c:s",
                    "mov_text",
                    "-metadata:s:s:0",
                    "language=eng",
                    "-disposition:s:0",
                    "0",
                ]
                if subtitles
                else []
            ),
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
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            "-metadata",
            f"comment={credit}",
            target,
        ],
        stdin=sp.PIPE,
    )


def attribution(edit):
    return "\n".join(edit[k] for k in ("credit", "visual_credit", "broll_credit") if edit.get(k)).strip()


def render(path, aspect, size, start, end, accents):
    cv2.setNumThreads(1)
    edit = json.loads(path.read_text())
    folder = path.parent
    source = (folder / edit["source"]).resolve(strict=True)
    dialogue = (folder / edit["dialogue"]).resolve(strict=True) if "dialogue" in edit else source
    shots = edit["shots"]
    spans = timeline(edit, start, end)
    words = json.loads((folder / "words.json").read_text())
    keep_together = set(edit.get("keep_together", []))
    protected = set()
    timed = []
    for word, timing in visible_words(words, spans):
        if word[0] in keep_together:
            protected.add(len(timed))
        timed.append(timing)
    captions = phrases(timed, FPS, protected)
    items = edit.get("inserts", [])
    inserts = []
    shift = 0
    if items:
        full = timeline(edit, 0, None)
        all_words = timed if full == spans else [timing for _, timing in visible_words(words, full)]
        shift = sum(max(0, min(b, spans[0][0]) - a) for a, b in full)
        inserts = placements(items, all_words, sum(b - a for a, b in full), FPS)
    track = edit.get("portrait_track", [])
    if track:
        sample_times, centers = map(np.asarray, zip(*track))
    times = [s["at"] for s in shots]
    sizes = {"landscape": (size * 16 // 9, size), "vertical": (size, size * 16 // 9)}
    if aspect != "both":
        sizes = {aspect: sizes[aspect]}
    targets = [folder / (name + ".mp4") for name in sizes]
    if any(p.resolve() in (source, dialogue) for p in targets):
        raise ValueError("Choose an output folder separate from the source.")
    if dialogue != source:
        length = sp.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", dialogue],
            text=True,
        )
        if float(length) + 1 / FPS < spans[-1][1] / FPS:
            raise ValueError("The dialogue track ends early. Supply the full, uncut recording.")
    probe = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height:stream_side_data=rotation",
                "-of",
                "json",
                source,
            ]
        )
    )["streams"][0]
    w, h = probe["width"], probe["height"]
    if any(side.get("rotation", 0) % 180 for side in probe.get("side_data_list", [])):
        w, h = h, w
    ratio = min(1, (size * 16 // 9) / max(w, h))
    w, h = round(w * ratio), round(h * ratio)
    first, last = spans[0][0], spans[-1][1]
    filters = f"fps={FPS}:start_time=0,trim=start_frame={first}:end_frame={last},scale={w}:{h},tpad=stop_mode=clone:stop_duration=0.1"
    decode = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-threads",
        "2",
        "-i",
        source,
        "-map",
        "0:v:0",
        "-filter_threads",
        "1",
        "-vf",
        filters,
        "-frames:v",
        str(last - first),
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    with tempfile.TemporaryDirectory(dir=folder) as directory:
        work = Path(directory)
        audio = work / "mix.m4a"
        srt = work / "captions.srt"
        srt.write_text(
            "".join(
                f"{i}\n{clock(a)} --> {clock(b)}\n{label}\n\n" for i, (a, b, label) in enumerate(captions, 1)
            )
        )
        strength = edit.get("denoise", 0 if dialogue != source else None)
        soundtrack(
            dialogue, audio, spans, shots, accents and edit.get("graphic_sounds", False), FPS, strength
        )
        with ExitStack() as stack:
            decoder = stack.enter_context(sp.Popen(decode, stdout=sp.PIPE))
            outputs = []
            credit = attribution(edit)
            for target, dims in zip(targets, sizes.values()):
                subtitles = srt if dims[0] > dims[1] and captions else None
                encoder = stack.enter_context(encode(dims, audio, work / target.name, credit, subtitles))
                outputs.append((Canvas(*dims), encoder))
            out = cue = span = 0
            active = None
            media = {}
            insert_index = 0
            try:
                for frame in range(first, last):
                    data = decoder.stdout.read(w * h * 3)
                    if len(data) != w * h * 3:
                        raise ValueError(f"Video ended at {frame / FPS:.2f}s. Check source duration.")
                    if frame >= spans[span][1]:
                        span += 1
                    if frame < spans[span][0]:
                        continue
                    t = frame / FPS
                    current = out + shift
                    while insert_index < len(inserts) and current >= inserts[insert_index]["stop"]:
                        insert_index += 1
                    insert = (
                        inserts[insert_index]
                        if insert_index < len(inserts) and current >= inserts[insert_index]["start"]
                        else None
                    )
                    shot = insert or shots[bisect_right(times, t) - 1]
                    if active is not shot:
                        for clip in media.values():
                            clip.close()
                        media.clear()
                        active = shot
                        display = (
                            {"at": 0, "template": "camera", "label": insert.get("label")} if insert else shot
                        )
                        clips = {}
                        for canvas, _ in outputs:
                            asset = shot.get("broll")
                            if insert:
                                asset = (
                                    insert.get("vertical", insert["file"])
                                    if canvas.portrait
                                    else insert["file"]
                                )
                            if asset:
                                if asset not in media:
                                    media[asset] = Cutaway(folder / asset)
                                clips[canvas] = media[asset]
                        if insert and all(clip.video is None for clip in media.values()):
                            display["template"] = "push"
                    rgb = np.frombuffer(data, np.uint8).reshape(h, w, 3)
                    while cue < len(captions) and out >= captions[cue][1]:
                        cue += 1
                    label = captions[cue][2] if cue < len(captions) and out >= captions[cue][0] else ""
                    for canvas, proc in outputs:
                        focus = shot.get("focus", 0.5 if media else edit["focus"])
                        if canvas.portrait and track and not media and "focus" not in shot:
                            focus = float(np.interp(t, sample_times, centers))
                        when = (current - insert["start"]) / FPS if insert else t
                        picture = rgb
                        if media:
                            picture = clips[canvas].frame(when - display["at"])
                        image = canvas.frame(picture, display, when, focus, label if canvas.portrait else "")
                        proc.stdin.write(image.tobytes())
                    out += 1
                if decoder.wait():
                    raise ValueError("FFmpeg could not decode the video.")
                for _, proc in outputs:
                    proc.stdin.close()
                    if proc.wait():
                        raise ValueError("FFmpeg could not encode the edit.")
            finally:
                for clip in media.values():
                    clip.close()
                for proc in [decoder, *(p for _, p in outputs)]:
                    if proc.poll() is None:
                        proc.terminate()
        (work / "mix.sqlite").replace(folder / "mix.sqlite")
        for target in targets:
            (work / target.name).replace(target)
        srt.replace(folder / srt.name)
    return {
        "frames": out,
        "seconds": out / FPS,
        "videos": [str(p) for p in targets],
        "captions": str(folder / "captions.srt"),
    }
