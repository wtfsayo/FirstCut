"""Prepare one 48 kHz master for both video layouts."""

import sqlite3
import subprocess as sp
from contextlib import closing
from pathlib import Path

import numpy as np

from .speech import db, join_risk, mono, profile

RATE = 48000


def _dialogue(source, target, samples, strength, stats):
    attenuation = np.clip((stats["upper_mid_db"] + 23) * 0.32, 0, 4)
    threshold = np.clip(10 ** ((stats["speech_dbfs"] - 3) / 20), 0.015, 0.25)
    # GregorR/rnnoise-models, beguiling-drafter-2018-08-30/bd.rnnn (voice / recording noise).
    filters = [
        f"aresample={RATE}:async=1:first_pts=0",
        "aformat=channel_layouts=mono",
        "highpass=f=76",
        "apad",
    ]
    if strength:
        # RNNoise delays dry and wet by one 10 ms window. Pad before it to recover the tail.
        filters.extend([f"arnndn=m=bd.rnnn:mix={strength}", "atrim=start_sample=480", "asetpts=N/SR/TB"])
    filters.extend(
        [
            f"equalizer=f=3200:t=q:w=1.05:g=-{attenuation:.2f}",
            f"adynamicequalizer=mode=cutabove:dfrequency=3400:dqfactor=1.3:tfrequency=3400:tqfactor=1:threshold={threshold * 0.42}:ratio=1.7:range=3:attack=4:release=110",
            f"adynamicequalizer=mode=cutabove:dfrequency=6900:dqfactor=1.5:tfrequency=6900:tqfactor=1.3:threshold={threshold * 0.24}:ratio=2:range=4:attack=2:release=72",
            f"acompressor=threshold={threshold}:ratio=1.5:attack=18:release=185:knee=3",
            f"atrim=end_sample={samples}",
        ]
    )
    sp.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            source.resolve(),
            "-map",
            "0:a:0",
            "-af",
            ",".join(filters),
            "-f",
            "f32le",
            target.resolve(),
        ],
        cwd=Path(__file__).parent,
        check=True,
    )


def _sound(mode, index):
    rng = np.random.default_rng(index)
    length = {"split": 0.082, "compare": 0.115, "board": 0.18, "chapter": 0.32, "takeaway": 0.19}[mode]
    t = np.arange(round(RATE * length)) / RATE
    phase = t / length
    noise = rng.standard_normal(len(t))

    def texture(width):
        return np.convolve(noise, np.ones(width) / np.sqrt(width), mode="same")

    if mode == "board":
        # A short, uneven stroke of a felt pen.
        sound = (texture(11) - 0.55 * texture(43)) * np.sin(np.pi * phase) ** 2
        sound *= 0.7 + 0.3 * np.cos(2 * np.pi * (24 * t + 60 * t * t))
    elif mode == "chapter":
        # Paper moving, followed by the soft impact of the page settling.
        sound = (texture(62) - 0.65 * texture(180)) * np.sin(np.pi * phase) ** 2
        u = np.maximum(0, t - 0.16)
        sound += 2 * np.sin(2 * np.pi * (124 * u - 158 * u * u)) * np.exp(-31 * u)
    else:
        frequency = {"split": 428, "compare": 270, "takeaway": 155}[mode] * rng.uniform(0.93, 1.07)
        resonance = np.sin(2 * np.pi * frequency * t * (1 - 0.18 * phase))
        sound = (resonance + 0.45 * texture(19)) * np.exp(-6 * phase)
    sound *= np.clip(np.minimum(t, length - t) / 0.003, 0, 1)
    return (sound / np.sqrt(np.mean(sound**2))).astype(np.float32)


def _cues(shots, fps):
    for shot in shots:
        mode = shot["template"]
        if mode in ("chapter", "takeaway"):
            yield round(shot["at"] * fps), mode, 0
        elif mode in ("board", "split", "compare"):
            last = -fps
            for i, (at, _) in enumerate(shot.get("items", [])):
                frame = round(at * fps)
                if frame - last >= 0.35 * fps:
                    yield frame, mode, i
                    last = frame


def _splice(pcm, ranges, stats, audit):
    # Shift both ends of a cut equally. Each offset cancels at the following
    # span, so the total sample count is unchanged and lip sync cannot drift.
    for i in range(len(ranges) - 1):
        left, end = ranges[i]
        start, right = ranges[i + 1]
        room = min((end - left) // 4, (right - start) // 4, (start - end) // 2)
        limit = min(round(0.016 * RATE), room)
        window = min(96, room)

        def cost(offset, end=end, start=start, window=window):
            a, b = end + offset, start + offset
            energy = sum(np.dot(pcm[t - window : t + window], pcm[t - window : t + window]) for t in (a, b))
            return energy + 10 * (pcm[a - 1] - pcm[b]) ** 2 + abs(offset) * 0.000003

        coarse = min(range(-limit, limit + 1, 24), key=cost)
        shift = min(range(max(-limit, coarse - 23), min(limit, coarse + 23) + 1), key=cost)
        a, b = end + shift, start + shift
        pitch, ambience = join_risk(pcm, a, b, RATE)
        level = float(db(max(pcm[t - window : t + window].std() for t in (a, b))))
        quiet = level < stats["speech_dbfs"] - 16
        ms = 32 if quiet else 8
        if ambience > 12:
            ms = 44
        elif pitch > 5:
            ms = 5
        half = min(room, round(ms * RATE / 2000))
        for attempt in range(3):
            fade = np.sin(np.linspace(0, np.pi / 2, 2 * half, dtype=np.float32)) ** 2
            overlap = pcm[a - half : a + half] * (1 - fade) + pcm[b - half : b + half] * fade
            jump = abs(float(overlap[half] - overlap[half - 1]))
            if jump < 0.025 or jump < 3 * np.std(np.diff(overlap)):
                break
            if attempt < 2:
                half = min(room, 2 * half)
        else:
            raise ValueError(f"Click at source {a / RATE:.3f}s. Move or remove that cut.")
        pcm[a - half : a], pcm[b : b + half] = overlap[:half], overlap[half:]
        ranges[i], ranges[i + 1] = (left, a), (b, right)
        audit.execute(
            "insert into joins values (?,?,?,?,?,?,?,?)",
            (a, b, shift, half * 2, pitch, ambience, jump, attempt + 1),
        )
    n = min(RATE // 125, (ranges[0][1] - ranges[0][0]) // 3)
    pcm[ranges[0][0] : ranges[0][0] + n] *= np.linspace(0, 1, n)
    n = min(RATE // 50, (ranges[-1][1] - ranges[-1][0]) // 3)
    pcm[ranges[-1][1] - n : ranges[-1][1]] *= np.linspace(1, 0, n)


def _blocks(pcm, ranges, cues, step):
    cue = next(cues, None)
    for start, end in ranges:
        active = []
        for a in range(start, end, 4 * RATE):
            b = min(a + 4 * RATE, end)
            stereo = np.empty((b - a, 2), dtype=np.float32)
            stereo[:] = pcm[a:b, None]
            while cue and cue[0] * step < b:
                frame, mode, index = cue
                cue = next(cues, None)
                pos = frame * step
                if pos < a:
                    continue
                room = pcm[max(start, pos - RATE // 2) : min(end, pos + RATE // 2)]
                level = np.sqrt(np.mean(room**2))
                sound = _sound(mode, frame)[: end - pos]
                if pos + len(sound) == end:
                    n = min(len(sound), RATE // 100)
                    sound[-n:] *= np.linspace(1, 0, n)
                pan = (-0.22, 0.22)[index] if mode == "compare" else 0
                gain = 0.105 if mode == "board" else 0.16
                active.append((pos, sound * (level * gain), pan))
            for pos, sound, pan in active:
                lo, hi = max(a, pos), min(b, pos + len(sound))
                stereo[lo - a : hi - a, 0] += sound[lo - pos : hi - pos] * (1 - pan)
                stereo[lo - a : hi - a, 1] += sound[lo - pos : hi - pos] * (1 + pan)
            active = [item for item in active if item[0] + len(item[1]) > b]
            yield stereo


def soundtrack(source, target, spans, shots, accents, fps, strength):
    stats = profile(mono(source), 16000)
    if strength is None:
        snr = stats["speech_dbfs"] - stats["quiet_dbfs"]
        strength = float(np.clip((38 - snr) / 24, 0, 1))
    if not 0 <= strength <= 1:
        raise ValueError("Set denoise between 0 (off) and 1 (full).")
    step = RATE // fps
    ranges = [(a * step, b * step) for a, b in spans]
    raw = target.with_suffix(".f32")
    _dialogue(source, raw, ranges[-1][1], strength, stats)
    pcm = np.memmap(raw, dtype="<f4", mode="c", shape=(ranges[-1][1],))
    with closing(sqlite3.connect(target.with_suffix(".sqlite"))) as audit, audit:
        audit.execute("create table levels(metric text primary key, value real)")
        audit.executemany("insert into levels values (?,?)", {**stats, "denoise": strength}.items())
        audit.execute(
            "create table joins(out_sample integer, in_sample integer, shift_samples integer, fade_samples integer, pitch_semitones real, floor_change_db real, step_amplitude real, attempts integer)"
        )
        _splice(pcm, ranges, stats, audit)
    cues = _cues(shots, fps) if accents else iter(())
    # Rebuild timestamps after loudnorm: it can leave a gap before the final block.
    master = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(RATE),
        "-ac",
        "2",
        "-i",
        "-",
        "-af",
        f"loudnorm=I=-20:TP=-4:LRA=9,aresample={RATE},atrim=end_sample={sum(b - a for a, b in ranges)},asetpts=N/SR/TB",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        target,
    ]
    with sp.Popen(master, stdin=sp.PIPE) as output:
        for block in _blocks(pcm, ranges, cues, step):
            output.stdin.write(memoryview(block).cast("B"))
        output.stdin.close()
        if output.wait():
            raise ValueError("FFmpeg could not master the soundtrack.")
    del pcm
    raw.unlink()
