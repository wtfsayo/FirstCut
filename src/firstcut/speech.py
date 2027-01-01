"""English speech alignment and conservative, source-time edit decisions."""

import re
import subprocess as sp
from difflib import SequenceMatcher
from itertools import pairwise

import numpy as np
from pocketsphinx import Decoder
from scipy.signal import correlate

HZ = 16000
FPS = 30
RESTART_WORDS = {
    "i",
    "i'm",
    "i've",
    "i'd",
    "i'll",
    "we",
    "we're",
    "we've",
    "you",
    "you're",
    "he",
    "he's",
    "she",
    "she's",
    "it",
    "it's",
    "they",
    "they're",
    "that's",
    "there's",
    "the",
    "a",
    "an",
    "this",
    "these",
    "those",
    "my",
    "our",
    "your",
    "their",
    "some",
    "and",
    "but",
    "so",
    "or",
    "if",
    "to",
    "of",
    "for",
    "from",
    "on",
    "at",
    "in",
    "with",
    "as",
    "about",
    "around",
    "is",
    "are",
    "was",
    "were",
    "be",
    "would",
    "could",
    "should",
    "when",
    "how",
    "what",
    "then",
    "even",
    "just",
    "more",
    "like",
}


def tick(seconds):
    return round(seconds * FPS)


def midpoint(word):
    return (word[0] + word[1]) * FPS / 2


def mono(path):
    return np.frombuffer(
        sp.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                path,
                "-map",
                "0:a:0",
                "-af",
                "aresample=16000:async=1:first_pts=0",
                "-ac",
                "1",
                "-f",
                "f32le",
                "-",
            ]
        ),
        "<f4",
    )


def db(x):
    return 20 * np.log10(np.maximum(1e-7, x))


def levels(samples, step):
    blocks = samples[: len(samples) // step * step].reshape(-1, step)
    return db(np.sqrt(np.einsum("ij,ij->i", blocks, blocks) / step))


def profile(samples, rate):
    from scipy.signal import welch

    quiet, speech = np.percentile(levels(samples, rate // 50), [10, 85])
    f, power = welch(samples, rate, nperseg=min(2048, len(samples)))
    upper = power[(f >= 2200) & (f < 5000)].sum() / max(1e-15, power.sum())
    return {
        "peak_dbfs": round(float(db(np.max(np.abs(samples)))), 2),
        "full_scale_samples": int(np.count_nonzero(np.abs(samples) >= 0.9999)),
        "quiet_dbfs": round(float(quiet), 1),
        "speech_dbfs": round(float(speech), 1),
        "upper_mid_db": round(float(db(np.sqrt(upper))), 1),
    }


def token(text):
    return re.sub(r"[^\w']", "", text.casefold().replace("’", "'"))


def align(words, samples):
    """Align small contiguous dictionary runs; never guess phones for unknown words."""
    labels = [token(w[2]) for w in words]
    config = {"lm": None, "loglevel": "FATAL", "beam": 1e-100, "wbeam": 1e-80, "bestpath": False}
    decoder = Decoder(**config)
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    phones = [[] for _ in words]
    lo = 0
    while lo < len(words):
        hi = lo
        while hi < len(words) and decoder.lookup_word(labels[hi]):
            hi += 1
            if (
                hi == len(words)
                or words[hi - 1][1] - words[lo][0] >= 5
                or words[hi][0] - words[hi - 1][1] > 0.35
                or words[hi - 1][2].endswith((".", "?", "!"))
            ):
                break
        if hi <= lo + 1:
            lo += 1
            continue
        start = max(0, round(words[lo][0] * 100) - 10)
        end = round(words[hi - 1][1] * 100) + 10
        data = pcm[start * 160 : end * 160].tobytes()
        try:
            decoder.set_align_text(" ".join(labels[lo:hi]))
            for pass_number in range(2):
                if pass_number:
                    decoder.set_alignment()
                decoder.start_utt()
                decoder.process_raw(data, False, True)
                decoder.end_utt()
            # Native child iterators expire when the parent advances.
            entries = []
            for item in decoder.get_alignment():
                if item.name.startswith("<"):
                    continue
                sounds = [
                    [(start + p.start) / 100, (start + p.start + p.duration) / 100, p.name]
                    for p in item
                    if p.duration
                ]
                entries.append((item.name.partition("(")[0], sounds))
        except RuntimeError:
            # A failed state alignment leaves the decoder in an unfinished utterance.
            decoder = Decoder(**config)
            lo = hi
            continue
        if [name for name, _ in entries] == labels[lo:hi]:
            for j, (_, sounds) in enumerate(entries, lo):
                a, b, _ = words[j]
                if sounds and abs(sounds[0][0] - a) <= 0.19 and abs(sounds[-1][1] - b) <= 0.22:
                    phones[j] = sounds
        lo = hi
    return phones


def pitch(samples, rate):
    if len(samples) < rate * 0.025 or np.std(samples) < 0.0005:
        return 0.0
    x = samples - samples.mean()
    corr = correlate(x, x, method="fft")[len(x) - 1 :]
    lo = rate // 360
    lag = lo + np.argmax(corr[lo : rate // 75])
    return float(rate / lag) if corr[lag] > 0.42 * corr[0] else 0.0


def join_risk(samples, a, b, rate):
    n = round(0.04 * rate)
    before, after = samples[max(0, a - n) : a], samples[b : b + n]
    f1, f2 = pitch(before, rate), pitch(after, rate)
    pitch_jump = abs(12 * np.log2(f1 / f2)) if f1 and f2 else 0.0
    # Compare only quiet frames, not the loudness of different vowels.
    floors = [levels(s, rate // 200) for s in (before, after)]
    floor_jump = 0.0
    if all(len(v) and np.median(v) < -40 for v in floors):
        floor_jump = abs(max(-75.0, float(np.median(floors[0]))) - max(-75.0, float(np.median(floors[1]))))
    return round(float(pitch_jump), 1), round(floor_jump, 1)


def candidates(words, samples, review):
    tokens = [token(w[2]) for w in words]
    filler = set()
    for i, t in enumerate(tokens):
        if re.fullmatch(r"u+h+|u+m+|er+m*|ah+|eh+", t):
            filler.add(i)
        if tokens[i : i + 2] != ["you", "know"] or i + 2 >= len(words):
            continue
        before, after = tokens[i - 1] if i else "", tokens[i + 2]
        if (
            before in {"do", "did", "how", "if", "as", "that's", "does", "would", "should", "can", "what"}
            or after in {"what", "whether", "where", "who", "why", "how", "that", "the", "this", "it"}
            and not words[i + 1][2].endswith(",")
        ):
            continue
        if (
            words[i + 1][2].endswith(",")
            or before in {"and", "or", "that", "but"}
            and after in {"i", "you", "we", "they"}
            or before == "or"
            and "to" in tokens[max(0, i - 7) : i]
        ):
            filler.update((i, i + 1))
    keep = [i for i in range(len(words)) if i not in filler]
    if not keep:
        raise ValueError("Only hesitations detected. Choose a recording with speech.")
    clean = [tokens[i] for i in keep]
    lines = []
    start = 0
    for j, index in enumerate(keep):
        if words[index][2].endswith((".", "!", "?")) or j + 1 == len(keep):
            lines.append((start, j + 1))
            start = j + 1
    drop = {}

    def quality(lo, hi):
        a, b = keep[lo], keep[hi - 1]
        audio = samples[round(words[a][0] * HZ) : round(words[b][1] * HZ)]
        if len(audio) < 320:
            return -100
        pauses = sum(max(0, words[t][0] - words[s][1] - 0.35) for s, t in pairwise(keep[lo:hi]))
        return (
            -2 * (b - a + 1 - (hi - lo))
            - 3 * pauses
            - 100 * np.mean(abs(audio) > 0.99)
            + min(0, float(db(audio.std())) + 32)
        )

    def remove(lo, hi, reason):
        for i in keep[lo:hi]:
            drop[i] = reason

    def meaning(line):
        aliases = {
            "begin": "start",
            "purchase": "buy",
            "purchased": "bought",
            "obtain": "get",
            "finish": "complete",
        }
        return [
            aliases.get(t, t) for t in line if t not in {"basically", "actually", "really", "essentially"}
        ]

    if len(lines) > 1:
        for (a, b), (c, d) in pairwise(lines):
            one, two = clean[a:b], clean[c:d]
            if min(len(one), len(two)) < 4 or keep[a] in drop:
                continue
            if one != two:
                score = SequenceMatcher(None, one, two).ratio()
                if score < 0.55:
                    continue
                # Similar sentences may contradict one another. Only discard a take
                # when the differences are optional discourse markers or synonyms.
                if meaning(one) != meaning(two):
                    if score < 0.80:
                        continue
                    review.append(
                        {
                            "at": words[keep[c]][0],
                            "reason": "similar wording, different content",
                            "similarity": round(score, 3),
                        }
                    )
                    continue
            lo, hi = (a, b) if quality(a, b) <= quality(c, d) else (c, d)
            remove(lo, hi, "retake")
    # Function-word runs are usually restarts. Don't collapse quantities,
    # emphatic modifiers, or valid constructions like "had had" and "that that".
    for i in range(len(clean)):
        if clean[i : i + 2] != ["hold", "on"]:
            continue
        for j in range(i + 2, min(i + 6, len(clean) - 1)):
            for k in range(max(0, i - 5), i - 1):
                if clean[k : k + 2] == clean[j : j + 2] and not any(
                    words[p][2].endswith((".", "!", "?")) for p in keep[k:i]
                ):
                    remove(k, j, "retake")
                    break
    for i, t in enumerate(clean):
        if keep[i] in drop:
            continue
        for size in range(min(12, (len(clean) - i) // 2), 0, -1):
            if size == 1 and t not in RESTART_WORDS:
                continue
            if clean[i : i + size] != clean[i + size : i + size * 2] or any(
                keep[j] in drop for j in range(i, i + size * 2)
            ):
                continue
            if any(words[k][2].endswith((".", "!", "?")) for k in keep[i : i + size]):
                continue
            if any(t in {"not", "never", "no", "nor"} or t.endswith("n't") for t in clean[i : i + size]):
                continue
            if size == 1 and words[keep[i + 1]][0] - words[keep[i]][1] > 1.5:
                continue
            remove(i, i + size, "restart")
            break
        if (
            clean[i : i + 2] in (["i", "mean"], ["sorry", "no"])
            and i >= 2
            and clean[i + 2 : i + 4] == clean[i - 2 : i]
        ):
            remove(i - 2, i + 2, "correction")
    return {**dict.fromkeys(filler, "filler"), **drop}


def pause_target(previous, following):
    if re.match(r"(?i)(?:chapter|step|lesson|rule|next)\b", following):
        return 0.64
    if previous.endswith(("?", "!", ":")) or re.match(r"(?i)(?:but|imagine|remember|however)\b", following):
        return 0.48
    if previous.endswith("."):
        return 0.34
    if previous.endswith((",", ";")):
        return 0.21
    return 0.13


def breaths(x, offset, floor, speech):
    # Broad, sustained, unvoiced energy inside a word-free gap. A false positive
    # keeps a little extra space rather than cutting through a possible inhale.
    rms = levels(x, 160)
    mask = (rms > max(floor + 5, -64)) & (rms < speech - 6)
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    for a, b in edges.reshape(-1, 2):
        if b - a < 7:
            continue
        segment = x[a * 160 : b * 160]
        crossings = np.mean(np.signbit(segment[1:]) != np.signbit(segment[:-1]))
        if crossings > 0.055 and not pitch(segment[:640], HZ):
            yield offset + a / 100, offset + b / 100


def alternate_join(words, samples, lo, right, speech):
    # Search both edges on the *video* clock. A quiet point in continuous
    # audio isn't useful if frame rounding moves it into the next syllable.
    first, last = words[lo], words[right - 1]
    left, following = words[lo - 1], words[right]
    a0 = max(left[1] - 0.024, first[0] - 0.12, sum(left[:2]) / 2 + 0.018)
    a1 = min(first[0] + 0.048, sum(first[:2]) / 2 - 0.005)
    b0 = max(last[1] - 0.048, sum(last[:2]) / 2 + 0.005)
    b1 = min(following[0] + 0.024, last[1] + 0.12, sum(following[:2]) / 2 - 0.018)

    def edges(start, end):
        for frame in range(int(np.ceil(start * FPS)), int(np.floor(end * FPS)) + 1):
            index = round(frame * HZ / FPS)
            if 120 <= index <= len(samples) - 120:
                yield frame, index, float(db(samples[index - 120 : index + 120].std()))

    best = None
    for fa, a, x in edges(a0, a1):
        for fb, b, y in edges(b0, b1):
            if fb - fa < 2 or min(x, y) > speech - 2:
                continue
            jump, floor = join_risk(samples, a, b, HZ)
            if floor > 25 or (jump > 7 and max(x, y) > speech - 10):
                continue
            score = (
                max(x, speech - 25)
                + max(y, speech - 25)
                + jump
                + 90 * (abs(fa / FPS - first[0]) + abs(fb / FPS - last[1]))
            )
            if best is None or score < best[0]:
                best = score, fa / FPS, fb / FPS
    return best


def plan_edits(words, samples, duration, editorial=()):
    phones = align(words, samples)
    # Move a shared boundary once for both neighbors. Updating words one at
    # a time can leave a short filler entirely on the wrong side of a cut.
    for i, sounds in enumerate(phones):
        if not sounds:
            continue
        a, b = sounds[0][0], sounds[-1][1]
        if a < words[i][1] and (i == 0 or a >= words[i - 1][1]):
            words[i][0] = a
        next_start = duration if i + 1 == len(words) else words[i + 1][0]
        if i + 1 < len(words) and phones[i + 1]:
            next_start = phones[i + 1][0][0]
        if words[i][0] < b <= next_start and (i + 1 == len(words) or b < words[i + 1][1]):
            words[i][1] = b
    profile_data = profile(samples, HZ)
    skipped = []
    proposed = candidates(words, samples, skipped)
    pauses, accepted = [], []
    speech = profile_data["speech_dbfs"]
    floor = profile_data["quiet_dbfs"]
    quiet = min(speech - 8, max(floor + 6, speech - 25))

    def edge(j, side):
        if not phones[j]:
            return words[j][side]
        phone = phones[j][-1] if side else phones[j][0]
        return phone[side]

    def valley(left, right, preferred):
        first = max(0, round(left * HZ))
        last = min(len(samples), round(right * HZ))
        if last - first < 80:
            return min(duration, max(0, preferred))
        power = levels(samples[first:last], 80)
        times = (first + 40 + 80 * np.arange(len(power))) / HZ
        score = np.maximum(power, quiet - 10) + 120 * abs(times - preferred)
        return round(float(times[score.argmin()]), 5)

    kept = [i for i in range(len(words)) if i not in proposed]
    removed = set()
    for left, right in pairwise([-1, *kept, len(words)]):
        if right == left + 1:
            continue
        lo, hi = left + 1, right - 1
        reason = next((proposed[j] for j in range(lo, right) if proposed[j] != "filler"), "filler")
        a = (
            0
            if left < 0
            else valley(max(edge(left, 1) - 0.008, edge(lo, 0) - 0.09), edge(lo, 0) + 0.022, edge(lo, 0))
        )
        b = (
            duration
            if right == len(words)
            else valley(edge(hi, 1) - 0.022, min(edge(right, 0) + 0.008, edge(hi, 1) + 0.09), edge(hi, 1))
        )
        if left >= 0:
            a = max(edge(left, 1) - 0.008, min(a, sum(words[lo][:2]) / 2 - 0.018))
        if right < len(words):
            if not phones[hi] and edge(right, 0) - b > 0.15:
                b = valley(edge(right, 0) - 0.095, edge(right, 0), edge(right, 0) - 0.04)
            b = min(edge(right, 0) + 0.008, max(b, sum(words[hi][:2]) / 2 + 0.018))
        risk = None
        if (
            b - a < 0.055
            or left >= 0
            and (a < edge(left, 1) - 0.025 or a <= sum(words[left][:2]) / 2 + 0.017)
            or right < len(words)
            and (b > edge(right, 0) + 0.025 or b >= sum(words[right][:2]) / 2 - 0.017)
            or a >= sum(words[lo][:2]) / 2 - 0.017
            or b <= sum(words[hi][:2]) / 2 + 0.017
        ):
            risk = "overlapping words"
        elif left >= 0 and right < len(words):
            pa, pb = round(a * HZ), round(b * HZ)
            jump, ambient = join_risk(samples, pa, pb, HZ)
            ends = [
                float(db(samples[t - 40 : t + 40].std())) for t in (pa, pb) if 40 <= t <= len(samples) - 40
            ]
            if token(words[left][2]) in {"or", "not", "nor"} and a - edge(left, 1) < 0.025:
                risk = "tight conjunction or negation"
            elif len(ends) != 2 or min(ends) > speech - 4 or jump > 7 and max(ends) > speech - 10:
                risk = "voiced boundary"
            elif ambient > 25:
                # A longer fade across quiet handles is preferable to joining a
                # consonant directly to a completely gated pause.
                earlier = max(edge(left, 1) - 0.008, a - 0.045)
                later = min(edge(right, 0) + 0.008, b + 0.10)
                alt_a = valley(earlier, a + 0.005, earlier)
                alt_b = valley(b - 0.005, later, later)
                alt_pitch, alt_floor = join_risk(samples, round(alt_a * HZ), round(alt_b * HZ), HZ)
                if alt_floor <= 25 and alt_pitch <= 7 and alt_a <= a and alt_b >= b:
                    a, b = alt_a, alt_b
                else:
                    risk = "background change"
            elif (not phones[left] or not phones[right]) and max(ends) > speech - 5:
                risk = "uncertain alignment"
        if risk and left >= 0 and right < len(words) and token(words[left][2]) not in {"not", "nor", "or"}:
            alternative = alternate_join(words, samples, lo, right, speech)
            if alternative:
                _, a, b = alternative
                risk = None
        if risk:
            skipped.append(
                {"at": words[lo][0], "reason": risk, "kept": " ".join(w[2] for w in words[lo:right])}
            )
        else:
            accepted.append([a, b, reason])
            removed.update(range(lo, right))
    if not kept:
        raise ValueError("No complete take remains.")
    for i, j in pairwise(range(len(words))):
        if i in removed or j in removed:
            continue
        start, end = edge(i, 1), edge(j, 0)
        target = pause_target(words[i][2], words[j][2])
        if end - start < max(0.36, target + 0.13):
            continue
        gap = samples[round(start * HZ) : round(end * HZ)]
        inhalations = list(breaths(gap, start, floor, speech))
        a, b = start + target * 0.53, end - target * 0.47
        for u, v in inhalations:
            if u < b and v > a:
                if u - start < end - v:
                    a = v + 0.035
                else:
                    b = u - 0.035
        if (
            b - a < 0.10
            or a < words[i][0] + 0.04
            or b > words[j][1] - 0.04
            or np.percentile(levels(samples[round(a * HZ) : round(b * HZ)], 160), 95) > quiet
        ):
            skipped.append({"at": start, "reason": "breath or speech in gap"})
            continue
        pauses.append([round(a, 4), round(b, 4), "pause"])
    for index, start, end, kind in (
        (0, 0, edge(0, 0) - 0.12, "lead"),
        (len(words) - 1, edge(-1, 1) + 0.25, duration, "tail"),
    ):
        if index in removed or end - start < 0.16:
            continue
        envelope = levels(samples[round(start * HZ) : round(end * HZ)], 320)
        if np.percentile(envelope, 95) > quiet:
            skipped.append({"at": start, "reason": f"possible speech in {kind}"})
        else:
            pauses.append([round(start, 4), round(end, 4), kind])
    for a, b in editorial:
        if not 0 <= a < b <= duration or tick(a) >= tick(b):
            raise ValueError(f"Invalid source cut: {a}–{b}")
        accepted.append([a, b, "editor"])
    cuts = []
    for a, b, reason in sorted(accepted + pauses):
        if cuts and tick(a) <= tick(cuts[-1][1]):
            cuts[-1][1] = max(b, cuts[-1][1])
            if reason == "editor":
                cuts[-1][2] = reason
        else:
            cuts.append([a, b, reason])
    removed.clear()
    index = 0
    for i, word in enumerate(words):
        center = midpoint(word)
        while index < len(cuts) and tick(cuts[index][1]) <= center:
            index += 1
        if center >= tick(duration) or (index < len(cuts) and tick(cuts[index][0]) <= center):
            removed.add(i)
    kept_words = [w for i, w in enumerate(words) if i not in removed]
    return (
        kept_words,
        [[a, b] for a, b, _ in cuts],
        {"accepted": cuts, "review": skipped, "phones": phones, "removed_words": sorted(removed)},
    )
