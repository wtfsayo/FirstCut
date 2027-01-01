"""Place supplied evidence on the finished dialogue, not a fixed cut interval."""

import json
import math
import os
from itertools import pairwise


def brief(path, folder):
    if path is None:
        return {}
    data = json.loads(path.read_text())
    for item in (*data.get("inserts", []), *data.get("library", [])):
        for key in ("file", "vertical"):
            if key == "file" or key in item:
                asset = (path.parent / item[key]).resolve(strict=True)
                item[key] = os.path.relpath(asset, folder.resolve())
    return data


def normalize(text):
    return "".join(c for c in text.casefold() if c.isalnum())


def locate(item, tokens, timed, length, fps):
    phrase = item["phrase"]
    query = [normalize(w) for w in phrase.split()]
    occurrence = item.get("occurrence", 1)
    if not query or not all(query) or not isinstance(occurrence, int) or occurrence < 1:
        raise ValueError(f"Check phrase and occurrence: {phrase}")
    for i, token in enumerate(tokens):
        if token != query[0] or tokens[i : i + len(query)] != query:
            continue
        occurrence -= 1
        if not occurrence:
            break
    else:
        return None
    lead, tail = item.get("lead", 0.35), item.get("tail", 0.45)
    if not all(math.isfinite(t) and t >= 0 for t in (lead, tail)) or not 0 <= item.get("focus", 0.5) <= 1:
        raise ValueError(f"Check lead, tail and focus: {phrase}")
    first = max(0, timed[i][0] - round(lead * fps))
    last = min(length, timed[i + len(query) - 1][1] + round(tail * fps))
    return {**item, "start": first, "stop": last, "anchor": timed[i][0]}


def placements(items, timed, length, fps):
    if not items:
        return []
    tokens = [normalize(w) for _, _, w in timed]
    result = []
    for item in items:
        row = locate(item, tokens, timed, length, fps)
        if row is None:
            raise ValueError(
                f"No match in retained speech for “{item['phrase']}” (occurrence {item.get('occurrence', 1)})."
            )
        result.append(row)
    result.sort(key=lambda row: row["anchor"])
    for a, b in pairwise(result):
        if a["anchor"] == b["anchor"]:
            raise ValueError(f"Two visuals target the same word: {b['phrase']}")
        if a["stop"] > b["start"]:
            cut = min(b["anchor"], max(a["anchor"] + 1, (a["stop"] + b["start"]) // 2))
            a["stop"] = b["start"] = cut
    return result
