"""Group words on the edited clock, including phrases that span removed fillers."""

import re

PREFIX = {
    "a",
    "an",
    "the",
    "this",
    "that",
    "my",
    "our",
    "your",
    "their",
    "its",
    "his",
    "her",
    "to",
    "at",
    "of",
    "from",
    "with",
    "on",
    "by",
    "for",
    "into",
    "about",
    "and",
    "or",
    "but",
    "if",
    "because",
    "so",
    "very",
    "actually",
    "through",
    "in",
    "since",
    "is",
    "are",
    "was",
    "were",
    "been",
    "i",
    "we",
    "you",
    "he",
    "she",
    "it",
    "it's",
    "i've",
    "that's",
    "they",
    "can",
    "will",
    "would",
}
CLAUSE = {
    "and",
    "but",
    "or",
    "because",
    "when",
    "since",
    "while",
    "that",
    "which",
    "who",
    "where",
    "then",
    "so",
}


def boundary(left, right):
    if left.endswith((".", "!", "?")):
        return -5
    if left.endswith((",", ":", ";")):
        return -2
    if left.lower() in PREFIX or (left[:1].isupper() and right[:1].isupper()):
        return 6
    if right.lower() in CLAUSE:
        return -1
    return 0


def layout(tokens, start, protected):
    text = " ".join(tokens)
    if len(text) <= 25 or len(tokens) == 1:
        return 0, text
    best = None
    for i in range(1, len(tokens)):
        a, b = " ".join(tokens[:i]), " ".join(tokens[i:])
        if max(len(a), len(b)) > 26:
            continue
        cost = abs(len(a) - len(b)) / 10 + max(0, boundary(tokens[i - 1], tokens[i]))
        if start + i in protected:
            cost += 8
        if best is None or cost < best[0]:
            best = cost, a + "\n" + b
    return best


def phrases(timed, fps, protected):
    # Score adjacent cues together: a local four-word break can strand the next word.
    n = len(timed)
    cost = [0.0] * (n + 1)
    choices = {}
    for i in reversed(range(n)):
        first = timed[i][0]
        words = []
        cost[i] = float("inf")
        for j in range(i, min(n, i + 10)):
            start, end, word = timed[j]
            if j > i and (
                start - timed[j - 1][1] > 0.46 * fps
                or end - first > 3.35 * fps
                or re.search(r'[.!?][”"]?$', words[-1])
            ):
                break
            words.append(word)
            fit = layout(words, i, protected)
            if fit is None:
                break
            wrap, text = fit
            next_at = timed[j + 1][0] if j + 1 < n else end
            until = min(next_at, end + round(0.32 * fps)) if j + 1 < n else end
            duration = (until - first) / fps
            split = boundary(word, timed[j + 1][2]) if j + 1 < n else 0
            if j + 1 in protected:
                split += 8
            penalty = 2.7 + wrap + split + 13 * max(0, 1.1 - duration) ** 2 + 1.7 * (duration - 1.75) ** 2
            score = cost[j + 1] + penalty
            if score < cost[i]:
                cost[i] = score
                choices[i] = (j + 1, first, until, text)
    result = []
    i = 0
    while i < n:
        i, a, b, text = choices[i]
        result.append((a, b, text))
    return result
