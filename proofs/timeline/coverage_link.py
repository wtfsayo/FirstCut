import random
import subprocess as sp
from pathlib import Path

from firstcut.broll import clear

folder = Path(__file__).resolve().parent

rng = random.Random(173)
cases = [(5, 10, [(0, 5), (10, 20)]), (5, 10, [(9, 12)]), (5, 10, [(0, 6)]), (5, 10, [])]
for _ in range(1000):
    start, stop = sorted(rng.sample(range(101), 2))
    spans = [sorted(rng.sample(range(101), 2)) for _ in range(rng.randrange(7))]
    cases.append((start, stop, spans))
lines = [" ".join(map(str, [a, b, *(t for span in spans for t in span)])) for a, b, spans in cases]
results = sp.check_output([folder / ".lake/build/bin/coverage"], input="\n".join(lines) + "\n", text=True)
for (a, b, spans), answer in zip(cases, results.splitlines(), strict=True):
    allowed = clear(a, b, spans)
    assert str(allowed).lower() == answer
    assert allowed == all(not (lo <= f < hi) for f in range(a, b) for lo, hi in spans)
print(f"{len(cases)} cutaway windows match Lean and the per-frame reference.")
