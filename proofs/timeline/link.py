import ast
import random
import subprocess
from pathlib import Path

from firstcut.render import keep_ranges

folder = Path(__file__).resolve().parent

rng = random.Random(42)
cases = [(0, 10, [(1, 4), (3, 5), (8, 10)]), (3, 6, [(0, 10)]), (10, 10, []), (0, 1, [])]
for _ in range(1000):
    first, last = sorted(rng.choices(range(101), k=2))
    cuts = [tuple(sorted(rng.choices(range(101), k=2))) for _ in range(rng.randrange(16))]
    cases.append((first, last, sorted(cuts)))
lines = [" ".join(map(str, [a, b, *(t for pair in cuts for t in pair)])) for a, b, cuts in cases]
result = subprocess.check_output(
    [folder / ".lake/build/bin/ranges"], input="\n".join(lines) + "\n", text=True
)
for line, (a, b, cuts) in zip(result.splitlines(), cases, strict=True):
    spans = list(keep_ranges(cuts, a, b))
    assert ast.literal_eval(line) == spans, (a, b, cuts)
    assert [f for lo, hi in spans for f in range(lo, hi)] == [
        f for f in range(a, b) if not any(lo <= f < hi for lo, hi in cuts)
    ]
print(f"{len(cases)} frame selections match Lean and the per-frame reference.")
