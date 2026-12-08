#!/usr/bin/env python3
"""Compare two exact-backend test outputs without NumPy."""
import array
import math
import sys

D, H, STEPS = 128, 32, 16
counts = D*H, D*D*H
stream = [open(f, "rb") for f in sys.argv[1:]]
assert len(stream) == 2, "usage: compare_snapshots.py stock.bin v5.bin"
has_diff = False
for step in range(STEPS):
    for count, label in zip(counts, ("attn", "state")):
        raw = [f.read(count*4) for f in stream]
        assert all(len(r) == count*4 for r in raw), "short snapshot file"
        samples = [array.array("f", r) for r in raw]
        a, b = samples
        assert all(math.isfinite(x) and math.isfinite(y) for (x, y) in zip(a,b)), "nonfinite snapshot"
        diff = max(abs(x-y) for (x, y) in zip(a,b))
        exact = raw[0] == raw[1]
        print(f"step={step} kind={label} bit_exact={exact} max_abs={diff:.9g}")
        has_diff |= not exact
assert all(not f.read(1) for f in stream), "unexpected trailing data"
raise SystemExit(int(has_diff))
