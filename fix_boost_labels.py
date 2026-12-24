"""
Recompute the `boosting` action on rows where the boost button was NOT detected
(flags.txt says "missing boost indicator"). On those rows the old label was a copy
of an earlier frame's button state. Rows where the button was detected are kept.

The replacement comes from the stored boost levels (obs[-2]): a straight line is
fitted over a window of frames, and boosting = 1 if the level is clearly draining.
By default the window is CENTRED on the frame (uses a few future frames too), which
is fine offline and removes the ~0.2 s lag of a past-only window. Use --causal to
match the live pipeline's past-only window instead.

Usage:
    python fix_boost_labels.py data              # every data*/ folder under ./data
    python fix_boost_labels.py data --causal
    python fix_boost_labels.py data --write      # also write data_fixed.jsonl per folder
"""

import json
import os
import re
import sys

import numpy as np

WINDOW = 8  # frames in the trend window
DROP_RATE = 0.15  # level per second that counts as draining
FALLING_FRAC = 0.6  # share of steps that must go down
SRC_FPS, SAMPLE_FPS = 30.0, 20.0
STEP = SRC_FPS / SAMPLE_FPS


def ts_of(k):
    """Timestamps of the sampled frames: source frame round(k * 1.5) at 30 fps."""
    return round(k * STEP) / SRC_FPS


def draining(levels, lo, hi):
    """True if levels[lo:hi] is clearly going down."""
    v = np.array(levels[lo:hi], float)
    if len(v) < WINDOW // 2:
        return False
    t = np.array([ts_of(k) for k in range(lo, hi)])
    slope = np.polyfit(t - t[0], v, 1)[0]
    falling = np.mean(np.diff(v) < 0)
    return slope <= -DROP_RATE and falling >= FALLING_FRAC


def missing_rows(flags_path):
    """Observation numbers whose flag line says the boost button was missing."""
    out = set()
    for line in open(flags_path):
        m = re.search(r"For observation number:\s*(\d+)", line)
        if m and "missing boost indicator" in line:
            out.add(int(m.group(1)))
    return out


def fix_folder(folder, causal=False, write=False):
    rows = [
        json.loads(l) for l in open(os.path.join(folder, "data.jsonl")) if l.strip()
    ]
    if not rows:
        return None
    miss = missing_rows(os.path.join(folder, "flags.txt"))
    levels = [r["obs"][-2] for r in rows]
    n = len(rows)

    changed_1to0 = changed_0to1 = 0
    for k in miss:
        if k >= n:
            continue
        if causal:
            lo, hi = max(0, k - WINDOW + 1), k + 1
        else:
            lo, hi = max(0, k - WINDOW // 2), min(n, k + WINDOW // 2 + 1)
        new = 1.0 if draining(levels, lo, hi) else 0.0
        old = rows[k]["action"][3]
        if old >= 0.5 and new < 0.5:
            changed_1to0 += 1
        elif old < 0.5 and new >= 0.5:
            changed_0to1 += 1
        rows[k]["action"][3] = new

    if write:
        with open(os.path.join(folder, "data_fixed.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps({"obs": r["obs"], "action": r["action"]}) + "\n")
    return n, len([k for k in miss if k < n]), changed_1to0, changed_0to1


def main(root, causal=False, write=False):
    tot = [0, 0, 0, 0]
    for name in sorted(os.listdir(root)):
        folder = os.path.join(root, name)
        if not (
            os.path.isdir(folder)
            and os.path.exists(os.path.join(folder, "data.jsonl"))
            and os.path.exists(os.path.join(folder, "flags.txt"))
        ):
            continue
        res = fix_folder(folder, causal, write)
        if res is None:
            print(f"{name}: empty, skipped")
            continue
        tot = [a + b for a, b in zip(tot, res)]
    n, miss, d10, d01 = tot
    print(f"rows {n}, button missing on {miss} ({miss / n:.1%})")
    print(
        f"boosting changed 1->0 on {d10} rows, 0->1 on {d01} rows "
        f"({(d10 + d01) / n:.1%} of all rows)"
    )
    if write:
        print("wrote data_fixed.jsonl next to each data.jsonl (originals untouched)")


if __name__ == "__main__":
    main(sys.argv[1], causal="--causal" in sys.argv, write="--write" in sys.argv)
