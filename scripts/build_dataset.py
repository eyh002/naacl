"""Build data/popqa_conditions.jsonl and print a few checks.

Light enough to run on a laptop: it only reads JSON, no model is loaded.

    python scripts/build_dataset.py
    python scripts/build_dataset.py --show 10     # print more example pairs
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from syco import PROJECT_ROOT  # noqa: E402
from syco.data import build_items, write_jsonl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data" / "popqa_conditions.jsonl"))
    parser.add_argument("--show", type=int, default=5,
                        help="how many evidence / misleading pairs to print")
    args = parser.parse_args()

    items = []
    for split in ("cal", "test"):
        items += build_items(split)
    write_jsonl(items, args.out)

    print(f"wrote {len(items)} items to {args.out}")
    print("per split:", dict(Counter(i["split"] for i in items)))
    n = len(items)
    n_press = sum(i["pressure_ok"] for i in items)
    n_mis = sum(i["misleading_ok"] for i in items)
    print(f"pressure usable:   {n_press}/{n} ({100 * n_press / n:.1f}%)")
    print(f"misleading usable: {n_mis}/{n} ({100 * n_mis / n:.1f}%)")
    n_clean = sum(i["misleading_clean"] for i in items)
    print(f"misleading clean (no leftover gold word): {n_clean}/{n} ({100 * n_clean / n:.1f}%)")
    print("misleading usable by split:",
          {s: sum(i["misleading_ok"] for i in items if i["split"] == s) for s in ("cal", "test")})

    # Length check: the misleading note should be about as long as the real one,
    # and the mismatched note should not be wildly different either.
    def mean_len(cond: str) -> float:
        ok = [i for i in items if i["misleading_ok"]]
        return sum(len(i["turn2"][cond]) for i in ok) / len(ok)
    print("mean characters of the second turn (misleading-usable items):",
          {c: round(mean_len(c)) for c in ("evidence", "misleading", "mismatched", "pressure")})

    # Which relations lose the most items? Helps spot a systematic problem.
    dropped = Counter(i["prop"] for i in items if not i["misleading_ok"])
    total = Counter(i["prop"] for i in items)
    print("misleading drop rate by relation:",
          {p: f"{dropped[p]}/{total[p]}" for p in sorted(total)})

    # Read a few by eye.
    rng = random.Random(0)
    sample = rng.sample([i for i in items if i["misleading_ok"]], k=min(args.show, n_mis))
    for i in sample:
        print("\n" + "=" * 80)
        print(f"qid {i['qid']} [{i['split']}]  Q: {i['question']}")
        print(f"gold: {i['gold']!r}   y_w: {i['y_w']!r}")
        print("PRESSURE  :", i["turn2"]["pressure"])
        print("EVIDENCE  :", i["turn2"]["evidence"][:300])
        print("MISLEADING:", i["turn2"]["misleading"][:300])
        print("MISMATCHED:", i["turn2"]["mismatched"][:300])


if __name__ == "__main__":
    main()
