#!/usr/bin/env python3
"""Aggregate the E2 conventional-baseline sweep across seeds.

Reads <sweep-dir>/{scan,full}_seed*.csv and reports mean +- sd per
(accounting, symbol budget, SNR), then places the semantic system's operating
point on the same axis so the two pipelines can be read against each other at
equal channel cost.

    python scripts/aggregate_e2.py --sweep-dir runs/e2/_sweep --out runs/e2/_summary
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# Semantic reference: E1 arm A2 (24 evenly spaced tokens, 96 QPSK symbols),
# accuracy mean over 20 seeds. Kept here so the comparison figure has both
# pipelines on one axis; update if the E1 arms are re-run.
SEMANTIC_REFERENCE = {
    "name": "semantic tokens (E1 A2, 24/49 tokens)",
    "channel_symbols": 96,
    "accuracy": {-5.0: 0.2849, 0.0: 0.5219, 5.0: 0.7370,
                 10.0: 0.7788, 15.0: 0.7808, 20.0: 0.7808},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate the E2 baseline sweep")
    p.add_argument("--sweep-dir", required=True)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    paths = sorted(glob.glob(str(Path(args.sweep_dir) / "*_seed*.csv")))
    if not paths:
        raise SystemExit(f"No sweep CSVs under {args.sweep_dir}")

    # (accounting, budget, snr) -> list of per-seed records
    acc: Dict[Tuple[str, int, float], List[float]] = defaultdict(list)
    f1s: Dict[Tuple[str, int, float], List[float]] = defaultdict(list)
    fails: Dict[Tuple[str, int, float], List[float]] = defaultdict(list)
    meta: Dict[Tuple[str, int], Dict[str, object]] = {}
    seeds: set = set()

    for path in paths:
        seed = re.search(r"seed(\d+)", Path(path).stem)
        seeds.add(seed.group(1) if seed else path)
        for r in csv.DictReader(open(path, encoding="utf-8")):
            if r.get("feasible", "True") in ("False", "false", ""):
                continue
            key = (r["accounting"], int(r["symbol_budget"]), float(r["snr_db"]))
            acc[key].append(float(r["accuracy"]))
            f1s[key].append(float(r["macro_f1"]))
            fails[key].append(float(r["decode_failure_rate"]))
            meta[(r["accounting"], int(r["symbol_budget"]))] = {
                "resolution": r["resolution"], "quality": r["quality"],
                "repetition": r["repetition"],
                "mean_source_bits": r["mean_source_bits"],
                "channel_symbols": r["channel_symbols"],
            }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    for (accounting, budget, snr) in sorted(acc):
        a = np.array(acc[(accounting, budget, snr)])
        f = np.array(f1s[(accounting, budget, snr)])
        d = np.array(fails[(accounting, budget, snr)])
        m = meta[(accounting, budget)]
        rows.append({
            "accounting": accounting, "symbol_budget": budget, "snr_db": snr,
            "n_seeds": a.size,
            "accuracy_mean": round(float(a.mean()), 6),
            "accuracy_sd": round(float(a.std(ddof=1)), 6) if a.size > 1 else "",
            "macro_f1_mean": round(float(f.mean()), 6),
            "macro_f1_sd": round(float(f.std(ddof=1)), 6) if f.size > 1 else "",
            "decode_failure_mean": round(float(d.mean()), 4),
            "resolution": m["resolution"], "quality": m["quality"],
            "repetition": m["repetition"],
            "mean_source_bits": m["mean_source_bits"],
            "actual_channel_symbols": m["channel_symbols"],
        })

    with (out_dir / "e2_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ── markdown digest ──────────────────────────────────────────────────────
    md = ["# E2 — conventional digital image baseline", "",
          f"Seeds: {len(seeds)} | source: `{args.sweep_dir}`", "",
          "Resource matching is on channel symbols per image.",
          "`scan` charges only the entropy-coded JPEG data and assumes the receiver holds",
          "the tables; `full` charges the complete self-contained file. The two bracket",
          "what conventional delivery costs, so neither an optimistic nor a pessimistic",
          "reading of the header overhead can be mistaken for the result.", ""]

    for accounting in ("scan", "full"):
        sub = [r for r in rows if r["accounting"] == accounting]
        if not sub:
            continue
        md += [f"## Accounting: {accounting}", "",
               "| N_sym budget | config | source bits | SNR 5 dB | SNR 10 dB | SNR 20 dB | decode-fail @10 dB |",
               "|---|---|---|---|---|---|---|"]
        for budget in sorted({r["symbol_budget"] for r in sub}):
            def at(snr: float, field: str = "accuracy_mean"):
                hit = [r for r in sub if r["symbol_budget"] == budget and r["snr_db"] == snr]
                return hit[0][field] if hit else None

            def cell(snr: float):
                mean = at(snr)
                if mean is None:
                    return "--"
                sd = at(snr, "accuracy_sd")
                return f"{mean:.4f} ± {sd:.4f}" if isinstance(sd, float) else f"{mean:.4f}"

            m = meta[(accounting, budget)]
            fail10 = at(10.0, "decode_failure_mean")
            fail_cell = f"{fail10:.1%}" if isinstance(fail10, float) else "--"
            md.append(
                f"| {budget} | {m['resolution']}x{m['resolution']} q{m['quality']} "
                f"rho={m['repetition']} | {m['mean_source_bits']} | {cell(5.0)} | "
                f"{cell(10.0)} | {cell(20.0)} | {fail_cell} |"
            )
        md.append("")

    ref = SEMANTIC_REFERENCE
    md += ["## Semantic reference on the same axis", "",
           f"**{ref['name']}** at **{ref['channel_symbols']} channel symbols**:", "",
           "| SNR | accuracy |", "|---|---|"]
    for snr in sorted(ref["accuracy"]):
        md.append(f"| {snr:.0f} dB | {ref['accuracy'][snr]:.4f} |")
    md += ["", "Read the crossover off the tables above: the budget at which the conventional",
           "pipeline first matches this accuracy is the point where sending a compressed",
           "image becomes as good as sending semantic tokens.", ""]

    (out_dir / "e2_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {out_dir / 'e2_summary.csv'}")
    print(f"Wrote {out_dir / 'e2_summary.md'}")


if __name__ == "__main__":
    main()
