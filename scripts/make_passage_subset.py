#!/usr/bin/env python
"""
scripts/make_passage_subset.py - write a passage-restricted copy of data/processed.

Keeps cells with min_passage <= passage <= max_passage and recomputes the label
    s = (passage - p_min) / (p_max - p_min)
per cell line on the retained passages. With the default P4-P15 both lines share the
same 12 values of s, so one passage is one ordinal class and ranks are aligned between
lines (rank = passage - 4). Features are copied unscaled; scalers are fitted per run.

Usage (project root):
    python scripts/make_passage_subset.py                       # -> data/processed_p04_15/
    python scripts/make_passage_subset.py --max-passage 14 --out data/processed_p04_14
"""
import argparse, json, shutil
from pathlib import Path
import numpy as np, pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/processed")
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-passage", type=int, default=4)
    ap.add_argument("--max-passage", type=int, default=15)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    src = (root / a.src) if not Path(a.src).is_absolute() else Path(a.src)
    out = Path(a.out) if a.out else Path(f"data/processed_p{a.min_passage:02d}_{a.max_passage:02d}")
    out = (root / out) if not out.is_absolute() else out
    out.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(src / "labels.csv")
    keep = labels["passage"].between(a.min_passage, a.max_passage).to_numpy()
    sub = labels.loc[keep].reset_index(drop=True)
    lo = sub.groupby("cell_line")["passage"].transform("min"); hi = sub.groupby("cell_line")["passage"].transform("max")
    sub["s_full_range"] = sub["s"]                                   # label on the full passage range, kept for reference
    sub["s"] = ((sub["passage"] - lo) / (hi - lo)).astype(np.float32).round(8)
    sub.to_csv(out / "labels.csv", index=False)
    for f in ("features_manual.npy", "features_latent.npy"):
        x = np.load(src / f); assert len(x) == len(labels), f"{f} is not aligned with labels.csv"
        np.save(out / f, x[keep])
    for f in ("manual_cols.pkl", "latent_cols.pkl"):
        shutil.copy2(src / f, out / f)

    grid = sub.groupby(["cell_line", "passage"]).agg(s=("s", "first"), n_cells=("s", "size"), n_wells=("well_name", "nunique")).reset_index()
    grid.to_csv(out / "dataset_summary.csv", index=False)
    per_line = sub.groupby("cell_line")["s"].apply(lambda v: tuple(np.sort(v.unique()).round(6)))
    aligned = per_line.nunique() == 1
    json.dump({"source": str(src), "min_passage": a.min_passage, "max_passage": a.max_passage, "n_cells": int(keep.sum()),
               "n_cells_dropped": int((~keep).sum()), "n_classes": int(sub["s"].nunique()), "ranks_aligned_between_lines": bool(aligned)},
              open(out / "subset_report.json", "w"), indent=2)
    print(f"Wrote {out}: {keep.sum()} cells kept, {(~keep).sum()} dropped, {sub['s'].nunique()} classes, "
          f"{sub['well_name'].nunique()} wells, ranks aligned between lines: {aligned}")
    print(grid.pivot(index="passage", columns="cell_line", values="n_cells").T.to_string())


if __name__ == "__main__":
    main()
