#!/usr/bin/env python
"""
data/prepare_data.py

Row-level data preparation & dual-dataset merger for MILAgeScore.
Supports three ways to run:
  1. Interactive GUI (no arguments or --gui):
       python data/prepare_data.py
  2. Dual-dataset merge CLI (latent+morphology CSV + optional fluorescence CSV):
       python data/prepare_data.py --merge --mode train \
         --latent-features data/raw/latent_and_size/full_dset.csv \
         --latent-labels   data/raw/latent_and_size/full_dset_labels.csv \
         --fluor-features  data/raw/fluorescence/MSC_221_222_passage_features_z_scored.csv \
         --out             data/processed_reduced
  3. Legacy config.yaml CLI (100% backward compatible):
       python data/prepare_data.py --config config/config.yaml

No fitted scaling happens here: scaling / block weighting belong to the runtime
pipeline so fitted statistics only ever see the training split.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import queue
import re
import shlex
import sys
import threading
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore")

REQUIRED_LABEL_COLS = ["well_name", "cell_line", "roi", "treatment", "passage", "repeat"]

DEFAULT_BLOCKLIST = {
    "unnamed: 0", "unnamed:0", "index", "level_0",
    "roi", "cell_id", "id", "object_id", "well_id",
    "passage", "cell_line", "line", "s", "repeat", "dose", "label",
    "rank", "orig_idx", "numneighbours",
}

# Morphology / size columns already provided by the latent+size dataset (dropped from fluorescence CSV)
DEFAULT_FLUOR_MORPH_EXCLUDE = [
    "Area", "Eccentricity", "Circularity", "Solidity", "Perimeter",
    "MaxFeretDiameter", "MinFeretDiameter", "Equivalent Diameter",
    "MinAxisLength", "MaxAxisLength", "AspectRatio", "Extent",
]

# Metadata columns commonly present inside fluorescence CSVs (never treated as features)
FLUOR_META_COLS = {
    "well", "well_name", "treatment", "repeat", "dose", "roi",
    "passage", "cell_line", "line", "rank", "filename", "sample", "orig_idx",
}

DEFAULT_LATENT_REGEX = r"(?P<line>\d{3})_P(?P<passage>\d{1,2}).*?(?P<well>R\d+-C\d+)_(?:cell)?(?P<cell>\d+)"
DEFAULT_FLUOR_REGEX = r"(?P<line>\d{3})_P(?P<passage>\d{1,2}).*?(?P<well>R\d+-C\d+)"
LINE_TO_CELL_LINE = {"221": "1", "222": "2"}


# ── Shared regex & key parsing ─────────────────────────────────────────────────
def compile_rx(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


def _norm_well(well_str: str) -> str:
    m = re.search(r"R(\d+)-C(\d+)", str(well_str), re.IGNORECASE)
    return f"R{int(m.group(1)):02d}-C{int(m.group(2)):02d}" if m else str(well_str).strip().upper()


def parse_latent_name(name: str, rx: re.Pattern) -> dict:
    """Parse (line, passage, well, roi) from a latent-dataset filename."""
    m = rx.search(str(name))
    if not m:
        return {"matched": False, "error": "No regex match"}
    gd = m.groupdict()
    try:
        line = int(gd["line"]) if gd.get("line") is not None else None
        passage = int(gd["passage"]) if gd.get("passage") is not None else None
        well = _norm_well(gd["well"]) if gd.get("well") is not None else None
        roi = int(gd["cell"]) if gd.get("cell") is not None else (int(gd["roi"]) if gd.get("roi") is not None else None)
    except (ValueError, TypeError) as exc:
        return {"matched": False, "error": f"Non-integer capture: {exc}"}
    if None in (line, passage, well, roi):
        return {"matched": False, "error": "Regex must capture (?P<line>), (?P<passage>), (?P<well>), (?P<cell> or ?P<roi>)"}
    return {"matched": True, "line": line, "passage": passage, "well": well, "roi": roi, "key": (line, passage, well, roi)}


def parse_fluor_row(well_str: str, roi_val, rx: re.Pattern) -> dict:
    """Parse (line, passage, well, roi) from a fluorescence CSV Well string + ROI value."""
    m = rx.search(str(well_str))
    if not m:
        return {"matched": False, "error": "No regex match on Well string"}
    gd = m.groupdict()
    try:
        line = int(gd["line"]) if gd.get("line") is not None else None
        passage = int(gd["passage"]) if gd.get("passage") is not None else None
        well = _norm_well(gd["well"]) if gd.get("well") is not None else None
        if gd.get("cell") is not None:
            roi = int(gd["cell"])
        elif gd.get("roi") is not None:
            roi = int(gd["roi"])
        else:
            roi = int(float(roi_val))
    except (ValueError, TypeError) as exc:
        return {"matched": False, "error": f"Non-integer capture/ROI: {exc}"}
    if None in (line, passage, well, roi):
        return {"matched": False, "error": "Regex must capture (?P<line>), (?P<passage>), (?P<well>)"}
    return {"matched": True, "line": line, "passage": passage, "well": well, "roi": roi, "key": (line, passage, well, roi)}


def _detect_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    low = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    return None


def _drop_unnamed_index(df: pd.DataFrame) -> pd.DataFrame:
    drop = [c for c in df.columns if c.lower().strip() in ("unnamed: 0", "unnamed:0", "")]
    return df.drop(columns=drop) if drop else df


# ── Dual-dataset matching, precompute inspection & merge ───────────────────────
def inspect_and_merge(
    latent_features_path: str,
    latent_labels_path: str,
    fluor_features_path: str | None = None,
    latent_regex: str = DEFAULT_LATENT_REGEX,
    fluor_regex: str = DEFAULT_FLUOR_REGEX,
    latent_name_col: str | None = None,
    fluor_well_col: str | None = None,
    fluor_roi_col: str | None = None,
    fluor_morph_exclude: list[str] | None = None,
    latent_substring: str = "latent",
    join_mode: str = "exact_roi",           # "exact_roi" | "within_well_rank"
    mode: str = "train",                    # "train" | "treatment"
    ref_processed_dir: str | None = None,
    min_passage: int | None = None,
    max_passage: int | None = None,
) -> dict:
    """
    Load latent+size dataset and optional fluorescence CSV, parse names via regex,
    join rows, run morphology alignment QC, and (in treatment mode) verify exact
    schema consistency against ref_processed_dir.

    Returns a dict with:
      manual_df, latent_df, labels_df, manual_cols, latent_cols,
      morph_cols_kept, fluor_cols_kept, fluor_cols_dropped_morph,
      report_text, report_data, errors, warnings.
    """
    errors, warns = [], []
    rx_lat = compile_rx(latent_regex)
    rx_flu = compile_rx(fluor_regex)
    morph_excl_set = {c.lower().strip() for c in (fluor_morph_exclude if fluor_morph_exclude is not None else DEFAULT_FLUOR_MORPH_EXCLUDE)}
    sub = latent_substring.lower().strip()

    lat_feat_df = _drop_unnamed_index(pd.read_csv(latent_features_path)).reset_index(drop=True)
    lat_lbl_df = _drop_unnamed_index(pd.read_csv(latent_labels_path)).reset_index(drop=True)
    if len(lat_feat_df) != len(lat_lbl_df):
        raise ValueError(f"Latent features ({len(lat_feat_df)}) and labels ({len(lat_lbl_df)}) row counts differ.")

    # Split latent_features into morphology+size vs latent embeddings
    latent_cols = [c for c in lat_feat_df.columns if sub in c.lower() and pd.api.types.is_numeric_dtype(lat_feat_df[c])]
    morph_cols_kept = [
        c for c in lat_feat_df.columns
        if sub not in c.lower() and c.lower().strip() not in DEFAULT_BLOCKLIST and pd.api.types.is_numeric_dtype(lat_feat_df[c])
    ]

    # Parse latent label filenames
    lat_col = latent_name_col or _detect_col(lat_lbl_df, ["filename", "imagename", "file", "name"])
    if not lat_col:
        raise ValueError(f"Cannot find filename column in latent labels CSV. Columns: {list(lat_lbl_df.columns)}")

    lat_parsed = [parse_latent_name(v, rx_lat) for v in lat_lbl_df[lat_col]]
    lat_ok = np.array([p["matched"] for p in lat_parsed], dtype=bool)
    lat_fail_sample = next((str(lat_lbl_df.loc[i, lat_col]) for i, ok in enumerate(lat_ok) if not ok), None)
    lat_keys = [p["key"] if p["matched"] else None for p in lat_parsed]
    lat_unique_keys = len(set(k for k in lat_keys if k is not None))
    lat_dups = int(lat_ok.sum()) - lat_unique_keys
    if lat_dups > 0:
        warns.append(f"Latent labels have {lat_dups} duplicate parsed keys.")
    if not lat_ok.all():
        warns.append(f"Latent regex failed on {(~lat_ok).sum()}/{len(lat_ok)} rows (e.g. '{lat_fail_sample}').")

    # Assemble base latent table with parsed keys
    lat_work = lat_lbl_df.copy()
    lat_work["_lat_idx"] = np.arange(len(lat_work))
    lat_work["_key"] = lat_keys
    lat_work["_line"] = [p["line"] if p["matched"] else np.nan for p in lat_parsed]
    lat_work["_passage"] = [p["passage"] if p["matched"] else np.nan for p in lat_parsed]
    lat_work["_well"] = [p["well"] if p["matched"] else None for p in lat_parsed]
    lat_work["_roi"] = [p["roi"] if p["matched"] else np.nan for p in lat_parsed]
    lat_work = lat_work[lat_ok].copy()
    lat_work["_line"] = lat_work["_line"].astype(int)
    lat_work["_passage"] = lat_work["_passage"].astype(int)
    lat_work["_roi"] = lat_work["_roi"].astype(int)

    # Optional passage filter (before/after merge — identical result, filter here keeps report crisp)
    n_before_passage = len(lat_work)
    if min_passage is not None:
        lat_work = lat_work[lat_work["_passage"] >= int(min_passage)]
    if max_passage is not None:
        lat_work = lat_work[lat_work["_passage"] <= int(max_passage)]
    lat_work = lat_work.reset_index(drop=True)

    fluor_cols_kept, fluor_cols_dropped_morph = [], []
    align_qc = None
    has_fluor = bool(fluor_features_path and str(fluor_features_path).strip() and str(fluor_features_path).lower() != "na")

    if has_fluor:
        flu_df = _drop_unnamed_index(pd.read_csv(fluor_features_path)).reset_index(drop=True)
        fw_col = fluor_well_col or _detect_col(flu_df, ["well", "well_name", "filename"])
        fr_col = fluor_roi_col or _detect_col(flu_df, ["roi", "cell", "cell_id"])
        if not fw_col:
            raise ValueError(f"Cannot find Well column in fluorescence CSV. Columns: {list(flu_df.columns)}")
        roi_series = flu_df[fr_col].tolist() if fr_col else [None] * len(flu_df)

        flu_parsed = [parse_fluor_row(w, r, rx_flu) for w, r in zip(flu_df[fw_col], roi_series)]
        flu_ok = np.array([p["matched"] for p in flu_parsed], dtype=bool)
        flu_fail_sample = next((f"{flu_df.loc[i, fw_col]} | ROI={roi_series[i]}" for i, ok in enumerate(flu_ok) if not ok), None)
        if not flu_ok.all():
            warns.append(f"Fluorescence regex failed on {(~flu_ok).sum()}/{len(flu_ok)} rows (e.g. '{flu_fail_sample}').")

        flu_work = flu_df[flu_ok].copy().reset_index(drop=True)
        flu_p_ok = [p for p in flu_parsed if p["matched"]]
        flu_work["_flu_idx"] = np.where(flu_ok)[0]
        flu_work["_key"] = [p["key"] for p in flu_p_ok]
        flu_work["_line"] = [p["line"] for p in flu_p_ok]
        flu_work["_passage"] = [p["passage"] for p in flu_p_ok]
        flu_work["_well"] = [p["well"] for p in flu_p_ok]
        flu_work["_roi"] = [p["roi"] for p in flu_p_ok]

        if min_passage is not None:
            flu_work = flu_work[flu_work["_passage"] >= int(min_passage)]
        if max_passage is not None:
            flu_work = flu_work[flu_work["_passage"] <= int(max_passage)]
        flu_work = flu_work.reset_index(drop=True)

        # Separate fluorescence features vs excluded morphology cols vs metadata cols
        for c in flu_df.columns:
            cl = c.lower().strip()
            if cl in FLUOR_META_COLS or cl in DEFAULT_BLOCKLIST:
                continue
            if cl in morph_excl_set:
                fluor_cols_dropped_morph.append(c)
            elif pd.api.types.is_numeric_dtype(flu_df[c]):
                fluor_cols_kept.append(c)

        # Build join key according to join_mode
        if join_mode == "within_well_rank":
            lat_work = lat_work.sort_values(["_line", "_passage", "_well", "_roi"]).reset_index(drop=True)
            lat_work["_rank"] = lat_work.groupby(["_line", "_passage", "_well"]).cumcount() + 1
            lat_work["_join_key"] = list(zip(lat_work["_line"], lat_work["_passage"], lat_work["_well"], lat_work["_rank"]))

            flu_work = flu_work.sort_values(["_line", "_passage", "_well", "_roi"]).reset_index(drop=True)
            flu_work["_rank"] = flu_work.groupby(["_line", "_passage", "_well"]).cumcount() + 1
            flu_work["_join_key"] = list(zip(flu_work["_line"], flu_work["_passage"], flu_work["_well"], flu_work["_rank"]))
        else:
            lat_work["_join_key"] = lat_work["_key"]
            flu_work["_join_key"] = flu_work["_key"]

        lat_set, flu_set = set(lat_work["_join_key"]), set(flu_work["_join_key"])
        n_lat_only = len(lat_set - flu_set)
        n_flu_only = len(flu_set - lat_set)

        # Drop duplicate join keys defensively (keep first)
        lat_dedup = lat_work.drop_duplicates(subset=["_join_key"], keep="first")
        flu_dedup = flu_work.drop_duplicates(subset=["_join_key"], keep="first")

        merged = lat_dedup.merge(flu_dedup, on="_join_key", how="inner", suffixes=("_lat", "_flu"))
        if len(merged) == 0:
            errors.append("Zero rows matched between latent labels and fluorescence CSV! Check regexes and join mode.")

        # Alignment QC: compare shared morphology columns (Eccentricity, Area) between the two CSVs
        qc_metrics, bad_wells = {}, []
        lat_idx_m = merged["_lat_idx"].to_numpy(dtype=int)
        flu_idx_m = merged["_flu_idx"].to_numpy(dtype=int)
        if len(merged) > 5:
            for col in ("Eccentricity", "Area", "Circularity", "Perimeter"):
                c_lat = _detect_col(lat_feat_df, [col])
                c_flu = _detect_col(flu_df, [col])
                if c_lat and c_flu:
                    v_lat = lat_feat_df.iloc[lat_idx_m][c_lat].to_numpy(dtype=float)
                    v_flu = flu_df.iloc[flu_idx_m][c_flu].to_numpy(dtype=float)
                    ok = np.isfinite(v_lat) & np.isfinite(v_flu)
                    if ok.sum() > 5:
                        r_pear = float(np.corrcoef(v_lat[ok], v_flu[ok])[0, 1])
                        r_spear = float(pd.Series(v_lat[ok]).corr(pd.Series(v_flu[ok]), method="spearman"))
                        qc_metrics[col] = {"pearson_r": round(r_pear, 5), "spearman_rho": round(r_spear, 5)}

            # Per-well Eccentricity & Area Spearman check (catches ROI-shift per well!)
            c_lat_e, c_flu_e = _detect_col(lat_feat_df, ["Eccentricity"]), _detect_col(flu_df, ["Eccentricity"])
            c_lat_a, c_flu_a = _detect_col(lat_feat_df, ["Area"]), _detect_col(flu_df, ["Area"])
            if c_lat_e and c_flu_e:
                tmp_qc = pd.DataFrame({
                    "line": merged["_line_lat"].values,
                    "passage": merged["_passage_lat"].values,
                    "well": merged["_well_lat"].values,
                    "e_lat": lat_feat_df.iloc[lat_idx_m][c_lat_e].to_numpy(dtype=float),
                    "e_flu": flu_df.iloc[flu_idx_m][c_flu_e].to_numpy(dtype=float),
                    "a_lat": lat_feat_df.iloc[lat_idx_m][c_lat_a].to_numpy(dtype=float) if c_lat_a else np.nan,
                    "a_flu": flu_df.iloc[flu_idx_m][c_flu_a].to_numpy(dtype=float) if c_flu_a else np.nan,
                })
                for (ln, ps, wl), g in tmp_qc.groupby(["line", "passage", "well"]):
                    if len(g) < 10:
                        continue
                    recc = float(g["e_lat"].corr(g["e_flu"]))
                    rhoa = float(g["a_lat"].corr(g["a_flu"], method="spearman")) if c_lat_a and c_flu_a else np.nan
                    if np.isfinite(recc) and recc < 0.95:
                        bad_wells.append((f"{ln}_P{ps}_{wl}", len(g), round(recc, 4), round(rhoa, 4)))
                if bad_wells:
                    warns.append(
                        f"ROI-SHIFT ALERT: {len(bad_wells)} well(s) have Eccentricity r < 0.95 "
                        f"(worst: {bad_wells[0]}). Try switching Join mode to 'within_well_rank'!"
                    )

        align_qc = {
            "join_mode": join_mode,
            "n_latent_valid": len(lat_work),
            "n_fluor_valid": len(flu_work),
            "n_matched": len(merged),
            "n_latent_only": n_lat_only,
            "n_fluor_only": n_flu_only,
            "shared_morph_corr": qc_metrics,
            "bad_wells_lt_095": bad_wells,
        }

        # Build aligned manual_df, latent_df, labels_df
        morph_part = lat_feat_df.iloc[lat_idx_m][morph_cols_kept].reset_index(drop=True)
        fluor_part = flu_df.iloc[flu_idx_m][fluor_cols_kept].reset_index(drop=True)
        manual_df = pd.concat([morph_part, fluor_part], axis=1)
        latent_df = lat_feat_df.iloc[lat_idx_m][latent_cols].reset_index(drop=True)

        # Build standardised labels_df (combining fluorescence metadata + latent identifiers)
        lbl_out = pd.DataFrame(index=range(len(merged)))
        flu_sub = flu_df.iloc[flu_idx_m].reset_index(drop=True)
        lat_sub = lat_lbl_df.iloc[lat_idx_m].reset_index(drop=True)

        lbl_out["well_name"] = flu_sub[fw_col].astype(str).str.strip()
        lbl_out["line"] = merged["_line_lat"].astype(int).values
        cl_col_flu = _detect_col(flu_sub, ["cell_line"])
        if cl_col_flu:
            lbl_out["cell_line"] = flu_sub[cl_col_flu].astype(float).astype(int).astype(str).str.strip()
        else:
            lbl_out["cell_line"] = [LINE_TO_CELL_LINE.get(str(x), str(x)) for x in lbl_out["line"]]
        lbl_out["passage"] = merged["_passage_lat"].astype(int).values
        lbl_out["roi"] = merged["_roi_lat"].astype(int).astype(str).values

        for dst, cands_flu, cands_lat, default_fn in [
            ("treatment", ["treatment"], ["treatment"], lambda: [f"P{p}_{l}" for p, l in zip(lbl_out["passage"], lbl_out["line"])]),
            ("repeat", ["repeat"], ["repeat"], lambda: ["1"] * len(lbl_out)),
            ("dose", ["dose"], ["dose"], lambda: [0] * len(lbl_out)),
        ]:
            cf = _detect_col(flu_sub, cands_flu)
            cl = _detect_col(lat_sub, cands_lat)
            if cf:
                lbl_out[dst] = flu_sub[cf].values
            elif cl:
                lbl_out[dst] = lat_sub[cl].values
            else:
                lbl_out[dst] = default_fn()

        lbl_out["filename"] = lat_sub[lat_col].astype(str).values
        for extra in ("orig_idx", "numneighbours"):
            ce = _detect_col(lat_sub, [extra])
            if ce:
                lbl_out[extra] = lat_sub[ce].values
    else:
        # Latent + morphology only (no fluorescence CSV)
        lat_idx_m = lat_work["_lat_idx"].to_numpy(dtype=int)
        manual_df = lat_feat_df.iloc[lat_idx_m][morph_cols_kept].reset_index(drop=True)
        latent_df = lat_feat_df.iloc[lat_idx_m][latent_cols].reset_index(drop=True)
        lat_sub = lat_lbl_df.iloc[lat_idx_m].reset_index(drop=True)

        lbl_out = pd.DataFrame(index=range(len(lat_work)))
        wn_col = _detect_col(lat_sub, ["well_name", "well"])
        if wn_col:
            lbl_out["well_name"] = lat_sub[wn_col].astype(str).str.strip()
        else:
            lbl_out["well_name"] = [f"DeHBSS_MSC_Plate_{l}_P{p} - {w}.tif" for l, p, w in zip(lat_work["_line"], lat_work["_passage"], lat_work["_well"])]
        lbl_out["line"] = lat_work["_line"].astype(int).values
        cl_col = _detect_col(lat_sub, ["cell_line"])
        if cl_col:
            lbl_out["cell_line"] = lat_sub[cl_col].astype(float).astype(int).astype(str).str.strip()
        else:
            lbl_out["cell_line"] = [LINE_TO_CELL_LINE.get(str(x), str(x)) for x in lbl_out["line"]]
        lbl_out["passage"] = lat_work["_passage"].astype(int).values
        lbl_out["roi"] = lat_work["_roi"].astype(int).astype(str).values

        for dst, cands, default_fn in [
            ("treatment", ["treatment"], lambda: [f"P{p}_{l}" for p, l in zip(lbl_out["passage"], lbl_out["line"])]),
            ("repeat", ["repeat"], lambda: ["1"] * len(lbl_out)),
            ("dose", ["dose"], lambda: [0] * len(lbl_out)),
        ]:
            c = _detect_col(lat_sub, cands)
            lbl_out[dst] = lat_sub[c].values if c else default_fn()
        lbl_out["filename"] = lat_sub[lat_col].astype(str).values
        for extra in ("orig_idx", "numneighbours"):
            ce = _detect_col(lat_sub, [extra])
            if ce:
                lbl_out[extra] = lat_sub[ce].values

    manual_cols = morph_cols_kept + fluor_cols_kept

    # Consistency check against Reference Train processed_dir (Treatment / NMN mode or whenever supplied)
    schema_check = None
    if ref_processed_dir and str(ref_processed_dir).strip():
        ref_d = Path(ref_processed_dir)
        m_pkl, l_pkl = ref_d / "manual_cols.pkl", ref_d / "latent_cols.pkl"
        if not (m_pkl.exists() and l_pkl.exists()):
            errors.append(f"Reference train dir missing manual_cols.pkl / latent_cols.pkl: {ref_d}")
        else:
            with open(m_pkl, "rb") as f:
                ref_manual = pickle.load(f)
            with open(l_pkl, "rb") as f:
                ref_latent = pickle.load(f)
            miss_m = [c for c in ref_manual if c not in manual_df.columns]
            miss_l = [c for c in ref_latent if c not in latent_df.columns]
            extra_m = [c for c in manual_cols if c not in ref_manual]
            extra_l = [c for c in latent_cols if c not in ref_latent]
            if miss_m:
                errors.append(f"SCHEMA MISMATCH — missing {len(miss_m)} train manual col(s): {miss_m}")
            if miss_l:
                errors.append(f"SCHEMA MISMATCH — missing {len(miss_l)} train latent col(s): {miss_l}")
            if extra_m:
                warns.append(f"Dropping {len(extra_m)} extra manual col(s) not in train schema: {extra_m}")
            if extra_l:
                warns.append(f"Dropping {len(extra_l)} extra latent col(s) not in train schema: {extra_l}")
            if not miss_m and not miss_l:
                manual_cols = list(ref_manual)
                latent_cols = list(ref_latent)
                manual_df = manual_df[manual_cols].copy()
                latent_df = latent_df[latent_cols].copy()
            schema_check = {
                "ref_dir": str(ref_d),
                "ok": (len(miss_m) == 0 and len(miss_l) == 0),
                "ref_n_manual": len(ref_manual),
                "ref_n_latent": len(ref_latent),
                "missing_manual": miss_m,
                "missing_latent": miss_l,
                "extra_manual_dropped": extra_m,
                "extra_latent_dropped": extra_l,
            }

    # Build human-readable precompute report
    lines = []
    lines.append("=" * 78)
    lines.append(f"PRECOMPUTE REPORT  |  mode={mode.upper()}  |  join={join_mode}")
    lines.append("=" * 78)
    lines.append(f"Latent features : {latent_features_path}  ({len(lat_feat_df):,} rows)")
    lines.append(f"Latent labels   : {latent_labels_path}  ({lat_ok.sum():,}/{len(lat_ok):,} regex matched)")
    if min_passage is not None or max_passage is not None:
        lines.append(f"Passage filter  : [{min_passage or '-inf'}, {max_passage or '+inf'}]  ({n_before_passage:,} -> {len(lat_work):,} latent rows)")
    if has_fluor:
        lines.append(f"Fluorescence    : {fluor_features_path}  ({flu_ok.sum():,}/{len(flu_ok):,} regex matched)")
        lines.append(f"Matched rows    : {align_qc['n_matched']:,}  (latent-only: {align_qc['n_latent_only']:,}, fluor-only: {align_qc['n_fluor_only']:,})")
        if align_qc["shared_morph_corr"]:
            cstr = "  |  ".join(f"{k}: r={v['pearson_r']:.4f}, rho={v['spearman_rho']:.4f}" for k, v in align_qc["shared_morph_corr"].items())
            lines.append(f"Alignment QC    : {cstr}")
            if align_qc["bad_wells_lt_095"]:
                lines.append(f"  [WARN] {len(align_qc['bad_wells_lt_095'])} well(s) below r_ecc=0.95 (ROI-shift suspect): {align_qc['bad_wells_lt_095'][:5]}")
            else:
                lines.append("  [OK]   All wells pass Eccentricity alignment check (r_ecc >= 0.95).")
    else:
        lines.append("Fluorescence    : (none — morphology + latent only)")

    lines.append("")
    lines.append(f"LABEL COLUMNS ({len(lbl_out.columns)}): {list(lbl_out.columns)}")
    if len(lbl_out):
        lines.append(f"  cell_line : {sorted(lbl_out['cell_line'].astype(str).unique())}  (line: {sorted(lbl_out['line'].unique().tolist())})")
        lines.append(f"  passage   : {sorted(lbl_out['passage'].unique().tolist())}")
        lines.append(f"  repeat    : {sorted(lbl_out['repeat'].astype(str).unique())}  |  dose: {sorted(lbl_out['dose'].dropna().unique().tolist(), key=lambda v: (0, float(v)) if str(v).replace('.','',1).isdigit() else (1, str(v)))}")
        lines.append(f"  wells     : {lbl_out['well_name'].nunique()} unique  |  rows: {len(lbl_out):,}")
        if mode == "train" and lbl_out["cell_line"].nunique() > 1:
            per_line_p = {cl: sorted(g["passage"].unique().tolist()) for cl, g in lbl_out.groupby("cell_line")}
            lines.append("  passages/line: " + "  |  ".join(f"line {k}: P{min(v)}-P{max(v)} ({len(v)})" for k, v in sorted(per_line_p.items())))
            p_sets = [set(v) for v in per_line_p.values()]
            if len({frozenset(s) for s in p_sets}) > 1:
                shared = sorted(set.intersection(*p_sets))
                warns.append(
                    f"Passage ranges differ across cell lines ({per_line_p}). "
                    f"Shared range for aligned LOCO per-passage classes: P{min(shared)}-P{max(shared)} ({len(shared)} classes)."
                    if shared else "Cell lines share no common passages."
                )

    lines.append("")
    lines.append(f"FEATURE COLUMNS — TOTAL = {len(manual_cols) + len(latent_cols)} ({len(manual_cols)} manual + {len(latent_cols)} latent)")
    lines.append(f"  Morphology & Size from latent CSV ({len(morph_cols_kept)}): {morph_cols_kept}")
    if has_fluor:
        lines.append(f"  Fluorescence kept from fluor CSV  ({len(fluor_cols_kept)}): {fluor_cols_kept}")
        lines.append(f"  Morphology dropped from fluor CSV ({len(fluor_cols_dropped_morph)}): {fluor_cols_dropped_morph}")
    lines.append(f"  Latent embeddings                 ({len(latent_cols)}): {latent_cols}")

    if schema_check is not None:
        lines.append("")
        status = "MATCH OK" if schema_check["ok"] else "MISMATCH ERROR"
        lines.append(f"TRAIN SCHEMA CONSISTENCY CHECK [{status}]  ref={schema_check['ref_dir']}")
        lines.append(f"  Expected: {schema_check['ref_n_manual']} manual + {schema_check['ref_n_latent']} latent")
        if schema_check["missing_manual"] or schema_check["missing_latent"]:
            lines.append(f"  Missing manual: {schema_check['missing_manual']}  |  Missing latent: {schema_check['missing_latent']}")
        if schema_check["extra_manual_dropped"] or schema_check["extra_latent_dropped"]:
            lines.append(f"  Extra dropped : manual={schema_check['extra_manual_dropped']}, latent={schema_check['extra_latent_dropped']}")

    if warns:
        lines.append("\nWARNINGS:")
        for w in warns:
            lines.append(f"  [WARN] {w}")
    if errors:
        lines.append("\nERRORS:")
        for e in errors:
            lines.append(f"  [ERR]  {e}")
    lines.append("=" * 78)

    return {
        "manual_df": manual_df,
        "latent_df": latent_df,
        "labels_df": lbl_out,
        "manual_cols": manual_cols,
        "latent_cols": latent_cols,
        "morph_cols_kept": morph_cols_kept,
        "fluor_cols_kept": fluor_cols_kept,
        "fluor_cols_dropped_morph": fluor_cols_dropped_morph,
        "align_qc": align_qc,
        "schema_check": schema_check,
        "report_text": "\n".join(lines),
        "errors": errors,
        "warnings": warns,
    }


# ── Legacy config.yaml helpers (preserved for backward compatibility) ──────────
def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def resolve_preprocess_cfg(cfg: dict) -> dict:
    data = cfg["data"]
    pp = dict(data.get("preprocess") or {})

    def sect(name, defaults, legacy=None):
        s = dict(defaults)
        if legacy:
            s.update({k: v for k, v in legacy.items() if v is not None})
        s.update(pp.get(name) or {})
        return s

    out = {
        "nan_policy": str(pp.get("nan_policy", "drop")).lower(),
        "extra_blocklist": [str(c).lower().strip() for c in pp.get("extra_blocklist", [])],
        "save_feature_csv": bool(pp.get("save_feature_csv", False)),
        "variance_filter": sect("variance_filter", {"enabled": True, "threshold": 0.001, "blocks": ["manual"]}, {"threshold": data.get("variance_threshold")}),
        "correlation_filter": sect("correlation_filter", {"enabled": False, "threshold": 0.95, "blocks": ["manual"]}, {"enabled": data.get("correlation_filter"), "threshold": data.get("correlation_threshold")}),
        "latent_collapse": sect("latent_collapse", {"enabled": False, "threshold": 0.01}, {"threshold": data.get("latent_collapse_threshold")}),
    }
    if out["nan_policy"] not in {"drop", "error"}:
        raise ValueError(f"preprocess.nan_policy must be 'drop' or 'error'; got '{out['nan_policy']}'")
    for key in ("variance_filter", "correlation_filter"):
        bad = set(out[key]["blocks"]) - {"manual", "latent"}
        if bad:
            raise ValueError(f"preprocess.{key}.blocks has invalid entries: {bad}")
    return out


def _check_row_alignment(df_a, df_b, name_a, name_b):
    if len(df_a) != len(df_b):
        raise ValueError(f"Row count mismatch — {name_a}: {len(df_a)} rows, {name_b}: {len(df_b)} rows.")


def load_raw(cfg: dict):
    d = cfg["data"]
    features_path, manual_path, latent_path = d.get("features_path", "na"), d.get("manual_features_path", "na"), d.get("latent_embeddings_path", "na")
    sub = str(d.get("latent_substring", "latent")).lower()
    labels_df = pd.read_csv(d["labels_path"])
    if features_path not in (None, "na"):
        full_df = pd.read_csv(features_path)
        _check_row_alignment(full_df, labels_df, "features", "labels")
        latent_cols = [c for c in full_df.columns if sub in c.lower()]
        manual_cols = [c for c in full_df.columns if sub not in c.lower()]
        return full_df[manual_cols].reset_index(drop=True), full_df[latent_cols].reset_index(drop=True), labels_df.reset_index(drop=True)
    if manual_path not in (None, "na") and latent_path not in (None, "na"):
        manual_df, latent_df = pd.read_csv(manual_path).reset_index(drop=True), pd.read_csv(latent_path).reset_index(drop=True)
        _check_row_alignment(manual_df, labels_df, "manual features", "labels")
        _check_row_alignment(latent_df, labels_df, "latent features", "labels")
        return manual_df, latent_df, labels_df.reset_index(drop=True)
    raise ValueError("Invalid data config: set 'features_path' or both 'manual_features_path' and 'latent_embeddings_path'.")


def standardise_labels(labels_df: pd.DataFrame) -> pd.DataFrame:
    labels_df = labels_df.copy()
    labels_df.columns = [c.lower().strip() for c in labels_df.columns]
    if "well" in labels_df.columns and "well_name" not in labels_df.columns:
        labels_df = labels_df.rename(columns={"well": "well_name"})
    missing = [c for c in REQUIRED_LABEL_COLS if c not in labels_df.columns]
    if missing:
        raise ValueError(f"Required label columns missing after lowercasing: {missing}. Available: {labels_df.columns.tolist()}")
    n_null = labels_df[REQUIRED_LABEL_COLS].isna().sum()
    if n_null.any():
        raise ValueError(f"Null values in required label columns:\n{n_null[n_null > 0]}")
    labels_df["passage"] = labels_df["passage"].astype(int)
    for c in ("well_name", "roi", "treatment", "repeat"):
        labels_df[c] = labels_df[c].astype(str).str.strip()
    labels_df["cell_line"] = labels_df["cell_line"].astype(float).astype(int).astype(str).str.strip()
    return labels_df


def infer_line_config(labels_df: pd.DataFrame, override: dict | None = None) -> dict:
    lines_found = sorted(labels_df["cell_line"].unique())
    line_config = {}
    if override:
        for k, v in override.items():
            line_config[str(k)] = {"p_min": int(v["p_min"]), "p_senescent": int(v["p_senescent"])}
        missing = set(lines_found) - set(line_config)
        if missing:
            raise ValueError(f"data.line_config missing lines present in data: {sorted(missing)}")
    else:
        for line in lines_found:
            passages = labels_df.loc[labels_df["cell_line"] == line, "passage"]
            line_config[line] = {"p_min": int(passages.min()), "p_senescent": int(passages.max())}
    for line in lines_found:
        lc = line_config[line]
        if lc["p_senescent"] <= lc["p_min"]:
            raise ValueError(f"Line {line}: p_senescent ({lc['p_senescent']}) must exceed p_min ({lc['p_min']}).")
    return line_config


def compute_senescence_scores(labels_df: pd.DataFrame, line_config: dict) -> pd.Series:
    p_min = labels_df["cell_line"].map(lambda l: line_config[l]["p_min"]).astype(float)
    p_sen = labels_df["cell_line"].map(lambda l: line_config[l]["p_senescent"]).astype(float)
    return ((labels_df["passage"].astype(float) - p_min) / (p_sen - p_min)).astype(np.float32)


def identify_feature_columns(manual_df, latent_df, pp: dict):
    blocklist = DEFAULT_BLOCKLIST | set(pp["extra_blocklist"])

    def pick(df):
        keep, dropped_block, dropped_nonnum = [], [], []
        for c in df.columns:
            if c.lower().strip() in blocklist:
                dropped_block.append(c)
            elif not pd.api.types.is_numeric_dtype(df[c]):
                dropped_nonnum.append(c)
            else:
                keep.append(c)
        return keep, dropped_block, dropped_nonnum

    manual_cols, mb, mn = pick(manual_df)
    latent_cols, lb, ln = pick(latent_df)
    return manual_cols, latent_cols, {"blocklisted": mb + lb, "non_numeric": mn + ln}


def handle_nan_rows(manual_df, latent_df, labels_df, manual_cols, latent_cols, policy: str):
    manual_df, latent_df = manual_df.copy(), latent_df.copy()
    manual_df[manual_cols] = manual_df[manual_cols].replace([np.inf, -np.inf], np.nan)
    latent_df[latent_cols] = latent_df[latent_cols].replace([np.inf, -np.inf], np.nan)
    nan_mask = (manual_df[manual_cols].isna().any(axis=1) | latent_df[latent_cols].isna().any(axis=1)).values
    n_dropped = int(nan_mask.sum())
    if n_dropped > 0:
        if policy == "error":
            raise ValueError(f"{n_dropped} rows contain NaN/inf in selected features (nan_policy='error').")
        keep = ~nan_mask
        manual_df = manual_df[keep].reset_index(drop=True)
        latent_df = latent_df[keep].reset_index(drop=True)
        labels_df = labels_df[keep].reset_index(drop=True)
    return manual_df, latent_df, labels_df, n_dropped


def variance_filter(df, cols, threshold):
    var = df[cols].var(axis=0, ddof=0)
    keep = var[var > threshold].index.tolist()
    return keep, [c for c in cols if c not in keep]


def correlation_filter(df, cols, threshold):
    if len(cols) < 2:
        return list(cols), []
    corr = df[cols].corr().abs().values
    to_drop = set()
    for i in range(len(cols)):
        if i in to_drop:
            continue
        for j in range(i + 1, len(cols)):
            if j not in to_drop and corr[i, j] > threshold:
                to_drop.add(j)
    return [c for k, c in enumerate(cols) if k not in to_drop], [c for k, c in enumerate(cols) if k in to_drop]


def latent_collapse_screen(df, cols, threshold):
    var = df[cols].var(axis=0)
    active = var[var >= threshold].index.tolist()
    return active, [c for c in cols if c not in active]


def apply_filters(manual_df, latent_df, manual_cols, latent_cols, pp: dict):
    report = {}
    frames = {"manual": manual_df, "latent": latent_df}
    cols = {"manual": list(manual_cols), "latent": list(latent_cols)}
    vf = pp["variance_filter"]
    if vf["enabled"]:
        for b in vf["blocks"]:
            cols[b], report[f"variance_{b}"] = variance_filter(frames[b], cols[b], vf["threshold"])
    cf = pp["correlation_filter"]
    if cf["enabled"]:
        for b in cf["blocks"]:
            cols[b], report[f"correlation_{b}"] = correlation_filter(frames[b], cols[b], cf["threshold"])
    lc = pp["latent_collapse"]
    if lc["enabled"]:
        cols["latent"], report["latent_collapse"] = latent_collapse_screen(latent_df, cols["latent"], lc["threshold"])
    for b, df in frames.items():
        const = [c for c in cols[b] if df[c].var(ddof=0) == 0]
        if const:
            report[f"constant_retained_{b}"] = const
    return cols["manual"], cols["latent"], report


def build_dataset_summary(labels_df: pd.DataFrame, mode: str = "train") -> pd.DataFrame:
    records = []
    if mode == "treatment" and "dose" in labels_df.columns:
        for (line, passage, rep, dose), grp in labels_df.groupby(["cell_line", "passage", "repeat", "dose"]):
            n_wells = grp["well_name"].nunique()
            records.append({
                "cell_line": line, "passage": passage, "repeat": rep, "dose": dose,
                "n_cells": len(grp), "n_wells": n_wells,
                "cells_per_well_mean": round(len(grp) / max(n_wells, 1), 1),
            })
        return pd.DataFrame(records).sort_values(["cell_line", "passage", "repeat", "dose"]).reset_index(drop=True)
    for (line, passage), grp in labels_df.groupby(["cell_line", "passage"]):
        n_wells = grp["well_name"].nunique()
        records.append({
            "cell_line": line, "passage": passage,
            "s_mean": round(float(grp["s"].mean()), 4) if "s" in grp.columns else np.nan,
            "n_cells": len(grp), "n_wells": n_wells,
            "n_repeats": grp["repeat"].nunique(),
            "cells_per_well_mean": round(len(grp) / max(n_wells, 1), 1),
        })
    return pd.DataFrame(records).sort_values(["cell_line", "passage"]).reset_index(drop=True)


def save_processed(
    out_dir: str | Path,
    manual_df: pd.DataFrame,
    latent_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    manual_cols: list[str],
    latent_cols: list[str],
    summary: pd.DataFrame,
    report: dict,
    save_feature_csv: bool = False,
):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manual_array = manual_df[manual_cols].values.astype(np.float32)
    latent_array = latent_df[latent_cols].values.astype(np.float32)
    assert len(manual_array) == len(latent_array) == len(labels_df)

    np.save(out / "features_manual.npy", manual_array)
    np.save(out / "features_latent.npy", latent_array)
    if save_feature_csv:
        pd.DataFrame(manual_array, columns=manual_cols).to_csv(out / "features_manual.csv", index=False)
        pd.DataFrame(latent_array, columns=latent_cols).to_csv(out / "features_latent.csv", index=False)
        pd.concat([pd.DataFrame(manual_array, columns=manual_cols), pd.DataFrame(latent_array, columns=latent_cols)], axis=1).to_csv(out / "features_combined.csv", index=False)

    labels_df.to_csv(out / "labels.csv", index=False)
    summary.to_csv(out / "dataset_summary.csv", index=False)
    with open(out / "manual_cols.pkl", "wb") as f:
        pickle.dump(manual_cols, f)
    with open(out / "latent_cols.pkl", "wb") as f:
        pickle.dump(latent_cols, f)

    rep = dict(report)
    rep.update({"n_cells": int(len(labels_df)), "n_manual": len(manual_cols), "n_latent": len(latent_cols)})
    with open(out / "preprocess_report.json", "w") as f:
        json.dump(rep, f, indent=2, default=str)


# ── High-level runners (Merge mode & Legacy config mode) ───────────────────────
def run_merge_pipeline(
    latent_features_path: str,
    latent_labels_path: str,
    out_dir: str,
    fluor_features_path: str | None = None,
    mode: str = "train",
    ref_processed_dir: str | None = None,
    latent_regex: str = DEFAULT_LATENT_REGEX,
    fluor_regex: str = DEFAULT_FLUOR_REGEX,
    fluor_morph_exclude: list[str] | None = None,
    join_mode: str = "exact_roi",
    min_passage: int | None = None,
    max_passage: int | None = None,
    nan_policy: str = "drop",
    variance_enabled: bool = True,
    variance_threshold: float = 0.001,
    corr_enabled: bool = False,
    corr_threshold: float = 0.95,
    collapse_enabled: bool = False,
    collapse_threshold: float = 0.01,
    save_feature_csv: bool = False,
    log_fn=print,
) -> dict:
    res = inspect_and_merge(
        latent_features_path=latent_features_path,
        latent_labels_path=latent_labels_path,
        fluor_features_path=fluor_features_path,
        latent_regex=latent_regex,
        fluor_regex=fluor_regex,
        fluor_morph_exclude=fluor_morph_exclude,
        join_mode=join_mode,
        mode=mode,
        ref_processed_dir=ref_processed_dir,
        min_passage=min_passage,
        max_passage=max_passage,
    )
    log_fn(res["report_text"])
    if res["errors"]:
        raise ValueError("Cannot build dataset due to errors:\n  - " + "\n  - ".join(res["errors"]))

    manual_df, latent_df, labels_df = res["manual_df"], res["latent_df"], standardise_labels(res["labels_df"])
    manual_cols, latent_cols = list(res["manual_cols"]), list(res["latent_cols"])

    line_config = None
    if mode == "train":
        line_config = infer_line_config(labels_df)
        labels_df["s"] = compute_senescence_scores(labels_df, line_config)

    manual_df, latent_df, labels_df, n_nan = handle_nan_rows(manual_df, latent_df, labels_df, manual_cols, latent_cols, nan_policy)
    if n_nan:
        log_fn(f"Dropped {n_nan} rows containing NaN/inf in selected features.")

    f_report = {}
    if mode == "train":
        pp = {
            "variance_filter": {"enabled": variance_enabled, "threshold": variance_threshold, "blocks": ["manual"]},
            "correlation_filter": {"enabled": corr_enabled, "threshold": corr_threshold, "blocks": ["manual"]},
            "latent_collapse": {"enabled": collapse_enabled, "threshold": collapse_threshold},
        }
        manual_cols, latent_cols, f_report = apply_filters(manual_df, latent_df, manual_cols, latent_cols, pp)
        log_fn(f"Post-filter features: {len(manual_cols)} manual, {len(latent_cols)} latent")
    else:
        log_fn(f"Treatment mode: preserving exact train schema ({len(manual_cols)} manual, {len(latent_cols)} latent).")

    summary = build_dataset_summary(labels_df, mode=mode)
    report = {
        "mode": mode,
        "join_mode": join_mode,
        "latent_features_path": str(latent_features_path),
        "latent_labels_path": str(latent_labels_path),
        "fluor_features_path": str(fluor_features_path) if fluor_features_path else None,
        "ref_processed_dir": str(ref_processed_dir) if ref_processed_dir else None,
        "passage_range": [min_passage, max_passage],
        "morph_cols_kept": res["morph_cols_kept"],
        "fluor_cols_kept": res["fluor_cols_kept"],
        "fluor_cols_dropped_morph": res["fluor_cols_dropped_morph"],
        "align_qc": res["align_qc"],
        "schema_check": res["schema_check"],
        "nan_rows_dropped": n_nan,
        "filters": f_report,
        "line_config": line_config,
    }
    save_processed(out_dir, manual_df, latent_df, labels_df, manual_cols, latent_cols, summary, report, save_feature_csv=save_feature_csv)
    log_fn(f"\nDataset summary:\n{summary.to_string(index=False)}")
    log_fn(f"\nSaved processed dataset -> {Path(out_dir).resolve()}")
    log_fn(f"  features_manual.npy : ({len(labels_df)}, {len(manual_cols)})")
    log_fn(f"  features_latent.npy : ({len(labels_df)}, {len(latent_cols)})")
    log_fn(f"  labels.csv          : {len(labels_df)} rows, cols={list(labels_df.columns)}")
    return report


def run_config_pipeline(config_path: str):
    """Legacy --config pipeline (backward compatible with existing YAML configs)."""
    cfg = load_config(config_path)
    pp = resolve_preprocess_cfg(cfg)
    manual_df, latent_df, labels_df = load_raw(cfg)
    labels_df = standardise_labels(labels_df)
    line_config = infer_line_config(labels_df, cfg["data"].get("line_config"))
    labels_df["s"] = compute_senescence_scores(labels_df, line_config)
    manual_cols, latent_cols, id_report = identify_feature_columns(manual_df, latent_df, pp)
    manual_df, latent_df, labels_df, n_nan = handle_nan_rows(manual_df, latent_df, labels_df, manual_cols, latent_cols, pp["nan_policy"])
    manual_cols, latent_cols, f_report = apply_filters(manual_df, latent_df, manual_cols, latent_cols, pp)
    summary = build_dataset_summary(labels_df, mode="train")
    report = {"column_selection": id_report, "nan_rows_dropped": n_nan, "filters": f_report, "preprocess_config": pp, "line_config": line_config}
    save_processed(cfg["data"]["processed_dir"], manual_df, latent_df, labels_df, manual_cols, latent_cols, summary, report, save_feature_csv=pp["save_feature_csv"])
    print(f"\nDataset summary:\n{summary.to_string(index=False)}")
    print(f"\nSaved -> {cfg['data']['processed_dir']} ({len(labels_df)} cells, {len(manual_cols)} manual, {len(latent_cols)} latent)")


# ── Interactive Tkinter GUI (styled after build_multichannel_dataset_v2.py) ────
def launch_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext, ttk

    proj_root = Path(__file__).resolve().parents[1]
    raw_dir = proj_root / "data" / "raw"

    def _first_csv(folder: Path, hint: str = "") -> str:
        if not folder.exists():
            return ""
        files = sorted(folder.glob("*.csv"))
        for f in files:
            if hint and hint in f.name.lower():
                return str(f)
        return str(files[0]) if files else ""

    root = tk.Tk()
    root.title("MILAgeScore — Prepare & Merge Dataset")
    root.geometry("1120x840")
    root.minsize(960, 720)
    try:
        ttk.Style().theme_use("vista")
    except tk.TclError:
        pass

    # State variables
    mode_var = tk.StringVar(value="train")
    lat_feat_var = tk.StringVar(value=_first_csv(raw_dir / "latent_and_size", "full_dset.csv"))
    lat_lbl_var = tk.StringVar(value=_first_csv(raw_dir / "latent_and_size", "labels"))
    flu_feat_var = tk.StringVar(value=_first_csv(raw_dir / "fluorescence"))
    ref_dir_var = tk.StringVar(value=str(proj_root / "data" / "processed_reduced_p05_15"))
    out_dir_var = tk.StringVar(value=str(proj_root / "data" / "processed_reduced_p05_15"))

    lat_rx_var = tk.StringVar(value=DEFAULT_LATENT_REGEX)
    flu_rx_var = tk.StringVar(value=DEFAULT_FLUOR_REGEX)
    lat_sample_var = tk.StringVar(value="")
    flu_sample_var = tk.StringVar(value="")
    lat_rx_status = tk.StringVar(value="Load latent labels CSV or click Pull Sample.")
    flu_rx_status = tk.StringVar(value="Load fluorescence CSV or click Pull Sample.")
    join_mode_var = tk.StringVar(value="exact_roi")

    morph_excl_var = tk.StringVar(value=", ".join(DEFAULT_FLUOR_MORPH_EXCLUDE))
    min_p_var = tk.StringVar(value="5")
    max_p_var = tk.StringVar(value="15")
    var_en_var = tk.BooleanVar(value=True)
    var_thr_var = tk.StringVar(value="0.001")
    corr_en_var = tk.BooleanVar(value=False)
    corr_thr_var = tk.StringVar(value="0.95")
    coll_en_var = tk.BooleanVar(value=False)
    coll_thr_var = tk.StringVar(value="0.01")
    save_csv_var = tk.BooleanVar(value=False)
    cli_preview_var = tk.StringVar(value="")

    samples_cache = {"lat_path": "", "lat_vals": [], "lat_i": 0, "flu_path": "", "flu_vals": [], "flu_i": 0}
    log_q = queue.Queue()
    busy = [False]

    pad = ttk.Frame(root, padding=(12, 8))
    pad.pack(fill="both", expand=True)
    pad.columnconfigure(0, weight=1)
    pad.rowconfigure(3, weight=1)

    # ── 1. Mode & Input Files ──────────────────────────────────────────────────
    f1 = ttk.LabelFrame(pad, text="1. Mode & Input Datasets", padding=(10, 6))
    f1.grid(row=0, column=0, sticky="ew", pady=(0, 6))
    f1.columnconfigure(1, weight=1)

    mode_bar = ttk.Frame(f1)
    mode_bar.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 4))
    ttk.Label(mode_bar, text="Dataset mode:").pack(side="left")
    ttk.Radiobutton(mode_bar, text="Train (build schema + senescence s)", variable=mode_var, value="train").pack(side="left", padx=(8, 16))
    ttk.Radiobutton(mode_bar, text="Treatment / NMN (check schema against Train dir)", variable=mode_var, value="treatment").pack(side="left", padx=(0, 16))
    ttk.Button(mode_bar, text="Load Train Defaults", command=lambda: _apply_preset("train")).pack(side="right", padx=(6, 0))
    ttk.Button(mode_bar, text="Load NMN Defaults", command=lambda: _apply_preset("treatment")).pack(side="right")

    def _browse_file(var, title):
        init = str(Path(var.get()).parent) if var.get() and Path(var.get()).parent.exists() else str(proj_root / "data")
        p = filedialog.askopenfilename(parent=root, title=title, initialdir=init, filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if p:
            var.set(os.path.normpath(p))

    def _browse_dir(var, title):
        init = var.get() if var.get() and Path(var.get()).exists() else str(proj_root / "data")
        p = filedialog.askdirectory(parent=root, title=title, initialdir=init)
        if p:
            var.set(os.path.normpath(p))

    file_rows = [
        ("Latent + Size features CSV:", lat_feat_var, lambda: _browse_file(lat_feat_var, "Select Latent + Size Features CSV")),
        ("Latent + Size labels CSV:", lat_lbl_var, lambda: _browse_file(lat_lbl_var, "Select Latent + Size Labels CSV")),
        ("Fluorescence CSV (optional):", flu_feat_var, lambda: _browse_file(flu_feat_var, "Select Fluorescence Features CSV")),
        ("Reference Train processed_dir:", ref_dir_var, lambda: _browse_dir(ref_dir_var, "Select Reference Train processed_dir")),
        ("Output processed_dir:", out_dir_var, lambda: _browse_dir(out_dir_var, "Select Output Directory")),
    ]
    ref_widgets = []
    for r_idx, (label, var, cmd) in enumerate(file_rows, start=1):
        ttk.Label(f1, text=label).grid(row=r_idx, column=0, sticky="w", pady=2)
        ent = ttk.Entry(f1, textvariable=var, font=("Consolas", 9))
        ent.grid(row=r_idx, column=1, sticky="ew", padx=(6, 6), pady=2)
        btn = ttk.Button(f1, text="Browse...", width=10, command=cmd)
        btn.grid(row=r_idx, column=2, pady=2)
        if "Reference Train" in label:
            ref_widgets.extend([ent, btn])

    # ── 2. Dual Regex & Name-Matching Checker ──────────────────────────────────
    f2 = ttk.LabelFrame(pad, text="2. Dual-Dataset Regex & Join Key Checker", padding=(10, 6))
    f2.grid(row=1, column=0, sticky="ew", pady=(0, 6))
    f2.columnconfigure(1, weight=1)

    ttk.Label(f2, text="Latent filename regex:").grid(row=0, column=0, sticky="w", pady=2)
    lat_rx_box = ttk.Frame(f2); lat_rx_box.grid(row=0, column=1, sticky="ew", pady=2); lat_rx_box.columnconfigure(0, weight=1)
    ttk.Entry(lat_rx_box, textvariable=lat_rx_var, font=("Consolas", 9)).grid(row=0, column=0, sticky="ew", padx=(6, 6))
    ttk.Button(lat_rx_box, text="Reset", width=7, command=lambda: lat_rx_var.set(DEFAULT_LATENT_REGEX)).grid(row=0, column=1)

    ttk.Label(f2, text="Latent sample:").grid(row=1, column=0, sticky="w", pady=2)
    lat_smp_box = ttk.Frame(f2); lat_smp_box.grid(row=1, column=1, sticky="ew", pady=2); lat_smp_box.columnconfigure(0, weight=1)
    ttk.Entry(lat_smp_box, textvariable=lat_sample_var, font=("Consolas", 9)).grid(row=0, column=0, sticky="ew", padx=(6, 6))
    ttk.Button(lat_smp_box, text="Pull / Next", width=11, command=lambda: _pull_sample("lat", True)).grid(row=0, column=1)
    lat_st_lbl = tk.Label(f2, textvariable=lat_rx_status, anchor="w", font=("Consolas", 9))
    lat_st_lbl.grid(row=2, column=0, columnspan=2, sticky="ew", padx=(6, 0), pady=(0, 4))

    ttk.Label(f2, text="Fluorescence Well regex:").grid(row=3, column=0, sticky="w", pady=2)
    flu_rx_box = ttk.Frame(f2); flu_rx_box.grid(row=3, column=1, sticky="ew", pady=2); flu_rx_box.columnconfigure(0, weight=1)
    ttk.Entry(flu_rx_box, textvariable=flu_rx_var, font=("Consolas", 9)).grid(row=0, column=0, sticky="ew", padx=(6, 6))
    ttk.Button(flu_rx_box, text="Reset", width=7, command=lambda: flu_rx_var.set(DEFAULT_FLUOR_REGEX)).grid(row=0, column=1)

    ttk.Label(f2, text="Fluorescence sample:").grid(row=4, column=0, sticky="w", pady=2)
    flu_smp_box = ttk.Frame(f2); flu_smp_box.grid(row=4, column=1, sticky="ew", pady=2); flu_smp_box.columnconfigure(0, weight=1)
    ttk.Entry(flu_smp_box, textvariable=flu_sample_var, font=("Consolas", 9)).grid(row=0, column=0, sticky="ew", padx=(6, 6))
    ttk.Button(flu_smp_box, text="Pull / Next", width=11, command=lambda: _pull_sample("flu", True)).grid(row=0, column=1)
    flu_st_lbl = tk.Label(f2, textvariable=flu_rx_status, anchor="w", font=("Consolas", 9))
    flu_st_lbl.grid(row=5, column=0, columnspan=2, sticky="ew", padx=(6, 0), pady=(0, 2))

    # ── 3. Feature Rules & Preprocessing Switches ──────────────────────────────
    f3 = ttk.LabelFrame(pad, text="3. Feature Selection, Passage Range & Filters", padding=(10, 6))
    f3.grid(row=2, column=0, sticky="ew", pady=(0, 6))
    f3.columnconfigure(1, weight=1)

    ttk.Label(f3, text="Drop from Fluor CSV:").grid(row=0, column=0, sticky="w", pady=2)
    ttk.Entry(f3, textvariable=morph_excl_var, font=("Consolas", 9)).grid(row=0, column=1, sticky="ew", padx=(6, 0), pady=2)

    opt_row = ttk.Frame(f3)
    opt_row.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 0))
    ttk.Label(opt_row, text="Join mode:").pack(side="left")
    ttk.Combobox(opt_row, textvariable=join_mode_var, values=["exact_roi", "within_well_rank"], state="readonly", width=17).pack(side="left", padx=(4, 14))
    ttk.Label(opt_row, text="Passage min:").pack(side="left")
    pmin_ent = ttk.Entry(opt_row, textvariable=min_p_var, width=5); pmin_ent.pack(side="left", padx=(4, 8))
    ttk.Label(opt_row, text="max:").pack(side="left")
    pmax_ent = ttk.Entry(opt_row, textvariable=max_p_var, width=5); pmax_ent.pack(side="left", padx=(4, 14))
    vf_cb = ttk.Checkbutton(opt_row, text="Var >", variable=var_en_var); vf_cb.pack(side="left")
    vf_ent = ttk.Entry(opt_row, textvariable=var_thr_var, width=6); vf_ent.pack(side="left", padx=(2, 10))
    cf_cb = ttk.Checkbutton(opt_row, text="|r| <", variable=corr_en_var); cf_cb.pack(side="left")
    cf_ent = ttk.Entry(opt_row, textvariable=corr_thr_var, width=5); cf_ent.pack(side="left", padx=(2, 10))
    lc_cb = ttk.Checkbutton(opt_row, text="Collapse >", variable=coll_en_var); lc_cb.pack(side="left")
    lc_ent = ttk.Entry(opt_row, textvariable=coll_thr_var, width=5); lc_ent.pack(side="left", padx=(2, 10))
    ttk.Checkbutton(opt_row, text="Save CSV copies", variable=save_csv_var).pack(side="left")
    train_only_widgets = [pmin_ent, pmax_ent, vf_cb, vf_ent, cf_cb, cf_ent, lc_cb, lc_ent]

    # ── 4. Precompute Report & Log ─────────────────────────────────────────────
    f4 = ttk.LabelFrame(pad, text="4. Precompute Report & Execution Log", padding=(8, 6))
    f4.grid(row=3, column=0, sticky="nsew", pady=(0, 6))
    f4.columnconfigure(0, weight=1); f4.rowconfigure(0, weight=1)
    log_txt = scrolledtext.ScrolledText(f4, font=("Consolas", 9), wrap="none", height=16, state="disabled")
    log_txt.grid(row=0, column=0, sticky="nsew")
    log_txt.tag_configure("ok", foreground="#047857")
    log_txt.tag_configure("warn", foreground="#b45309")
    log_txt.tag_configure("err", foreground="#b00020")

    # ── 5. Action Bar + CLI Preview ────────────────────────────────────────────
    f5 = ttk.Frame(pad)
    f5.grid(row=4, column=0, sticky="ew")
    f5.columnconfigure(0, weight=1)

    cli_row = ttk.Frame(f5)
    cli_row.grid(row=0, column=0, sticky="ew", pady=(0, 6))
    cli_row.columnconfigure(1, weight=1)
    ttk.Label(cli_row, text="CLI:").grid(row=0, column=0, sticky="w")
    ttk.Entry(cli_row, textvariable=cli_preview_var, font=("Consolas", 8), state="readonly").grid(row=0, column=1, sticky="ew", padx=(4, 6))
    ttk.Button(cli_row, text="Copy CLI", width=10, command=lambda: (root.clipboard_clear(), root.clipboard_append(cli_preview_var.get()))).grid(row=0, column=2)

    btn_row = ttk.Frame(f5)
    btn_row.grid(row=1, column=0, sticky="ew")
    report_btn = ttk.Button(btn_row, text="Run Precompute Report", width=24)
    report_btn.pack(side="left", padx=(0, 8))
    build_btn = ttk.Button(btn_row, text="Build & Save Dataset", width=22)
    build_btn.pack(side="left", padx=(0, 8))
    ttk.Button(btn_row, text="Clear Log", width=10, command=lambda: _clear_log()).pack(side="left")
    status_lbl = ttk.Label(btn_row, text="Ready.", font=("Segoe UI", 9, "bold"))
    status_lbl.pack(side="right")

    # Helper functions
    def _clear_log():
        log_txt.configure(state="normal"); log_txt.delete("1.0", "end"); log_txt.configure(state="disabled")

    def _append_log(text: str):
        log_txt.configure(state="normal")
        for line in str(text).splitlines():
            tag = None
            if "[ERR]" in line or "MISMATCH" in line or "ERROR" in line:
                tag = "err"
            elif "[WARN]" in line or "ALERT" in line:
                tag = "warn"
            elif "[OK]" in line or "MATCH OK" in line or "Saved processed" in line:
                tag = "ok"
            log_txt.insert("end", line + "\n", tag)
        log_txt.see("end"); log_txt.configure(state="disabled")

    def _parse_int_opt(s):
        s = s.strip()
        return int(s) if s else None

    def _pull_sample(which: str, advance: bool = False):
        if which == "lat":
            p = lat_lbl_var.get().strip()
            if not p or not Path(p).is_file():
                return
            if samples_cache["lat_path"] != p or not samples_cache["lat_vals"]:
                df = pd.read_csv(p, nrows=50)
                col = _detect_col(df, ["filename", "imagename", "file", "name"])
                samples_cache["lat_path"] = p
                samples_cache["lat_vals"] = df[col].astype(str).tolist() if col else []
                samples_cache["lat_i"] = 0
            elif advance and samples_cache["lat_vals"]:
                samples_cache["lat_i"] = (samples_cache["lat_i"] + 1) % len(samples_cache["lat_vals"])
            if samples_cache["lat_vals"]:
                lat_sample_var.set(samples_cache["lat_vals"][samples_cache["lat_i"]])
        else:
            p = flu_feat_var.get().strip()
            if not p or not Path(p).is_file():
                flu_sample_var.set(""); return
            if samples_cache["flu_path"] != p or not samples_cache["flu_vals"]:
                df = pd.read_csv(p, nrows=50)
                wc = _detect_col(df, ["well", "well_name", "filename"])
                rc = _detect_col(df, ["roi", "cell", "cell_id"])
                samples_cache["flu_path"] = p
                samples_cache["flu_vals"] = (
                    [f"{w} | ROI={r}" for w, r in zip(df[wc], df[rc])] if (wc and rc)
                    else (df[wc].astype(str).tolist() if wc else [])
                )
                samples_cache["flu_i"] = 0
            elif advance and samples_cache["flu_vals"]:
                samples_cache["flu_i"] = (samples_cache["flu_i"] + 1) % len(samples_cache["flu_vals"])
            if samples_cache["flu_vals"]:
                flu_sample_var.set(samples_cache["flu_vals"][samples_cache["flu_i"]])

    def _eval_regexes(*_):
        try:
            rx = compile_rx(lat_rx_var.get())
            s = lat_sample_var.get().strip()
            if not s:
                lat_rx_status.set("Regex OK. Click 'Pull / Next' to test a latent filename."); lat_st_lbl.configure(fg="#4b5563")
            else:
                r = parse_latent_name(s, rx)
                if r["matched"]:
                    lat_rx_status.set(f"MATCH OK -> line={r['line']} | passage=P{r['passage']} | well={r['well']} | roi={r['roi']} | key={r['key']}")
                    lat_st_lbl.configure(fg="#047857")
                else:
                    lat_rx_status.set(f"NO MATCH: {r['error']}"); lat_st_lbl.configure(fg="#b00020")
        except re.error as exc:
            lat_rx_status.set(f"INVALID REGEX: {exc}"); lat_st_lbl.configure(fg="#b00020")

        try:
            rx = compile_rx(flu_rx_var.get())
            s = flu_sample_var.get().strip()
            if not flu_feat_var.get().strip():
                flu_rx_status.set("Optional: no fluorescence CSV selected."); flu_st_lbl.configure(fg="#4b5563")
            elif not s:
                flu_rx_status.set("Regex OK. Click 'Pull / Next' to test a fluorescence Well row."); flu_st_lbl.configure(fg="#4b5563")
            else:
                parts = s.split("| ROI=")
                w_str, r_val = parts[0].strip(), (parts[1].strip() if len(parts) > 1 else "1")
                r = parse_fluor_row(w_str, r_val, rx)
                if r["matched"]:
                    flu_rx_status.set(f"MATCH OK -> line={r['line']} | passage=P{r['passage']} | well={r['well']} | roi={r['roi']} | key={r['key']}")
                    flu_st_lbl.configure(fg="#047857")
                else:
                    flu_rx_status.set(f"NO MATCH: {r['error']}"); flu_st_lbl.configure(fg="#b00020")
        except re.error as exc:
            flu_rx_status.set(f"INVALID REGEX: {exc}"); flu_st_lbl.configure(fg="#b00020")
        _update_cli()

    def _update_mode_state(*_):
        is_treat = (mode_var.get() == "treatment")
        for w in ref_widgets:
            w.configure(state=("normal" if is_treat else "disabled"))
        for w in train_only_widgets:
            w.configure(state=("disabled" if is_treat else "normal"))
        _update_cli()

    def _apply_preset(target_mode: str):
        mode_var.set(target_mode)
        if target_mode == "train":
            lat_feat_var.set(_first_csv(raw_dir / "latent_and_size", "full_dset.csv"))
            lat_lbl_var.set(_first_csv(raw_dir / "latent_and_size", "labels"))
            flu_feat_var.set(_first_csv(raw_dir / "fluorescence"))
            out_dir_var.set(str(proj_root / "data" / "processed_reduced_p05_15"))
            min_p_var.set("5"); max_p_var.set("15"); join_mode_var.set("exact_roi")
        else:
            nmn_raw = proj_root / "data" / "nmn_treatment" / "raw"
            lat_feat_var.set(_first_csv(nmn_raw, "full_dset_nmn.csv"))
            lat_lbl_var.set(_first_csv(nmn_raw, "labels"))
            flu_nmn = _first_csv(nmn_raw, "z_scored") or _first_csv(nmn_raw, "fluor")
            flu_feat_var.set(flu_nmn)
            ref_dir_var.set(str(proj_root / "data" / "processed_reduced_p05_15"))
            out_dir_var.set(str(proj_root / "data" / "nmn_treatment" / "processed"))
            min_p_var.set(""); max_p_var.set("")
        _pull_sample("lat", False); _pull_sample("flu", False); _eval_regexes()

    def _gather_params() -> dict:
        is_treat = (mode_var.get() == "treatment")
        excl = [x.strip() for x in morph_excl_var.get().split(",") if x.strip()]
        return {
            "latent_features_path": lat_feat_var.get().strip(),
            "latent_labels_path": lat_lbl_var.get().strip(),
            "fluor_features_path": flu_feat_var.get().strip() or None,
            "out_dir": out_dir_var.get().strip(),
            "mode": mode_var.get(),
            "ref_processed_dir": (ref_dir_var.get().strip() or None) if is_treat else None,
            "latent_regex": lat_rx_var.get(),
            "fluor_regex": flu_rx_var.get(),
            "fluor_morph_exclude": excl,
            "join_mode": join_mode_var.get(),
            "min_passage": None if is_treat else _parse_int_opt(min_p_var.get()),
            "max_passage": None if is_treat else _parse_int_opt(max_p_var.get()),
            "variance_enabled": bool(var_en_var.get()),
            "variance_threshold": float(var_thr_var.get() or 0.001),
            "corr_enabled": bool(corr_en_var.get()),
            "corr_threshold": float(corr_thr_var.get() or 0.95),
            "collapse_enabled": bool(coll_en_var.get()),
            "collapse_threshold": float(coll_thr_var.get() or 0.01),
            "save_feature_csv": bool(save_csv_var.get()),
        }

    def _update_cli(*_):
        parts = ["python", "data/prepare_data.py", "--merge", "--mode", mode_var.get()]
        if lat_feat_var.get().strip():
            parts += ["--latent-features", lat_feat_var.get().strip()]
        if lat_lbl_var.get().strip():
            parts += ["--latent-labels", lat_lbl_var.get().strip()]
        if flu_feat_var.get().strip():
            parts += ["--fluor-features", flu_feat_var.get().strip()]
        if mode_var.get() == "treatment" and ref_dir_var.get().strip():
            parts += ["--ref-dir", ref_dir_var.get().strip()]
        if out_dir_var.get().strip():
            parts += ["--out", out_dir_var.get().strip()]
        if join_mode_var.get() != "exact_roi":
            parts += ["--join-mode", join_mode_var.get()]
        if mode_var.get() == "train":
            if min_p_var.get().strip():
                parts += ["--min-passage", min_p_var.get().strip()]
            if max_p_var.get().strip():
                parts += ["--max-passage", max_p_var.get().strip()]
        if save_csv_var.get():
            parts.append("--save-csv")
        cli_preview_var.set(" ".join(shlex.quote(p) for p in parts))

    def _run_bg(action: str):
        if busy[0]:
            return
        try:
            params = _gather_params()
        except ValueError as exc:
            messagebox.showerror("Invalid Parameter", str(exc), parent=root); return
        if not params["latent_features_path"] or not params["latent_labels_path"]:
            messagebox.showerror("Missing Inputs", "Select both Latent+Size features CSV and labels CSV.", parent=root); return
        if action == "build" and not params["out_dir"]:
            messagebox.showerror("Missing Output", "Select an output processed_dir.", parent=root); return

        busy[0] = True
        report_btn.configure(state="disabled"); build_btn.configure(state="disabled")
        status_lbl.configure(text=("Running precompute report..." if action == "report" else "Building dataset..."))
        _clear_log()

        def worker():
            try:
                if action == "report":
                    res = inspect_and_merge(
                        latent_features_path=params["latent_features_path"],
                        latent_labels_path=params["latent_labels_path"],
                        fluor_features_path=params["fluor_features_path"],
                        latent_regex=params["latent_regex"],
                        fluor_regex=params["fluor_regex"],
                        fluor_morph_exclude=params["fluor_morph_exclude"],
                        join_mode=params["join_mode"],
                        mode=params["mode"],
                        ref_processed_dir=params["ref_processed_dir"],
                        min_passage=params["min_passage"],
                        max_passage=params["max_passage"],
                    )
                    log_q.put(("log", res["report_text"]))
                    st = "Report complete (ERRORS found — fix before building)." if res["errors"] else "Report OK — ready to Build & Save."
                    log_q.put(("done", st))
                else:
                    run_merge_pipeline(**params, log_fn=lambda msg: log_q.put(("log", msg)))
                    log_q.put(("done", "Build complete."))
            except Exception as exc:
                log_q.put(("log", f"[ERR] {type(exc).__name__}: {exc}"))
                log_q.put(("done", f"Failed: {type(exc).__name__}"))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_q():
        try:
            while True:
                kind, payload = log_q.get_nowait()
                if kind == "log":
                    _append_log(payload)
                elif kind == "done":
                    busy[0] = False
                    report_btn.configure(state="normal"); build_btn.configure(state="normal")
                    status_lbl.configure(text=payload)
        except queue.Empty:
            pass
        root.after(100, _poll_q)

    report_btn.configure(command=lambda: _run_bg("report"))
    build_btn.configure(command=lambda: _run_bg("build"))

    for v in (lat_rx_var, flu_rx_var, lat_sample_var, flu_sample_var):
        v.trace_add("write", _eval_regexes)
    lat_lbl_var.trace_add("write", lambda *_: (_pull_sample("lat", False), _eval_regexes()))
    flu_feat_var.trace_add("write", lambda *_: (_pull_sample("flu", False), _eval_regexes()))
    for v in (lat_feat_var, ref_dir_var, out_dir_var, join_mode_var, min_p_var, max_p_var, save_csv_var):
        v.trace_add("write", _update_cli)
    mode_var.trace_add("write", _update_mode_state)

    _pull_sample("lat", False); _pull_sample("flu", False)
    _update_mode_state(); _eval_regexes()
    root.after(100, _poll_q)
    root.mainloop()


# ── CLI Entrypoint ─────────────────────────────────────────────────────────────
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Prepare & merge raw datasets for MILAgeScore (run with no args for GUI).")
    p.add_argument("--gui", action="store_true", help="Launch interactive Tkinter GUI")
    p.add_argument("--config", type=str, default=None, help="Legacy config.yaml path")
    p.add_argument("--merge", action="store_true", help="Run dual-dataset merge & prepare pipeline from CLI")
    p.add_argument("--mode", choices=["train", "treatment"], default="train")
    p.add_argument("--latent-features", type=str, default=None)
    p.add_argument("--latent-labels", type=str, default=None)
    p.add_argument("--fluor-features", type=str, default=None)
    p.add_argument("--ref-dir", type=str, default=None, help="Reference train processed_dir for schema check")
    p.add_argument("--out", type=str, default="data/processed")
    p.add_argument("--latent-regex", type=str, default=DEFAULT_LATENT_REGEX)
    p.add_argument("--fluor-regex", type=str, default=DEFAULT_FLUOR_REGEX)
    p.add_argument("--join-mode", choices=["exact_roi", "within_well_rank"], default="exact_roi")
    p.add_argument("--min-passage", type=int, default=None)
    p.add_argument("--max-passage", type=int, default=None)
    p.add_argument("--report-only", action="store_true", help="Print precompute report without writing files")
    p.add_argument("--save-csv", action="store_true", help="Also write CSV copies alongside .npy files")
    return p


if __name__ == "__main__":
    if len(sys.argv) == 1:
        launch_gui()
        sys.exit(0)
    args = build_argparser().parse_args()
    if args.gui:
        launch_gui()
    elif args.merge:
        if not args.latent_features or not args.latent_labels:
            sys.exit("Error: --merge requires --latent-features and --latent-labels.")
        if args.report_only:
            r = inspect_and_merge(
                latent_features_path=args.latent_features,
                latent_labels_path=args.latent_labels,
                fluor_features_path=args.fluor_features,
                latent_regex=args.latent_regex,
                fluor_regex=args.fluor_regex,
                join_mode=args.join_mode,
                mode=args.mode,
                ref_processed_dir=args.ref_dir,
                min_passage=args.min_passage,
                max_passage=args.max_passage,
            )
            print(r["report_text"])
            sys.exit(1 if r["errors"] else 0)
        run_merge_pipeline(
            latent_features_path=args.latent_features,
            latent_labels_path=args.latent_labels,
            fluor_features_path=args.fluor_features,
            out_dir=args.out,
            mode=args.mode,
            ref_processed_dir=args.ref_dir,
            latent_regex=args.latent_regex,
            fluor_regex=args.fluor_regex,
            join_mode=args.join_mode,
            min_passage=args.min_passage,
            max_passage=args.max_passage,
            save_feature_csv=args.save_csv,
        )
    elif args.config:
        run_config_pipeline(args.config)
    else:
        launch_gui()
