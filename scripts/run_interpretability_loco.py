#!/usr/bin/env python
"""
scripts/run_interpretability_loco.py

Multi-seed LOCO interpretability & confounder audit for frozen arm5_geglu checkpoints.

Produces all compact CSV inputs for notebooks/geglu_interpretability_thesis_results.ipynb:
  Section 1 (Signed Integrated Gradients on differentiable E[passage]):
    - ig_feature_summary.csv          per (seed, ho, feature) |IG|, signed IG, late-early IG, sign, completeness
    - ig_passage_feature.csv          per (seed, ho, passage, feature) signed & |IG| in passage units
  Section 2 (Cell-level attention profiling & senescence phenotype):
    - attention_bag_summary.csv       per (seed, ho, passage) entropy, eff_frac, top10 mass, top25-bot25 p, split-half rho
    - attention_cell_drivers.csv      within-passage Spearman rho, Cohen's d (top10 vs bot10), attention-logit IG
    - attention_cell_stability.csv    cross-seed cell-level attention Spearman rho per (ho, passage)
  Section 3 (Conservative P8-P11 audit: technical confounders vs lifespan pacing):
    - well_confound_audit.csv         per (seed, ho, well) n_cells, row, col, pred_p, within-passage residuals
    - density_adjusted_trajectories.csv  raw vs density-adjusted trajectories vs chronological & lifespan-fraction clocks
    - session_confound_features.csv   feature-level session resid_r, density sensitivity, and P8/P11 signed IG
    - confound_summary.csv            bootstrap within-passage density CIs, row/col effects, clock-comparison MAEs
    - run_metadata.json               resolved runs, completeness check, baseline predictions

Usage (from repo root):
  python scripts/run_interpretability_loco.py --study-dir ablation/geglu_modality_loco --feature-set both
  python scripts/run_interpretability_loco.py --config-dir ablation/geglu_modality_loco/fs_manual_bs050_bpg0200_batch064
"""
from __future__ import annotations

import argparse, json, math, os, re, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import apply_scalers, load_processed, load_scalers
from src.model import build_model
from src.scoring import expected_rank_from_logits_diff, score_from_logits, scoring_mode_from_model
from src.utils import filter_features, get_device, resolve_block_weights, resolve_model_dims

SHAPE_COLS = {"Area", "Perimeter", "Eccentricity", "Circularity", "MinAxisLength", "MaxAxisLength", "AspectRatio", "Extent"}


def block_of(feat: str) -> str:
    if feat.startswith("latent"): return "latent"
    if feat in SHAPE_COLS:        return "shape"
    if feat.startswith("ratio"):  return "ratio"
    if feat.startswith(("mean", "rawIntDen")): return "intensity"
    return "texture-distribution"


def resolve_path(path_str: str | None, fallback_roots: list[Path]) -> Path | None:
    if not path_str:
        return None
    p = Path(str(path_str))
    if p.exists():
        return p
    for root in fallback_roots:
        cand = root / p.name
        if cand.exists():
            return cand
        cand2 = root / "data" / p.name
        if cand2.exists():
            return cand2
    return None


def discover_runs(study_dir: Path | None, config_dir: Path | None, feature_set: str) -> list[tuple[int, int, Path]]:
    """Return sorted list of (seed, held_out_line, run_dir) containing a *_best.pt checkpoint."""
    if config_dir is not None:
        base = config_dir
    else:
        assert study_dir is not None
        cands = sorted([p for p in study_dir.iterdir() if p.is_dir() and p.name.startswith(f"fs_{feature_set}_")])
        if not cands:
            cands = [study_dir]
        base = cands[0]

    found = []
    for ckpt in sorted(base.rglob("*_best.pt")):
        run_dir = ckpt.parent.parent
        m_seed = re.search(r"seed(\d+)", str(run_dir))
        m_ho = re.search(r"ho(\d+)", str(run_dir))
        if m_seed and m_ho:
            found.append((int(m_seed.group(1)), int(m_ho.group(1)), run_dir))
    found.sort(key=lambda t: (t[1], t[0]))
    if not found:
        raise FileNotFoundError(f"No seed*/ho*/checkpoints/*_best.pt checkpoints found under {base}")
    return found


def sample_well_capped_bag(rng: np.random.Generator, well_idx_map: dict, cells_per_bag: int, max_well_fraction: float) -> np.ndarray:
    max_per_well = max(1, int(math.ceil(max_well_fraction * cells_per_bag)))
    parts = [w_idx[rng.choice(len(w_idx), size=min(len(w_idx), max_per_well), replace=False)] for w_idx in well_idx_map.values()]
    pool = np.concatenate(parts)
    replace = len(pool) < cells_per_bag
    return pool[rng.choice(len(pool), size=cells_per_bag, replace=replace)]


def load_run_bundle(run_dir: Path, device_override: str | None = None) -> dict:
    """Load checkpoint, model, exact run-specific training scalers, and scaled features."""
    ckpt_path = sorted((run_dir / "checkpoints").glob("*_best.pt"))[0]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg, encoder = ckpt["cfg"], ckpt["encoder"]
    device = torch.device(device_override) if device_override else get_device(cfg)

    pdir = resolve_path(cfg["data"]["processed_dir"], [PROJECT_ROOT, run_dir])
    if pdir is None:
        raise FileNotFoundError(f"Could not locate processed_dir '{cfg['data']['processed_dir']}' for {run_dir}")

    fset = cfg["data"].get("feature_set", "both").lower()
    finc_raw = cfg["data"].get("feature_include")
    finc_path = resolve_path(finc_raw, [PROJECT_ROOT, run_dir.parent.parent.parent / "_feature_includes"]) if finc_raw else None
    finc = str(finc_path) if finc_path else None

    fm, fl, labels, mcols, lcols = load_processed(str(pdir))
    if fset == "manual":
        fl, lcols = np.zeros((len(fl), 0), dtype=fl.dtype), []
    elif fset == "latent":
        fm, mcols = np.zeros((len(fm), 0), dtype=fm.dtype), []
    fm, fl, mcols, lcols = filter_features(fm, fl, mcols, lcols, finc)

    # Prefer local run_dir/logs/scalers so moving folders across machines never breaks scaler parity
    scaler_dir = run_dir / "logs" / "scalers"
    if not scaler_dir.exists():
        alt = Path(cfg["outputs"]["log_dir"]) / "scalers"
        scaler_dir = alt if alt.exists() else None
    sm, sl = load_scalers(str(pdir), scaler_dir=scaler_dir)
    fm_s, fl_s = apply_scalers(fm, fl, sm, sl)

    in_features, n_manual, n_latent = resolve_model_dims(str(pdir), fset, finc)
    w_manual, w_latent = resolve_block_weights(n_manual, n_latent, cfg)
    feats_model = np.concatenate([fm_s * w_manual, fl_s * w_latent], axis=1).astype(np.float32)
    feats_z = np.concatenate([fm_s, fl_s], axis=1).astype(np.float32)
    feat_cols = list(mcols) + list(lcols)

    model = build_model(cfg, in_features=in_features, num_classes=encoder.num_classes)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    labels = labels.reset_index(drop=True)
    p_min, p_max = float(labels["passage"].min()), float(labels["passage"].max())
    return {
        "ckpt_path": ckpt_path, "cfg": cfg, "encoder": encoder, "device": device,
        "model": model, "mode": scoring_mode_from_model(model), "labels": labels,
        "feats_model": feats_model, "feats_z": feats_z, "feat_cols": feat_cols,
        "w_manual": w_manual, "w_latent": w_latent, "p_min": p_min, "p_max": p_max,
        "pdir": pdir, "cells_per_bag": int(cfg["bags"]["cells_per_bag"]),
        "max_well_fraction": float(cfg["bags"]["max_well_fraction"]),
    }


def pred_passage_diff(model: torch.nn.Module, x: torch.Tensor, mode: str, p_min: float, p_max: float, num_classes: int) -> torch.Tensor:
    logits, _ = model(x)
    exp_rank = expected_rank_from_logits_diff(logits, mode=mode)
    return p_min + exp_rank * ((p_max - p_min) / (num_classes - 1))


def attention_logits_diff(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Pre-softmax gated attention logit e_i per cell: shape (B, N)."""
    z_in = model.feature_gate(x) if model.feature_gate is not None else x
    h = model.encoder(z_in)
    agg = model.aggregator
    if agg.pooling == "mean":
        return torch.zeros(x.shape[0], x.shape[1], device=x.device, dtype=x.dtype)
    gate = torch.tanh(agg.V(h)) * torch.sigmoid(agg.U(h))
    return agg.w(gate).squeeze(-1) / agg.temperature


def integrated_gradients_score_bag(
    model: torch.nn.Module, bag_np: np.ndarray, device: torch.device,
    mode: str, p_min: float, p_max: float, num_classes: int, n_steps: int = 50,
) -> tuple[np.ndarray, float, float, float]:
    """
    Midpoint Riemann Integrated Gradients w.r.t. differentiable continuous passage E[p].
    Baseline is the zero vector (training-line mean in z-scored input space).
    Returns: (ig_cell_feat [N, D], p_hat_bag, p_hat_base, completeness_err)
    """
    x_bag = torch.from_numpy(bag_np).to(device=device, dtype=torch.float32)       # (N, D)
    alphas = ((torch.arange(n_steps, device=device, dtype=torch.float32) + 0.5) / n_steps).view(n_steps, 1, 1)
    interp = (alphas * x_bag.unsqueeze(0)).detach().requires_grad_(True)          # (S, N, D)

    preds = pred_passage_diff(model, interp, mode, p_min, p_max, num_classes)     # (S,)
    preds.sum().backward()
    avg_grad = interp.grad.mean(dim=0)                                            # (N, D)
    ig = (x_bag * avg_grad).detach().cpu().numpy()                                # (N, D)

    with torch.no_grad():
        p_bag = float(pred_passage_diff(model, x_bag.unsqueeze(0), mode, p_min, p_max, num_classes).item())
        p_base = float(pred_passage_diff(model, torch.zeros_like(x_bag).unsqueeze(0), mode, p_min, p_max, num_classes).item())
    comp_err = abs(float(ig.sum()) - (p_bag - p_base))
    return ig, p_bag, p_base, comp_err


def integrated_gradients_attn_cells(
    model: torch.nn.Module, cells_np: np.ndarray, device: torch.device, n_steps: int = 32, batch_size: int = 512,
) -> np.ndarray:
    """Exact midpoint IG of each cell's pre-softmax attention logit e_i w.r.t. cell features (N_cells, D)."""
    n_cells, n_feat = cells_np.shape
    out = np.zeros((n_cells, n_feat), dtype=np.float32)
    alphas = ((torch.arange(n_steps, device=device, dtype=torch.float32) + 0.5) / n_steps)

    for start in range(0, n_cells, batch_size):
        chunk = torch.from_numpy(cells_np[start:start + batch_size]).to(device=device, dtype=torch.float32)  # (C, D)
        grad_sum = torch.zeros_like(chunk)
        for a in alphas:
            inp = (a * chunk).unsqueeze(0).detach().requires_grad_(True)            # (1, C, D)
            e = attention_logits_diff(model, inp)                                 # (1, C)
            e.sum().backward()
            grad_sum += inp.grad.squeeze(0).detach()
        out[start:start + len(chunk)] = (chunk * (grad_sum / n_steps)).cpu().numpy()
    return out


def compute_session_confounds(labels: pd.DataFrame, feats_raw_df: pd.DataFrame, n_perms: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Recompute cross-line quadratic residual correlation & within-passage density sensitivity per feature."""
    rng = np.random.default_rng(seed)
    scaler = StandardScaler()
    z_df = pd.DataFrame(scaler.fit_transform(feats_raw_df.to_numpy(dtype=np.float64)), columns=feats_raw_df.columns)
    full = pd.concat([labels[["cell_line", "passage", "well_name"]].reset_index(drop=True), z_df], axis=1)
    full["cell_line"] = pd.to_numeric(full["cell_line"], errors="coerce").astype(int)

    # Well cell counts (density proxy)
    well_n = full.groupby(["cell_line", "passage", "well_name"]).size().rename("n_cells").reset_index()
    well_med = full.groupby(["cell_line", "passage", "well_name"])[feats_raw_df.columns.tolist()].median().reset_index()
    well_med = well_med.merge(well_n, on=["cell_line", "passage", "well_name"])
    well_med["n_cells_c"] = well_med.groupby(["cell_line", "passage"])["n_cells"].transform(lambda s: s - s.mean())

    gmed = full.groupby(["cell_line", "passage"])[feats_raw_df.columns.tolist()].median().reset_index()
    common_p = sorted(set(gmed.loc[gmed["cell_line"] == 1, "passage"]) & set(gmed.loc[gmed["cell_line"] == 2, "passage"]))
    poly = PolynomialFeatures(degree=2)
    X_p = poly.fit_transform(np.array(common_p, dtype=float).reshape(-1, 1))

    rows = []
    for feat in feats_raw_df.columns:
        y1 = gmed[(gmed["cell_line"] == 1) & (gmed["passage"].isin(common_p))].sort_values("passage")[feat].to_numpy()
        y2 = gmed[(gmed["cell_line"] == 2) & (gmed["passage"].isin(common_p))].sort_values("passage")[feat].to_numpy()
        r1 = y1 - LinearRegression().fit(X_p, y1).predict(X_p)
        r2 = y2 - LinearRegression().fit(X_p, y2).predict(X_p)
        obs_r = float(pearsonr(r1, r2)[0]) if (np.std(r1) > 1e-12 and np.std(r2) > 1e-12) else 0.0
        obs_rho = float(spearmanr(r1, r2)[0]) if (np.std(r1) > 1e-12 and np.std(r2) > 1e-12) else 0.0
        # Vectorised permutation test
        r1_c = r1 - r1.mean()
        r2_c = r2 - r2.mean()
        denom = float(np.linalg.norm(r1_c) * np.linalg.norm(r2_c))
        if denom > 1e-12:
            perms = np.array([rng.permutation(r2_c) for _ in range(n_perms)])
            perm_r = (perms @ r1_c) / denom
            perm_p = float((np.abs(perm_r) >= abs(obs_r)).mean())
        else:
            perm_p = 1.0

        # Within-passage well-density correlation per line
        fc = well_med.groupby(["cell_line", "passage"])[feat].transform(lambda s: s - s.mean())
        dens_rhos = {}
        for ln in (1, 2):
            m = well_med["cell_line"] == ln
            x_d, y_f = well_med.loc[m, "n_cells_c"].to_numpy(), fc.loc[m].to_numpy()
            dens_rhos[ln] = float(spearmanr(x_d, y_f)[0]) if (np.std(x_d) > 1e-12 and np.std(y_f) > 1e-12) else 0.0

        rows.append({
            "feature": feat, "block": block_of(feat),
            "session_resid_r": obs_r, "session_resid_rho": obs_rho, "session_perm_p": perm_p,
            "trend_rho_L1": float(spearmanr(common_p, y1)[0]), "trend_rho_L2": float(spearmanr(common_p, y2)[0]),
            "density_rho_L1": dens_rhos[1], "density_rho_L2": dens_rhos[2],
            "density_rho_abs_mean": 0.5 * (abs(dens_rhos[1]) + abs(dens_rhos[2])),
        })
    return pd.DataFrame(rows)


def lifespan_clock_target(passage: np.ndarray, held_out_line: int, p_min: float, p_arrest_1: float, p_arrest_2: float) -> np.ndarray:
    """Expected passage on training line's clock under shared replicative-lifespan fraction."""
    if held_out_line == 2:
        # Trained on Line 1 (p_min..p_arrest_1), evaluated on Line 2 (p_min..p_arrest_2)
        frac = (passage - p_min) / (p_arrest_2 - p_min)
        return p_min + frac * (p_arrest_1 - p_min)
    # Trained on Line 2 (p_min..p_arrest_2), evaluated on Line 1 (p_min..p_arrest_1)
    frac = (passage - p_min) / (p_arrest_1 - p_min)
    return p_min + frac * (p_arrest_2 - p_min)


def main():
    ap = argparse.ArgumentParser(description="Run LOCO Signed IG, Cell Attention Profiling, and P8-P11 Confounder Audit.")
    ap.add_argument("--study-dir", type=Path, default=Path("ablation/geglu_modality_loco"))
    ap.add_argument("--config-dir", type=Path, default=None, help="Explicit config dir (overrides --study-dir/--feature-set)")
    ap.add_argument("--feature-set", type=str, default="both", help="Feature set prefix under study-dir (e.g. both, manual)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output folder for CSVs")
    ap.add_argument("--n-ig-bags", type=int, default=30, help="Held-out bags per passage for Signed IG")
    ap.add_argument("--n-ig-steps", type=int, default=50, help="Midpoint Riemann steps for Signed IG")
    ap.add_argument("--n-attn-bags", type=int, default=400, help="Held-out bags per passage for cell attention")
    ap.add_argument("--n-well-bags", type=int, default=30, help="Bags per individual well for density/plate audit")
    ap.add_argument("--device", type=str, default=None, help="Optional device override (cpu / cuda)")
    args = ap.parse_args()

    runs = discover_runs(args.study_dir, args.config_dir, args.feature_set)
    out_dir = args.out_dir or (
        (args.config_dir / "interpretability") if args.config_dir else (args.study_dir / f"interpretability_{args.feature_set}")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Discovered {len(runs)} runs -> writing outputs to {out_dir}")

    ig_feat_rows, ig_pass_rows = [], []
    attn_bag_rows, attn_drv_rows = [], []
    well_rows = []
    cell_rel_store: dict[tuple[int, int], dict[int, np.ndarray]] = {}   # (ho, passage) -> {seed: rel_attn_vec}
    run_meta = []
    first_bundle = None

    for seed, ho_line, run_dir in runs:
        print(f"\n── Run seed={seed}, held_out_line={ho_line} ({run_dir.name}) ──")
        b = load_run_bundle(run_dir, device_override=args.device)
        if first_bundle is None:
            first_bundle = b
        model, device, mode = b["model"], b["device"], b["mode"]
        labels, feats_m, feats_z, feat_cols = b["labels"], b["feats_model"], b["feats_z"], b["feat_cols"]
        p_min, p_max, K = b["p_min"], b["p_max"], b["encoder"].num_classes
        n_bag, max_wf = b["cells_per_bag"], b["max_well_fraction"]
        line_col = labels["cell_line"].astype(str).str.strip()
        ho_mask = (line_col == str(ho_line)).to_numpy()
        ho_df = labels.loc[ho_mask].copy()
        passages = sorted(ho_df["passage"].unique().tolist())

        # Accumulators across passages for Section 1 run-level summary
        all_bag_ig = []            # list of (n_bags, D)
        all_cell_x, all_cell_ig = [], []
        early_ig, late_ig = [], []
        comp_errs, p_bases = [], []

        for p in tqdm(passages, desc=f"  HO L{ho_line} s{seed} passages"):
            g = ho_df[ho_df["passage"] == p]
            g_idx = g.index.to_numpy()
            g_feats_m = feats_m[g_idx]
            g_feats_z = feats_z[g_idx]
            g_wells = g["well_name"].astype(str).to_numpy()
            well_idx_map = {w: np.where(g_wells == w)[0] for w in np.unique(g_wells)}
            rng_ig = np.random.default_rng(1000 * seed + 100 * ho_line + int(p))

            # ── Section 1: Signed IG on continuous E[passage] ──────────────────
            bag_ig_p = np.zeros((args.n_ig_bags, len(feat_cols)), dtype=np.float64)
            for bi in range(args.n_ig_bags):
                bidx = sample_well_capped_bag(rng_ig, well_idx_map, n_bag, max_wf)
                ig_cd, _, p_base, cerr = integrated_gradients_score_bag(
                    model, g_feats_m[bidx], device, mode, p_min, p_max, K, n_steps=args.n_ig_steps,
                )
                bag_ig_p[bi] = ig_cd.sum(axis=0)                                  # exact passage contrib per feature
                comp_errs.append(cerr); p_bases.append(p_base)
                if bi < 5:
                    all_cell_x.append(g_feats_z[bidx])
                    all_cell_ig.append(ig_cd)

            all_bag_ig.append(bag_ig_p)
            if p <= 7:   early_ig.append(bag_ig_p)
            if p >= 13:  late_ig.append(bag_ig_p)

            mean_signed_p = bag_ig_p.mean(axis=0)
            mean_abs_p = np.abs(bag_ig_p).mean(axis=0)
            for j, feat in enumerate(feat_cols):
                ig_pass_rows.append({
                    "seed": seed, "held_out_line": ho_line, "passage": int(p),
                    "feature": feat, "block": block_of(feat),
                    "signed_ig_p": float(mean_signed_p[j]), "abs_ig_p": float(mean_abs_p[j]),
                })

            # ── Section 2: Cell-level attention profiling ──────────────────────
            rng_att = np.random.default_rng(2000 * seed + 100 * ho_line + int(p))
            n_g = len(g_idx)
            attn_sum_even, cnt_even = np.zeros(n_g, dtype=np.float64), np.zeros(n_g, dtype=np.int64)
            attn_sum_odd, cnt_odd = np.zeros(n_g, dtype=np.float64), np.zeros(n_g, dtype=np.int64)
            ent_list, eff_list, top10_list, pred_list, top25_p_list, bot25_p_list = [], [], [], [], [], []
            k10 = max(1, int(round(0.10 * n_bag)))
            k25 = max(1, int(round(0.25 * n_bag)))

            with torch.no_grad():
                for bi in range(args.n_attn_bags):
                    bidx = sample_well_capped_bag(rng_att, well_idx_map, n_bag, max_wf)
                    bag_t = torch.from_numpy(g_feats_m[bidx]).unsqueeze(0).to(device)
                    logits, attn = model(bag_t)
                    a = attn.squeeze(0).cpu().numpy().astype(np.float64)
                    a_clip = np.clip(a, 1e-12, 1.0)
                    H = float(-np.sum(a_clip * np.log(a_clip)))
                    ent_list.append(H / math.log(n_bag))
                    eff_list.append(math.exp(H) / n_bag)
                    top10_list.append(float(np.sort(a)[-k10:].sum()))
                    p_hat = p_min + float(score_from_logits(logits, K, mode=mode).item()) * (p_max - p_min)
                    pred_list.append(p_hat)

                    if bi < 40:
                        order = np.argsort(a)
                        t_bag = torch.from_numpy(g_feats_m[bidx[order[-k25:]]]).unsqueeze(0).to(device)
                        b_bag = torch.from_numpy(g_feats_m[bidx[order[:k25]]]).unsqueeze(0).to(device)
                        lt, _ = model(t_bag); lb, _ = model(b_bag)
                        top25_p_list.append(p_min + float(score_from_logits(lt, K, mode=mode).item()) * (p_max - p_min))
                        bot25_p_list.append(p_min + float(score_from_logits(lb, K, mode=mode).item()) * (p_max - p_min))

                    if bi % 2 == 0:
                        np.add.at(attn_sum_even, bidx, a); np.add.at(cnt_even, bidx, 1)
                    else:
                        np.add.at(attn_sum_odd, bidx, a); np.add.at(cnt_odd, bidx, 1)

            cnt_tot = cnt_even + cnt_odd
            rel_cell = np.where(cnt_tot > 0, ((attn_sum_even + attn_sum_odd) / np.maximum(cnt_tot, 1)) * n_bag, np.nan)
            both_seen = (cnt_even > 0) & (cnt_odd > 0)
            if both_seen.sum() >= 10:
                re_e = (attn_sum_even[both_seen] / cnt_even[both_seen]) * n_bag
                re_o = (attn_sum_odd[both_seen] / cnt_odd[both_seen]) * n_bag
                split_rho = float(spearmanr(re_e, re_o)[0])
            else:
                split_rho = float("nan")

            cell_rel_store.setdefault((ho_line, int(p)), {})[seed] = rel_cell
            attn_bag_rows.append({
                "seed": seed, "held_out_line": ho_line, "passage": int(p), "n_cells_group": int(n_g),
                "norm_entropy": float(np.mean(ent_list)), "eff_frac": float(np.mean(eff_list)),
                "top10_mass": float(np.mean(top10_list)), "pred_p_mean": float(np.mean(pred_list)),
                "top25_pred_p": float(np.mean(top25_p_list)), "bot25_pred_p": float(np.mean(bot25_p_list)),
                "top25_minus_bot25_p": float(np.mean(top25_p_list) - np.mean(bot25_p_list)),
                "split_half_rho": split_rho,
            })

            # Within-passage cell phenotype drivers + exact attention-logit IG
            valid = np.isfinite(rel_cell)
            rv = rel_cell[valid]
            zv = g_feats_z[valid]
            mv = g_feats_m[valid]
            q10, q90 = np.percentile(rv, [10, 90])
            m_top, m_bot = rv >= q90, rv <= q10

            # Subsample up to 400 cells per passage for fast exact attention-logit IG
            n_sub = min(len(mv), 400)
            sub_idx = rng_att.choice(len(mv), size=n_sub, replace=False) if len(mv) > n_sub else np.arange(len(mv))
            ig_att = integrated_gradients_attn_cells(model, mv[sub_idx], device, n_steps=24)

            for j, feat in enumerate(feat_cols):
                xj = zv[:, j]
                rho_a = float(spearmanr(xj, rv)[0]) if (np.std(xj) > 1e-12 and np.std(rv) > 1e-12) else 0.0
                mt, mb = float(xj[m_top].mean()), float(xj[m_bot].mean())
                sp = math.sqrt(0.5 * (float(xj[m_top].var(ddof=1)) + float(xj[m_bot].var(ddof=1)))) if (m_top.sum() > 1 and m_bot.sum() > 1) else 1.0
                cd = (mt - mb) / sp if sp > 1e-12 else 0.0
                attn_drv_rows.append({
                    "seed": seed, "held_out_line": ho_line, "passage": int(p),
                    "feature": feat, "block": block_of(feat),
                    "spearman_rho": rho_a, "cohen_d_top10_bot10": float(cd),
                    "top10_mean_z": mt, "bot10_mean_z": mb,
                    "attn_ig_abs": float(np.abs(ig_att[:, j]).mean()),
                    "attn_ig_signed": float(ig_att[:, j].mean()),
                })

            # ── Section 3: Individual well scoring for density & plate audit ───
            rng_w = np.random.default_rng(3000 * seed + 100 * ho_line + int(p))
            with torch.no_grad():
                for w_name, w_local in well_idx_map.items():
                    nw = len(w_local)
                    w_feats = g_feats_m[w_local]
                    w_preds = []
                    for _ in range(args.n_well_bags):
                        draw = rng_w.choice(nw, size=n_bag, replace=(nw < n_bag))
                        bag_t = torch.from_numpy(w_feats[draw]).unsqueeze(0).to(device)
                        logits, _ = model(bag_t)
                        w_preds.append(p_min + float(score_from_logits(logits, K, mode=mode).item()) * (p_max - p_min))
                    m_rc = re.search(r"R(\d+)[-_]?C(\d+)", str(w_name))
                    well_rows.append({
                        "seed": seed, "held_out_line": ho_line, "passage": int(p),
                        "well_name": str(w_name), "n_cells": int(nw),
                        "row": int(m_rc.group(1)) if m_rc else np.nan,
                        "col": int(m_rc.group(2)) if m_rc else np.nan,
                        "pred_p_mean": float(np.mean(w_preds)), "pred_p_sd": float(np.std(w_preds)),
                        "low_cell_flag": bool(nw < n_bag),
                    })

        # Section 1 run-level summary
        stack_ig = np.vstack(all_bag_ig)                                          # (P * n_ig_bags, D)
        early_m = np.vstack(early_ig).mean(axis=0) if early_ig else np.zeros(len(feat_cols))
        late_m = np.vstack(late_ig).mean(axis=0) if late_ig else np.zeros(len(feat_cols))
        cx = np.vstack(all_cell_x); cig = np.vstack(all_cell_ig)
        for j, feat in enumerate(feat_cols):
            vc = float(spearmanr(cx[:, j], cig[:, j])[0]) if (np.std(cx[:, j]) > 1e-12 and np.std(cig[:, j]) > 1e-12) else 0.0
            ig_feat_rows.append({
                "seed": seed, "held_out_line": ho_line, "feature": feat, "block": block_of(feat),
                "mean_abs_ig_p": float(np.abs(stack_ig[:, j]).mean()),
                "mean_signed_ig_p": float(stack_ig[:, j].mean()),
                "late_minus_early_ig_p": float(late_m[j] - early_m[j]),
                "val_ig_corr": vc,
                "completeness_err_mean": float(np.mean(comp_errs)),
            })
        run_meta.append({
            "seed": seed, "held_out_line": ho_line, "run_dir": str(run_dir),
            "p_hat_zero_baseline": float(np.mean(p_bases)),
            "ig_completeness_err_mean": float(np.mean(comp_errs)),
            "ig_completeness_err_max": float(np.max(comp_errs)),
        })

    # ── Cross-seed cell-level attention stability ─────────────────────────────
    stab_rows = []
    for (ho_line, p), s_map in sorted(cell_rel_store.items()):
        s_keys = sorted(s_map.keys())
        pair_rhos = []
        for i in range(len(s_keys)):
            for j in range(i + 1, len(s_keys)):
                a, b_arr = s_map[s_keys[i]], s_map[s_keys[j]]
                ok = np.isfinite(a) & np.isfinite(b_arr)
                if ok.sum() >= 10:
                    pair_rhos.append(float(spearmanr(a[ok], b_arr[ok])[0]))
        stab_rows.append({
            "held_out_line": ho_line, "passage": p,
            "cross_seed_rho_mean": float(np.mean(pair_rhos)) if pair_rhos else np.nan,
            "cross_seed_rho_min": float(np.min(pair_rhos)) if pair_rhos else np.nan,
        })

    # ── Section 3: Density adjustment, plate position, session confounds & clocks
    df_well = pd.DataFrame(well_rows)
    df_well_agg = df_well.groupby(["held_out_line", "passage", "well_name", "n_cells", "low_cell_flag"], as_index=False).agg(
        row=("row", "first"), col=("col", "first"), pred_p_mean=("pred_p_mean", "mean"), pred_p_sd=("pred_p_mean", "std"),
    )
    df_well_agg["log_n_cells"] = np.log1p(df_well_agg["n_cells"])
    df_well_agg["n_cells_centred"] = df_well_agg.groupby(["held_out_line", "passage"])["n_cells"].transform(lambda s: s - s.mean())
    df_well_agg["log_n_cells_centred"] = df_well_agg.groupby(["held_out_line", "passage"])["log_n_cells"].transform(lambda s: s - s.mean())
    df_well_agg["score_centred"] = df_well_agg.groupby(["held_out_line", "passage"])["pred_p_mean"].transform(lambda s: s - s.mean())

    # Fit within-passage density slope beta_density (passages per unit log_n_cells) per line + pooled
    rng_boot = np.random.default_rng(42)
    conf_summary_rows, adj_traj_rows = [], []
    p_min_g, p_max_g = float(df_well_agg["passage"].min()), float(df_well_agg["passage"].max())

    for ho_line in sorted(df_well_agg["held_out_line"].unique()):
        sub = df_well_agg[df_well_agg["held_out_line"] == ho_line].copy()
        xc, yc = sub["n_cells_centred"].to_numpy(), sub["score_centred"].to_numpy()
        xlc = sub["log_n_cells_centred"].to_numpy()
        r_obs = float(pearsonr(xc, yc)[0]) if (np.std(xc) > 1e-12 and np.std(yc) > 1e-12) else 0.0
        rho_obs = float(spearmanr(xc, yc)[0]) if (np.std(xc) > 1e-12 and np.std(yc) > 1e-12) else 0.0
        beta_log = float(np.dot(xlc, yc) / np.dot(xlc, xlc)) if np.dot(xlc, xlc) > 1e-12 else 0.0
        beta_lin = float(np.dot(xc, yc) / np.dot(xc, xc)) if np.dot(xc, xc) > 1e-12 else 0.0

        # Group-level bootstrap 95% CI over passages
        groups = [g for _, g in sub.groupby("passage")]
        b_r, b_rho = [], []
        for _ in range(1000):
            draw = pd.concat([groups[i] for i in rng_boot.integers(0, len(groups), size=len(groups))], ignore_index=True)
            dx, dy = draw["n_cells_centred"].to_numpy(), draw["score_centred"].to_numpy()
            if np.std(dx) > 1e-12 and np.std(dy) > 1e-12:
                b_r.append(float(pearsonr(dx, dy)[0])); b_rho.append(float(spearmanr(dx, dy)[0]))

        # Plate row & column correlations (when R##-C## present)
        ok_r = sub["row"].notna()
        row_rho = float(spearmanr(sub.loc[ok_r, "row"], sub.loc[ok_r, "score_centred"])[0]) if ok_r.sum() >= 5 and sub.loc[ok_r, "row"].nunique() > 1 else np.nan
        ok_c = sub["col"].notna()
        col_rho = float(spearmanr(sub.loc[ok_c, "col"], sub.loc[ok_c, "score_centred"])[0]) if ok_c.sum() >= 5 and sub.loc[ok_c, "col"].nunique() > 1 else np.nan

        # Density-adjusted trajectory using within-passage log-density slope anchored at line mean log_n_cells
        ref_log_n = float(sub["log_n_cells"].mean())
        g_traj = sub.groupby("passage", as_index=False).agg(
            n_wells=("well_name", "count"), mean_n_cells=("n_cells", "mean"),
            total_n_cells=("n_cells", "sum"), mean_log_n=("log_n_cells", "mean"),
            pred_p_raw=("pred_p_mean", "mean"), well_sd_p=("pred_p_mean", "std"),
        )
        g_traj["density_effect_p"] = beta_log * (g_traj["mean_log_n"] - ref_log_n)
        g_traj["pred_p_density_adj"] = g_traj["pred_p_raw"] - g_traj["density_effect_p"]
        g_traj["held_out_line"] = int(ho_line)
        g_traj["clock_chrono"] = g_traj["passage"].astype(float)
        g_traj["clock_lifespan_p17"] = lifespan_clock_target(g_traj["passage"].to_numpy(float), int(ho_line), p_min_g, p_max_g, 17.0)
        g_traj["clock_lifespan_p18"] = lifespan_clock_target(g_traj["passage"].to_numpy(float), int(ho_line), p_min_g, p_max_g, 18.0)
        adj_traj_rows.append(g_traj)

        # Compare MAE against chronological vs lifespan clocks (both raw and density-adjusted)
        p_arr = g_traj["passage"].to_numpy(float)
        raw_p, adj_p = g_traj["pred_p_raw"].to_numpy(), g_traj["pred_p_density_adj"].to_numpy()
        p17, p18 = g_traj["clock_lifespan_p17"].to_numpy(), g_traj["clock_lifespan_p18"].to_numpy()
        m_mid = (p_arr >= 8) & (p_arr <= 11)
        conf_summary_rows.append({
            "held_out_line": int(ho_line), "n_wells": int(len(sub)),
            "within_density_r": r_obs, "within_density_r_lo": float(np.quantile(b_r, 0.025)) if b_r else np.nan,
            "within_density_r_hi": float(np.quantile(b_r, 0.975)) if b_r else np.nan,
            "within_density_rho": rho_obs, "within_density_rho_lo": float(np.quantile(b_rho, 0.025)) if b_rho else np.nan,
            "within_density_rho_hi": float(np.quantile(b_rho, 0.975)) if b_rho else np.nan,
            "beta_log_density_p": beta_log, "beta_lin_density_p": beta_lin,
            "plate_row_rho": row_rho, "plate_col_rho": col_rho,
            "mae_raw_vs_chrono": float(np.abs(raw_p - p_arr).mean()),
            "mae_adj_vs_chrono": float(np.abs(adj_p - p_arr).mean()),
            "mae_raw_vs_p17": float(np.abs(raw_p - p17).mean()),
            "mae_raw_vs_p18": float(np.abs(raw_p - p18).mean()),
            "mae_adj_vs_p18": float(np.abs(adj_p - p18).mean()),
            "mid_P8_11_err_raw": float((raw_p[m_mid] - p_arr[m_mid]).mean()),
            "mid_P8_11_err_adj": float((adj_p[m_mid] - p_arr[m_mid]).mean()),
            "mid_P8_11_err_vs_p18": float((adj_p[m_mid] - p18[m_mid]).mean()),
        })

    # Recompute feature-level session & density confounds + join with P8/P11 signed IG
    assert first_bundle is not None
    fm_raw, fl_raw, labels_raw, mcols_raw, lcols_raw = load_processed(str(first_bundle["pdir"]))
    raw_df = pd.DataFrame(np.hstack([fm_raw, fl_raw]), columns=list(mcols_raw) + list(lcols_raw))
    raw_df = raw_df[first_bundle["feat_cols"]]
    df_sess = compute_session_confounds(labels_raw, raw_df, n_perms=2000, seed=0)

    df_ig_pass = pd.DataFrame(ig_pass_rows)
    ig_l1_p8 = df_ig_pass[(df_ig_pass["held_out_line"] == 1) & (df_ig_pass["passage"] == 8)].groupby("feature")["signed_ig_p"].mean().rename("ig_L1_P8_p")
    ig_l2_p11 = df_ig_pass[(df_ig_pass["held_out_line"] == 2) & (df_ig_pass["passage"] == 11)].groupby("feature")["signed_ig_p"].mean().rename("ig_L2_P11_p")
    ig_l2_mid = df_ig_pass[(df_ig_pass["held_out_line"] == 2) & (df_ig_pass["passage"].between(8, 11))].groupby("feature")["signed_ig_p"].mean().rename("ig_L2_P8_11_p")
    df_sess = df_sess.merge(ig_l1_p8, on="feature", how="left").merge(ig_l2_p11, on="feature", how="left").merge(ig_l2_mid, on="feature", how="left")

    # ── Write all CSVs & metadata ─────────────────────────────────────────────
    pd.DataFrame(ig_feat_rows).to_csv(out_dir / "ig_feature_summary.csv", index=False)
    df_ig_pass.to_csv(out_dir / "ig_passage_feature.csv", index=False)
    pd.DataFrame(attn_bag_rows).to_csv(out_dir / "attention_bag_summary.csv", index=False)
    pd.DataFrame(attn_drv_rows).to_csv(out_dir / "attention_cell_drivers.csv", index=False)
    pd.DataFrame(stab_rows).to_csv(out_dir / "attention_cell_stability.csv", index=False)
    df_well_agg.to_csv(out_dir / "well_confound_audit.csv", index=False)
    pd.concat(adj_traj_rows, ignore_index=True).to_csv(out_dir / "density_adjusted_trajectories.csv", index=False)
    df_sess.to_csv(out_dir / "session_confound_features.csv", index=False)
    pd.DataFrame(conf_summary_rows).to_csv(out_dir / "confound_summary.csv", index=False)
    (out_dir / "run_metadata.json").write_text(json.dumps({"runs": run_meta}, indent=2), encoding="utf-8")

    print(f"\nDone. Wrote 10 interpretability & confounder files to {out_dir}")
    print(f"Max IG completeness residual: {max(r['ig_completeness_err_max'] for r in run_meta):.2e} passages")


if __name__ == "__main__":
    main()
