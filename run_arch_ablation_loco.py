#!/usr/bin/env python
"""
run_arch_ablation_loco.py - Ordered architecture & attention LOCO ablation for MILAgeScore.

Runs the 7-arm (8-variant) A/B comparison across both LOCO directions (ho1, ho2) and seeds:
  arm0_baseline      : Current master config (D->32->64 + LN, L=64 unbiased softmax + drop 0.25, MLP CORN)
  arm1_mean          : Compact encoder (D->32->24, no trailing LN) + mean pooling + linear CORN
  arm2_clean_softmax : Compact encoder + L=12 biased softmax (gate bias -1, drop 0) + linear CORN
  arm3a_softmax_prev : Arm 2 + bag prevalence summary [z_sel; mean(sigmoid(a))]
  arm3b_sigmoid_mean : Arm 2 + sigmoid-gated mean (1/N sum_i sigmoid(a_i) h_i)
  arm4_coral         : Single-axis CORAL head + CORAL loss (defaults to sigmoid_mean; override with --pooling)
  arm5_geglu         : Bilinear GEGLU encoder + input_dropout=0.15 (override with --pooling / --head)
  arm6_feat_gate     : Sparse per-feature gate (L1 lambda=0.05, w_manual=w_latent=1.0; override with --pooling / --head)

Focused arm5_geglu hyperparameter follow-up variants (clean softmax + linear CORN):
  arm5a_geglu_ln       : arm5_geglu + encoder_output_norm=True (cross-line scale norm, +48 params)
  arm5b_geglu_ln_wd1e3 : arm5a_geglu_ln + weight_decay=1e-3 (lighter head/encoder shrinkage)
  arm5c_geglu_ln_gate  : arm5b_geglu_ln_wd1e3 + FeatureGate (init=0.0 -> g=0.5, L1 lambda=0.05, w_manual=w_latent=1.0)

All arms share identical LOCO splits, deterministic inner-validation bags, and val/mae_s selection.
Held-out line metrics and attention/gate selectivity diagnostics are computed post-hoc on the selected
checkpoint and never used for model selection.

Usage (project root):
  python run_arch_ablation_loco.py --dry-run
  python run_arch_ablation_loco.py --name arch_v1 --arms arm0_baseline arm1_mean arm2_clean_softmax arm3a_softmax_prev arm3b_sigmoid_mean
  python run_arch_ablation_loco.py --name arch_v1 --arms arm4_coral arm5_geglu arm6_feat_gate --pooling attention
  python run_arch_ablation_loco.py --name arch_v1 --arms arm5a_geglu_ln arm5b_geglu_ln_wd1e3 arm5c_geglu_ln_gate
  python run_arch_ablation_loco.py --name arch_v1 --resume
  python run_arch_ablation_loco.py --name arch_v1 --aggregate
  python run_arch_ablation_loco.py --name arch_v1 --rescore
"""
import argparse, contextlib, copy, io, json, os, shutil, subprocess, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HELD_OUT           = ["1", "2"]
SEEDS              = [0, 1, 2]
VAL_BAGS_PER_GROUP = 30
RANK_BY            = "innerval_mae_p"
WANDB_PROJECT      = "MILAgeScore_Arch_Ablation"
MAIN_SCRIPT        = "main.py"
BASE_CONFIG        = "config/config_arch_ablation.yaml"
DEFAULT_ROOT       = "ablation"
PATH_KEYS_DATA     = ("features_path", "manual_features_path", "latent_embeddings_path", "labels_path", "processed_dir", "feature_include")

COMPACT_BASE_MODEL = {
    "encoder_type": "mlp", "encoder_hidden": 32, "embedding_dim": 24, "encoder_output_norm": False,
    "attention_dim": 12, "attention_bias": True, "attention_gate_bias_init": -1.0, "attention_temperature": 1.0,
    "head_type": "linear_corn", "head_hidden": 64, "feature_gate": False, "feature_gate_init": 1.0,
    "input_dropout": 0.0, "dropout_encoder": 0.2, "dropout_attention": 0.0, "dropout_head": 0.3,
}
COMPACT_BASE_TRAIN = {"learning_rate": 5e-4, "weight_decay": 1e-2, "loss_type": None, "lambda_aux": 0.0, "lambda_feature_gate": 0.0}

ARM_ORDER = [
    "arm0_baseline", "arm1_mean", "arm2_clean_softmax", "arm3a_softmax_prev",
    "arm3b_sigmoid_mean", "arm4_coral", "arm5_geglu", "arm6_feat_gate",
]
GEGLU_TUNE_ARMS = ["arm5a_geglu_ln", "arm5b_geglu_ln_wd1e3", "arm5c_geglu_ln_gate"]
ALL_ARMS = ARM_ORDER + GEGLU_TUNE_ARMS


def arm_patch(arm: str, pooling_override: str = None, head_override: str = None) -> tuple[dict, dict, dict]:
    """Return (model_patch, training_patch, bags_patch) for one ablation arm."""
    if arm == "arm0_baseline":
        m = {"encoder_type": "mlp", "encoder_hidden": 32, "embedding_dim": 64, "encoder_output_norm": True,
             "pooling": "attention", "attention_dim": 64, "attention_bias": False, "attention_temperature": 1.0,
             "head_type": "mlp_corn", "head_hidden": 64, "feature_gate": False, "input_dropout": 0.0,
             "dropout_encoder": 0.3, "dropout_attention": 0.25, "dropout_head": 0.3}
        t = {"learning_rate": 1e-3, "weight_decay": 1e-4, "loss_type": "corn", "lambda_aux": 0.0, "lambda_feature_gate": 0.0}
        return m, t, {}

    m, t, b = dict(COMPACT_BASE_MODEL), dict(COMPACT_BASE_TRAIN), {}
    if arm == "arm1_mean":
        m["pooling"] = "mean"
    elif arm == "arm2_clean_softmax":
        m["pooling"] = "attention"
    elif arm == "arm3a_softmax_prev":
        m["pooling"] = "attention_prevalence"
    elif arm == "arm3b_sigmoid_mean":
        m["pooling"] = "sigmoid_mean"
    elif arm == "arm4_coral":
        m["pooling"] = pooling_override or "sigmoid_mean"
        m["head_type"] = "coral"
        t["loss_type"] = "coral"
    elif arm == "arm5_geglu":
        m["pooling"] = pooling_override or "sigmoid_mean"
        m["head_type"] = head_override or "linear_corn"
        m["encoder_type"] = "geglu"
        m["input_dropout"] = 0.15
        t["loss_type"] = "coral" if m["head_type"] == "coral" else "corn"
    elif arm in GEGLU_TUNE_ARMS:
        m["pooling"] = pooling_override or "attention"
        m["head_type"] = head_override or "linear_corn"
        m["encoder_type"] = "geglu"
        m["encoder_output_norm"] = True
        m["input_dropout"] = 0.15
        t["loss_type"] = "coral" if m["head_type"] == "coral" else "corn"
        if arm in ("arm5b_geglu_ln_wd1e3", "arm5c_geglu_ln_gate"):
            t["weight_decay"] = 1e-3
        if arm == "arm5c_geglu_ln_gate":
            m["feature_gate"] = True
            m["feature_gate_init"] = 0.0
            t["lambda_feature_gate"] = 0.05
            b["w_manual"] = 1.0
            b["w_latent"] = 1.0
    elif arm == "arm6_feat_gate":
        m["pooling"] = pooling_override or "sigmoid_mean"
        m["head_type"] = head_override or "linear_corn"
        m["feature_gate"] = True
        m["feature_gate_init"] = 1.0
        t["lambda_feature_gate"] = 0.05
        t["loss_type"] = "coral" if m["head_type"] == "coral" else "corn"
        b["w_manual"] = 1.0
        b["w_latent"] = 1.0
    else:
        raise ValueError(f"Unknown arm '{arm}'. Expected one of {ALL_ARMS}.")
    return m, t, b


def absolutise_data_paths(cfg: dict, project_root: Path):
    data = cfg.setdefault("data", {})
    for key in PATH_KEYS_DATA:
        val = data.get(key)
        if val is None or str(val).strip().lower() in {"na", "none", "null", ""}:
            continue
        p = Path(str(val))
        if not p.is_absolute():
            data[key] = str((project_root / p).resolve())


def build_run_config(base: dict, arm: str, seed: int, held_out: str, run_dir: Path, run_name: str,
                     study: str, project_root: Path, pooling_override: str = None, head_override: str = None) -> dict:
    cfg = copy.deepcopy(base)
    for sec in ("data", "bags", "model", "training", "wandb", "outputs", "evaluate", "validation"):
        cfg.setdefault(sec, {})

    mp, tp, bp = arm_patch(arm, pooling_override=pooling_override, head_override=head_override)
    cfg["model"].update(mp)
    cfg["training"].update(tp)
    cfg["bags"].update(bp)
    cfg["bags"]["val_bags_per_group"] = VAL_BAGS_PER_GROUP
    cfg["bags"]["deterministic_val_bags"] = True
    cfg["bags"]["random_seed"] = seed

    cfg["validation"].update({"scheme": "loco", "inner_val": True, "held_out_line": str(held_out), "monitor_metric": "val/mae_s"})
    cfg["validation"].pop("n_bins", None)
    cfg["evaluate"]["skip_treatments"] = True
    cfg["evaluate"]["checkpoint_path"] = None

    cfg["wandb"]["project"] = WANDB_PROJECT
    cfg["wandb"]["run_name"] = run_name
    cfg["wandb"]["tags"] = list(base.get("wandb", {}).get("tags", [])) + [
        "arch-ablation", "loco", arm, f"pooling_{cfg['model']['pooling']}", f"head_{cfg['model']['head_type']}",
        f"seed_{seed}", f"heldout_{held_out}",
    ]
    cfg["wandb"]["notes"] = f"Arch LOCO ablation [{study}]: {arm}, seed={seed}, held-out line {held_out}"

    out = cfg["outputs"]
    out.setdefault("checkpoint_dir", "checkpoints")
    out.setdefault("log_dir", "logs")
    for key, val in list(out.items()):
        if key.endswith("_dir"):
            leaf = Path(str(val)).name or key[:-4]
            out[key] = str((run_dir / leaf).resolve())
    absolutise_data_paths(cfg, project_root)
    return cfg


def _sample_well_capped_bags(n_cells: int, well_names: np.ndarray, cells_per_bag: int,
                             n_bags: int, max_well_fraction: float, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    max_per_well = int(np.ceil(max_well_fraction * cells_per_bag))
    well_idx = {w: np.where(well_names == w)[0] for w in np.unique(well_names)}
    bags = []
    for _ in range(n_bags):
        pool = np.concatenate([idx[rng.choice(len(idx), size=min(len(idx), max_per_well), replace=False)] for idx in well_idx.values()])
        bags.append(pool[rng.choice(len(pool), size=cells_per_bag, replace=len(pool) < cells_per_bag)])
    return bags


# -- Post-hoc passage scoring & attention/gate selectivity diagnostics ----------
def score_run(run_dir: Path, project_root: Path) -> tuple[pd.DataFrame, dict]:
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    import torch
    from src.dataset import load_processed, load_scalers, apply_scalers
    from src.evaluate import predict_group_age_score
    from src.model import build_model
    from src.scoring import score_from_logits, scoring_mode_from_model
    from src.utils import get_device, resolve_block_weights, resolve_model_dims, filter_features

    ckpt_path = sorted((run_dir / "checkpoints").glob("*_best.pt"))[0]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg, encoder = ckpt["cfg"], ckpt["encoder"]
    device = get_device(cfg)
    pdir, fset, finc = cfg["data"]["processed_dir"], cfg["data"].get("feature_set", "both").lower(), cfg["data"].get("feature_include")

    fm, fl, labels, mcols, lcols = load_processed(pdir)
    if fset == "manual": fl, lcols = np.zeros((len(fl), 0), dtype=fl.dtype), []
    if fset == "latent": fm, mcols = np.zeros((len(fm), 0), dtype=fm.dtype), []
    fm, fl, mcols, lcols = filter_features(fm, fl, mcols, lcols, finc)
    log_dir = Path(cfg["outputs"]["log_dir"])
    sm, sl = load_scalers(pdir, scaler_dir=log_dir / "scalers")
    fm, fl = apply_scalers(fm, fl, sm, sl)
    in_features, n_manual, n_latent = resolve_model_dims(pdir, fset, finc)
    w_manual, w_latent = resolve_block_weights(n_manual, n_latent, cfg)
    feats = np.concatenate([fm * w_manual, fl * w_latent], axis=1).astype(np.float32)

    model = build_model(cfg, in_features=in_features, num_classes=encoder.num_classes)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    mode = scoring_mode_from_model(model)
    pooling = cfg["model"].get("pooling", "attention").lower()

    held = str(cfg["validation"]["held_out_line"])
    inner = pd.read_csv(sorted(log_dir.glob("inner_val_wells_*.csv"))[0])
    inner_wells = set(inner["well"].astype(str))
    labels = labels.reset_index(drop=True)
    line, well = labels["cell_line"].astype(str).str.strip(), labels["well_name"].astype(str)
    set_of = np.where(line == held, "heldout", np.where(well.isin(inner_wells), "innerval", "train"))

    rows, seed = [], int(cfg["bags"]["random_seed"])
    cells_per_bag = int(cfg["bags"]["cells_per_bag"])
    n_bag_samples = int(cfg["evaluate"].get("n_bag_samples", 30))
    max_wf = float(cfg["bags"]["max_well_fraction"])

    # Attention / gate diagnostics on held-out line bags
    ho_norm_ent, ho_eff_frac, ho_top_minus_bot = [], [], []
    ho_gate_means, ho_gate_stds, ho_gate_gt05 = [], [], []
    K = encoder.num_classes

    with torch.no_grad():
        for (ln, p, st), g in labels.assign(_line=line, _set=set_of).groupby(["_line", "passage", "_set"]):
            idx = g.index.to_numpy()
            w_arr = g["well_name"].to_numpy()
            r = predict_group_age_score(model, feats[idx], w_arr, encoder, device,
                                        cells_per_bag=cells_per_bag, n_bag_samples=n_bag_samples,
                                        max_well_fraction=max_wf, random_seed=1000 * seed + int(p))
            rows.append({"held_out_line": held, "cell_line": ln, "passage": int(p), "set": st,
                         "s_true": float(g["s"].iloc[0]), "s_hat_mean": r["mean_score"], "s_hat_sd": r["std_score"],
                         "n_cells": len(idx), "n_wells": g["well_name"].nunique()})

            if st == "heldout":
                bags = _sample_well_capped_bags(len(idx), w_arr, cells_per_bag, n_bag_samples, max_wf, 2000 * seed + int(p))
                bag_t = torch.from_numpy(np.stack([feats[idx[b]] for b in bags], axis=0)).to(device)   # (B, N, D)
                _, weights = model(bag_t)                                                               # (B, N)
                w_np = weights.cpu().numpy()
                B, N = w_np.shape

                if pooling == "sigmoid_mean":
                    ho_gate_means.append(float(w_np.mean()))
                    ho_gate_stds.append(float(w_np.std()))
                    ho_gate_gt05.append(float((w_np > 0.5).mean()))
                    w_norm = w_np / np.maximum(w_np.sum(axis=1, keepdims=True), 1e-12)
                else:
                    w_norm = np.clip(w_np, 1e-12, 1.0)

                ent = -(w_norm * np.log(np.clip(w_norm, 1e-12, 1.0))).sum(axis=1)                      # (B,)
                ho_norm_ent.extend((ent / np.log(N)).tolist())
                ho_eff_frac.extend((np.exp(ent) / N).tolist())

                # Top-25% vs bottom-25% weighted cells within each held-out bag
                if pooling == "mean":
                    ho_top_minus_bot.extend([0.0] * B)
                else:
                    k_sub = max(2, N // 4)
                    order = np.argsort(w_np, axis=1)
                    bot_idx = order[:, :k_sub]
                    top_idx = order[:, -k_sub:]
                    row_ar = np.arange(B)[:, None]
                    top_bags = bag_t[row_ar, top_idx]
                    bot_bags = bag_t[row_ar, bot_idx]
                    s_top = score_from_logits(model(top_bags)[0], K, mode=mode).cpu().numpy()
                    s_bot = score_from_logits(model(bot_bags)[0], K, mode=mode).cpu().numpy()
                    ho_top_minus_bot.extend(((s_top - s_bot) * (K - 1)).tolist())

    out = pd.DataFrame(rows).sort_values(["set", "passage"]).reset_index(drop=True)
    out.attrs["num_classes"] = K
    out.attrs["in_features"] = in_features
    out.to_csv(run_dir / "passage_scores.csv", index=False)

    diag = {
        "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "heldout_attn_norm_entropy": float(np.mean(ho_norm_ent)) if ho_norm_ent else float("nan"),
        "heldout_attn_eff_frac": float(np.mean(ho_eff_frac)) if ho_eff_frac else float("nan"),
        "heldout_top25_minus_bot25_p": float(np.mean(ho_top_minus_bot)) if ho_top_minus_bot else float("nan"),
    }
    if pooling == "sigmoid_mean":
        diag["heldout_gate_mean"] = float(np.mean(ho_gate_means))
        diag["heldout_gate_sd"] = float(np.mean(ho_gate_stds))
        diag["heldout_gate_frac_gt05"] = float(np.mean(ho_gate_gt05))

    fg = model.feature_gate_values()
    if fg is not None:
        g_vals = fg.detach().cpu().numpy()
        g_logits = model.feature_gate.logits.detach().cpu().numpy()
        feat_names = list(mcols) + list(lcols)
        feat_types = ["manual"] * len(mcols) + ["latent"] * len(lcols)
        pd.DataFrame({"feature": feat_names, "feature_type": feat_types, "gate": g_vals, "logit": g_logits})\
            .sort_values("gate", ascending=False).to_csv(run_dir / "feature_gates.csv", index=False)
        diag["n_gates_gt_05"] = int((g_vals > 0.5).sum())
        diag["feat_gate_mean"] = float(g_vals.mean())
        diag["feat_gate_sd"] = float(g_vals.std())

    return out, diag


def run_metrics(run_dir: Path, scores: pd.DataFrame, cfg: dict, diag: dict) -> dict:
    from scipy.stats import spearmanr
    K = int(scores.attrs.get("num_classes", scores["s_true"].nunique()))
    m = {"num_classes": K, "p_min": int(scores["passage"].min()), "p_max": int(scores["passage"].max()),
         "in_features": int(scores.attrs.get("in_features", 0)), **diag}
    for st, g in scores.groupby("set"):
        err = (g["s_hat_mean"] - g["s_true"]) * (K - 1)
        m[f"{st}_rho"] = float(spearmanr(g["passage"], g["s_hat_mean"]).statistic)
        m[f"{st}_mae_p"] = float(err.abs().mean())
        m[f"{st}_bias_p"] = float(err.mean())
        m[f"{st}_bag_sd_p"] = float(g["s_hat_sd"].mean() * (K - 1))
    ep_files = sorted(Path(cfg["outputs"]["log_dir"]).glob("epochs_*.csv"))
    if ep_files:
        ep = pd.read_csv(ep_files[0]); shutil.copy2(ep_files[0], run_dir / "epochs.csv")
        if "is_best" in ep.columns and (ep["is_best"] == 1).any():
            b = ep.loc[ep["is_best"] == 1].iloc[-1]
        elif "innerval_mae_s" in ep.columns:
            b = ep.loc[ep["innerval_mae_s"].idxmin()]
        else:
            b = ep.loc[ep["innerval_mae"].idxmin()]
        m.update({"best_epoch": int(b["epoch"]), "n_epochs": int(len(ep)), "train_loss": float(b["train_loss"]),
                  "train_mae": float(b["train_mae"]), "innerval_loss": float(b["innerval_loss"]),
                  "innerval_mae": float(b["innerval_mae"]), "heldout_loss": float(b["heldout_loss"]),
                  "gap": float(b["innerval_loss"] - b["train_loss"])})
        if "innerval_mae_s" in b.index:
            m["innerval_mae_s"] = float(b["innerval_mae_s"])
    return m


def finish_run(run_dir: Path, project_root: Path) -> dict:
    with open(run_dir / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with contextlib.redirect_stdout(io.StringIO()):
        scores, diag = score_run(run_dir, project_root)
    m = run_metrics(run_dir, scores, cfg, diag)
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    return m


def iter_run_dirs(root: Path):
    for d in sorted(root.glob("*/seed*/ho*")):
        if d.is_dir():
            yield d


def aggregate(root: Path, rank_by: str = RANK_BY):
    rows, traj = [], []
    for d in iter_run_dirs(root):
        mpath = d / "metrics.json"
        if not mpath.exists():
            continue
        arm, seed, held = d.parent.parent.name, int(d.parent.name.replace("seed", "")), d.name.replace("ho", "")
        rows.append({"arm": arm, "seed": seed, "held_out_line": held, **json.loads(mpath.read_text(encoding="utf-8"))})
        if (d / "passage_scores.csv").exists():
            traj.append(pd.read_csv(d / "passage_scores.csv", dtype={"held_out_line": str, "cell_line": str}).assign(arm=arm, seed=seed))
    if not rows:
        print("No finished runs with metrics.json found.")
        return None
    runs = pd.DataFrame(rows).sort_values(["arm", "seed", "held_out_line"])
    runs.to_csv(root / "runs.csv", index=False)
    if traj:
        pd.concat(traj, ignore_index=True).to_csv(root / "passage_scores.csv", index=False)

    metric_cols = [c for c in runs.columns if c not in ("arm", "seed", "held_out_line") and pd.api.types.is_numeric_dtype(runs[c])]
    out = []
    for arm, g in runs.groupby("arm"):
        row = {"arm": arm, "n_runs": len(g), "n_seeds": g["seed"].nunique(), "n_lines": g["held_out_line"].nunique()}
        for c in metric_cols:
            per_seed = g.groupby("seed")[c].mean()
            per_line = g.groupby("held_out_line")[c].mean()
            row[f"{c}_mean"] = g[c].mean()
            row[f"{c}_sd_seeds"] = per_seed.std(ddof=1) if len(per_seed) > 1 else np.nan
            for ln, v in per_line.items():
                row[f"{c}_ho{ln}"] = v
        out.append(row)
    agg = pd.DataFrame(out)
    sort_col = f"{rank_by}_mean"
    if sort_col in agg.columns:
        agg = agg.sort_values(sort_col).reset_index(drop=True)
        agg.insert(0, "rank", np.arange(1, len(agg) + 1))
    agg.to_csv(root / "aggregate.csv", index=False)

    show = [c for c in ["rank", "arm", "n_params_mean", "innerval_mae_p_mean", "heldout_mae_p_mean",
                        "heldout_mae_p_ho1", "heldout_mae_p_ho2", "heldout_bag_sd_p_mean", "heldout_rho_mean",
                        "heldout_attn_eff_frac_mean", "heldout_top25_minus_bot25_p_mean"] if c in agg.columns]
    print(f"\nAggregate (ranked by {rank_by}, inner-validation wells; held-out columns are for reporting only):")
    print(agg[show].round(3).to_string(index=False))
    print(f"\nWrote {root / 'runs.csv'}, {root / 'aggregate.csv'} and {root / 'passage_scores.csv'}")
    return agg


def latest_study(root_parent: Path):
    if not root_parent.exists():
        return None
    studies = [p for p in root_parent.iterdir() if p.is_dir() and p.name.startswith("arch_")]
    return max(studies, key=lambda p: p.stat().st_mtime).name if studies else None


def main():
    p = argparse.ArgumentParser(description="MILAgeScore ordered architecture LOCO ablation runner")
    p.add_argument("--name", help="Study folder under --root (default: arch_YYYYMMDD_HHMMSS)")
    p.add_argument("--root", default=DEFAULT_ROOT, help=f"Parent directory for studies (default: {DEFAULT_ROOT})")
    p.add_argument("--config", default=BASE_CONFIG, help=f"Base YAML config (default: {BASE_CONFIG})")
    p.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=ARM_ORDER, help="Subset of arms to run")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--held-out", nargs="+", default=HELD_OUT)
    p.add_argument("--pooling", choices=["attention", "mean", "attention_prevalence", "sigmoid_mean"], default=None,
                   help="Override pooling for Arms 4-6 and 5a-5c")
    p.add_argument("--head", choices=["linear_corn", "coral"], default=None,
                   help="Override head for Arms 5-6 (default: linear_corn)")
    p.add_argument("--resume", action="store_true", help="Skip runs with a .done marker")
    p.add_argument("--dry-run", action="store_true", help="Print planned runs without executing")
    p.add_argument("--aggregate", action="store_true", help="Rebuild summary CSVs from existing runs only")
    p.add_argument("--rescore", action="store_true", help="Re-score existing checkpoints and rebuild tables")
    p.add_argument("--wandb", action="store_true", help="Enable online W&B logging (default: disabled)")
    args = p.parse_args()

    project_root = Path(__file__).resolve().parent
    root_parent = (project_root / args.root).resolve()
    study = args.name or ((latest_study(root_parent) if (args.resume or args.aggregate or args.rescore) else None)
                          or f"arch_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    study_root = root_parent / study

    if args.aggregate:
        aggregate(study_root)
        return
    if args.rescore:
        for d in iter_run_dirs(study_root):
            if (d / ".done").exists():
                m = finish_run(d, project_root)
                print(f"Rescored {d.relative_to(study_root)}  ho_mae_p={m['heldout_mae_p']:.3f}  eff={m['heldout_attn_eff_frac']:.3f}")
        aggregate(study_root)
        return

    with open(project_root / args.config, encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    plan = [(arm, seed, str(ho)) for arm in args.arms for seed in args.seeds for ho in args.held_out]
    print(f"Study: {study_root}  |  {len(args.arms)} arms x {len(args.seeds)} seeds x {len(args.held_out)} lines = {len(plan)} runs")

    if args.dry_run:
        for i, (arm, seed, ho) in enumerate(plan, 1):
            mp, tp, bp = arm_patch(arm, pooling_override=args.pooling, head_override=args.head)
            print(f"  [{i:02d}/{len(plan)}] {arm:20s} seed={seed} ho={ho}  enc={mp['encoder_type']}({mp['encoder_hidden']}->{mp['embedding_dim']},ln={mp['encoder_output_norm']}) "
                  f"pool={mp['pooling']} head={mp['head_type']} gate={mp['feature_gate']} lr={tp['learning_rate']} wd={tp['weight_decay']}")
        return

    study_root.mkdir(parents=True, exist_ok=True)
    (study_root / "ablation_config.json").write_text(json.dumps({
        "study": study, "base_config": args.config, "arms": args.arms, "seeds": args.seeds,
        "held_out": args.held_out, "pooling_override": args.pooling, "head_override": args.head,
    }, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env.update(PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    if not args.wandb:
        env["WANDB_MODE"] = "disabled"
    env.setdefault("PYTHONUNBUFFERED", "1")

    t0 = time.time()
    for i, (arm, seed, ho) in enumerate(plan, 1):
        run_dir = study_root / arm / f"seed{seed}" / f"ho{ho}"
        if args.resume and (run_dir / ".done").exists():
            if not (run_dir / "metrics.json").exists():
                finish_run(run_dir, project_root)
            print(f"[{i:02d}/{len(plan)}] SKIP {arm}/seed{seed}/ho{ho}")
            continue

        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        run_name = f"{study}_{arm}_s{seed}_ho{ho}"
        cfg = build_run_config(base_cfg, arm, seed, ho, run_dir, run_name, study, project_root,
                               pooling_override=args.pooling, head_override=args.head)
        cfg_path = run_dir / "config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        t_run = time.time()
        print(f"[{i:02d}/{len(plan)}] RUN  {arm}/seed{seed}/ho{ho} ...", flush=True)
        with open(run_dir / "stdout.log", "w", encoding="utf-8") as logf:
            proc = subprocess.run([sys.executable, str(project_root / MAIN_SCRIPT), "--config", str(cfg_path), "--mode", "train"],
                                  cwd=str(project_root), env=env, stdout=logf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            print(f"  FAILED (rc={proc.returncode}) — see {run_dir / 'stdout.log'}")
            continue

        (run_dir / ".done").write_text(f"finished {datetime.now().isoformat()}\n", encoding="utf-8")
        m = finish_run(run_dir, project_root)
        print(f"  DONE in {time.time() - t_run:.1f}s  n_params={m['n_params']}  "
              f"iv_mae_p={m['innerval_mae_p']:.3f}  ho_mae_p={m['heldout_mae_p']:.3f}  "
              f"ho_rho={m['heldout_rho']:.3f}  eff={m['heldout_attn_eff_frac']:.3f}  "
              f"top25-bot25={m['heldout_top25_minus_bot25_p']:+.3f}p", flush=True)

    print(f"\nFinished in {(time.time() - t0) / 60:.1f} min.")
    aggregate(study_root)


if __name__ == "__main__":
    main()
