#!/usr/bin/env python
"""
run_ablation_loco.py - MILAgeScore bag-sampling & feature-set LOCO ablation (per-passage classes)

Grid (bag_size x bags_per_group x batch_size [x feature_set]) x held-out line x seeds.
Default base config uses the reduced-channel P5-P15 log1p+z dataset (data/processed_reduced_p05_15,
42 features: 8 morph + 22 fluor + 12 active latents, K = 11 aligned passages).
Every run uses validation.scheme = "loco" with inner validation: one well per passage of the training
line selects the checkpoint; the held-out line is scored once with that checkpoint and never selects anything.

Layout:
  ablation/<study>/
    ablation_config.json
    runs.csv                  one row per (config, seed, held-out line)   [rebuilt by --aggregate]
    aggregate.csv             one row per config: mean / SD over held-out lines and seeds
    passage_scores.csv        one row per (run, set, line, passage)
    [fs_<set>_]bs100_bpg0200_batch064/seed0/ho2/{config.yaml, stdout.log, .done, metrics.json,
                                                 epochs.csv, passage_scores.csv, checkpoints/, logs/}

Usage (project root):
  python run_ablation_loco.py --dry-run
  python run_ablation_loco.py --name loco_reduced_logz                        # full bag-sampling grid (18 x 2 x 3)
  python run_ablation_loco.py --name loco_reduced_logz --resume
  python run_ablation_loco.py --name loco_reduced_logz --aggregate            # rebuild tables only
  python run_ablation_loco.py --name loco_reduced_logz --rescore              # redo passage scoring from checkpoints
  python run_ablation_loco.py --name feat_abl_logz --only-bag-sizes 50 --only-bags-per-group 200 --only-batch-sizes 32 --feature-sets both manual latent morph morph_latent
"""
import argparse, contextlib, copy, csv, io, itertools, json, os, pickle, re, shutil, subprocess, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# -- Study definition ----------------------------------------------------------
BAG_SIZES          = [50, 100, 150]
BAGS_PER_GROUP     = [100, 200, 400]
BATCH_SIZES        = [32, 64]
HELD_OUT           = ["1", "2"]
SEEDS              = [0, 1, 2]
VAL_BAGS_PER_GROUP = 30
RANK_BY            = "innerval_mae"          # bag-level rank MAE on inner-validation wells; lower = better
WANDB_PROJECT      = "MILAgeScore_Ablation_LOCO"
MAIN_SCRIPT        = "main.py"
BASE_CONFIG        = "config/config_abl_loco_reduced.yaml"
DEFAULT_ROOT       = "ablation"
VALID_FEATURE_SETS = ("both", "manual", "latent", "morph", "fluor", "morph_latent", "fluor_latent")
MORPH_FALLBACK     = ("Area", "Perimeter", "Eccentricity", "Circularity", "MinAxisLength", "MaxAxisLength", "AspectRatio", "Extent")
# ------------------------------------------------------------------------------

PATH_KEYS_DATA = ("features_path", "manual_features_path", "latent_embeddings_path", "labels_path", "processed_dir", "feature_include")
KEYS = ["config", "feature_set", "bag_size", "bags_per_group", "batch_size"]


def config_name(bag_size, bpg, batch, feature_set=None):
    core = f"bs{bag_size:03d}_bpg{bpg:04d}_batch{batch:03d}"
    return f"fs_{feature_set}_{core}" if feature_set else core


def parse_config_name(name):
    m = re.fullmatch(r"(?:fs_([a-z_]+)_)?bs(\d+)_bpg(\d+)_batch(\d+)", name)
    if not m:
        raise ValueError(f"Unrecognised config directory name: {name}")
    fs, bs, bpg, batch = m.groups()
    return (fs or "both"), int(bs), int(bpg), int(batch)


def resolve_feature_subset_files(processed_dir: Path, study_root: Path, requested_sets) -> dict:
    """Create deterministic feature_include .txt files inside study_root for subset arms (morph/fluor/morph_latent/fluor_latent)."""
    need_subsets = [fs for fs in (requested_sets or []) if fs not in ("both", "manual", "latent")]
    if not need_subsets:
        return {}
    manual_cols = pickle.load(open(processed_dir / "manual_cols.pkl", "rb"))
    latent_cols = pickle.load(open(processed_dir / "latent_cols.pkl", "rb"))
    rep_path = processed_dir / "preprocess_report.json"
    if rep_path.exists():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        morph_cols = [c for c in rep.get("morph_cols_kept", []) if c in manual_cols]
    else:
        morph_cols = [c for c in manual_cols if c in MORPH_FALLBACK]
    fluor_cols = [c for c in manual_cols if c not in set(morph_cols)]
    subsets = {
        "morph":        ("manual", morph_cols),
        "fluor":        ("manual", fluor_cols),
        "morph_latent": ("both",   morph_cols + list(latent_cols)),
        "fluor_latent": ("both",   fluor_cols + list(latent_cols)),
    }
    inc_dir = study_root / "_feature_includes"
    inc_dir.mkdir(parents=True, exist_ok=True)
    resolved = {}
    for fs in need_subsets:
        base_fs, cols = subsets[fs]
        if not cols:
            raise ValueError(f"Feature subset '{fs}' resolved to 0 columns in {processed_dir}")
        p = (inc_dir / f"include_{fs}.txt").resolve()
        p.write_text("\n".join(cols) + "\n", encoding="utf-8")
        resolved[fs] = (base_fs, str(p), len(cols))
    return resolved


def absolutise_data_paths(cfg, project_root):
    data = cfg.setdefault("data", {})
    for key in PATH_KEYS_DATA:
        val = data.get(key)
        if val is None or str(val).strip().lower() in {"na", "none", "null", ""}:
            continue
        p = Path(str(val))
        if not p.is_absolute():
            data[key] = str((project_root / p).resolve())


def build_run_config(base, bag_size, bpg, batch, seed, held_out, run_dir, run_name, study, project_root,
                     feature_set=None, subset_map=None):
    cfg = copy.deepcopy(base)
    for section in ("data", "bags", "training", "wandb", "outputs", "evaluate", "validation"):
        cfg.setdefault(section, {})

    if feature_set is not None:
        if subset_map and feature_set in subset_map:
            base_fs, inc_path, _ = subset_map[feature_set]
            cfg["data"]["feature_set"] = base_fs
            cfg["data"]["feature_include"] = inc_path
        else:
            cfg["data"]["feature_set"] = feature_set
            cfg["data"].pop("feature_include", None)
    eff_fs = feature_set or cfg["data"].get("feature_set", "both")

    cfg["bags"]["cells_per_bag"] = bag_size
    cfg["bags"]["bags_per_group"] = bpg
    cfg["bags"]["val_bags_per_group"] = VAL_BAGS_PER_GROUP
    cfg["bags"]["random_seed"] = seed
    cfg["training"]["batch_size"] = batch

    cfg["validation"].update({"scheme": "loco", "inner_val": True, "held_out_line": str(held_out)})
    cfg["validation"].pop("n_bins", None)                     # classes are passages, never bins
    cfg["evaluate"]["skip_treatments"] = True
    cfg["evaluate"]["checkpoint_path"] = None

    cfg["wandb"]["project"] = WANDB_PROJECT
    cfg["wandb"]["run_name"] = run_name
    cfg["wandb"]["tags"] = list(base.get("wandb", {}).get("tags", [])) + [
        "ablation", "loco", f"fs_{eff_fs}", f"bag_size_{bag_size}", f"bags_per_group_{bpg}",
        f"batch_size_{batch}", f"seed_{seed}", f"heldout_{held_out}"]
    cfg["wandb"]["notes"] = (f"LOCO ablation [{study}]: fs={eff_fs}, cells_per_bag={bag_size}, "
                             f"bags_per_group={bpg}, batch_size={batch}, seed={seed}, held-out line {held_out}")

    out = cfg["outputs"]
    out.setdefault("checkpoint_dir", "checkpoints")
    out.setdefault("log_dir", "logs")
    for key, val in list(out.items()):
        if key.endswith("_dir"):
            leaf = Path(str(val)).name or key[:-4]
            out[key] = str((run_dir / leaf).resolve())
    absolutise_data_paths(cfg, project_root)
    return cfg


def latest_study(root_parent):
    if not root_parent.exists():
        return None
    studies = [p for p in root_parent.iterdir() if p.is_dir()]
    return max(studies, key=lambda p: p.stat().st_mtime).name if studies else None


# -- Passage-level scoring of a finished run ------------------------------------
def score_run(run_dir: Path, project_root: Path) -> pd.DataFrame:
    """Score every (line, passage) with the selected checkpoint: 30 bags each, same sampler as training."""
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    import torch
    from src.dataset import load_processed, load_scalers, apply_scalers
    from src.evaluate import predict_group_age_score
    from src.model import build_model
    from src.utils import get_device, resolve_block_weights, resolve_model_dims, filter_features

    ckpt_path = sorted((run_dir / "checkpoints").glob("*_best.pt"))[0]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg, encoder = ckpt["cfg"], ckpt["encoder"]
    device = get_device(cfg)
    pdir, fset, finc = cfg["data"]["processed_dir"], cfg["data"].get("feature_set", "both").lower(), cfg["data"].get("feature_include")

    fm, fl, labels, mcols, lcols = load_processed(pdir)
    if fset == "manual": fl, lcols = np.zeros((len(fl), 0), dtype=fl.dtype), []
    if fset == "latent": fm, mcols = np.zeros((len(fm), 0), dtype=fm.dtype), []
    fm, fl, _, _ = filter_features(fm, fl, mcols, lcols, finc)
    log_dir = Path(cfg["outputs"]["log_dir"])
    sm, sl = load_scalers(pdir, scaler_dir=log_dir / "scalers")          # fitted on this run's training wells
    fm, fl = apply_scalers(fm, fl, sm, sl)
    in_features, n_manual, n_latent = resolve_model_dims(pdir, fset, finc)
    w_manual, w_latent = resolve_block_weights(n_manual, n_latent, cfg)
    feats = np.concatenate([fm * w_manual, fl * w_latent], axis=1).astype(np.float32)

    model = build_model(cfg, in_features=in_features, num_classes=encoder.num_classes)
    model.load_state_dict(ckpt["model_state"]); model.to(device).eval()

    held = str(cfg["validation"]["held_out_line"])
    inner = pd.read_csv(sorted(log_dir.glob("inner_val_wells_*.csv"))[0])
    inner_wells = set(inner["well"].astype(str))
    labels = labels.reset_index(drop=True)
    line, well = labels["cell_line"].astype(str).str.strip(), labels["well_name"].astype(str)
    set_of = np.where(line == held, "heldout", np.where(well.isin(inner_wells), "innerval", "train"))

    rows, seed = [], int(cfg["bags"]["random_seed"])
    for (ln, p, st), g in labels.assign(_line=line, _set=set_of).groupby(["_line", "passage", "_set"]):
        idx = g.index.to_numpy()
        r = predict_group_age_score(model, feats[idx], g["well_name"].to_numpy(), encoder, device,
                                    cells_per_bag=cfg["bags"]["cells_per_bag"],
                                    n_bag_samples=cfg["evaluate"].get("n_bag_samples", 30),
                                    max_well_fraction=cfg["bags"]["max_well_fraction"],
                                    random_seed=1000 * seed + int(p))
        rows.append({"held_out_line": held, "cell_line": ln, "passage": int(p), "set": st, "s_true": float(g["s"].iloc[0]),
                     "s_hat_mean": r["mean_score"], "s_hat_sd": r["std_score"], "n_cells": len(idx), "n_wells": g["well_name"].nunique()})
    out = pd.DataFrame(rows).sort_values(["set", "passage"]).reset_index(drop=True)
    out.attrs["num_classes"] = encoder.num_classes
    out.attrs["in_features"] = in_features
    out.to_csv(run_dir / "passage_scores.csv", index=False)
    return out


def run_metrics(run_dir: Path, scores: pd.DataFrame, cfg: dict) -> dict:
    """Flat metrics for one run. *_p metrics are in passages (score error x (K - 1))."""
    from scipy.stats import spearmanr
    K = int(scores.attrs.get("num_classes", scores["s_true"].nunique()))
    m = {
        "num_classes": K,
        "p_min": int(scores["passage"].min()),
        "p_max": int(scores["passage"].max()),
        "in_features": int(scores.attrs.get("in_features", 0)),
    }
    for st, g in scores.groupby("set"):
        err = (g["s_hat_mean"] - g["s_true"]) * (K - 1)
        m[f"{st}_rho"] = float(spearmanr(g["passage"], g["s_hat_mean"]).statistic)
        m[f"{st}_mae_p"] = float(err.abs().mean())
        m[f"{st}_bias_p"] = float(err.mean())
        m[f"{st}_bag_sd_p"] = float(g["s_hat_sd"].mean() * (K - 1))     # bag-to-bag spread within a passage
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
    n_groups = int(scores.loc[scores["set"] == "train", "passage"].nunique())
    m["steps_per_epoch"] = n_groups * cfg["bags"]["bags_per_group"] // cfg["training"]["batch_size"]
    if "best_epoch" in m: m["steps_to_best"] = m["steps_per_epoch"] * m["best_epoch"]
    return m


def finish_run(run_dir: Path, project_root: Path) -> dict:
    with open(run_dir / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with contextlib.redirect_stdout(io.StringIO()):
        scores = score_run(run_dir, project_root)
    m = run_metrics(run_dir, scores, cfg)
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    return m


# -- Results collection ---------------------------------------------------------
def iter_run_dirs(root: Path):
    seen = set()
    for pat in ("bs*_bpg*_batch*/seed*/ho*", "fs_*_bs*_bpg*_batch*/seed*/ho*"):
        for d in sorted(root.glob(pat)):
            if d not in seen:
                seen.add(d)
                yield d


def collect_runs(root: Path):
    rows, traj = [], []
    for d in iter_run_dirs(root):
        mpath = d / "metrics.json"
        if not mpath.exists():
            continue
        seed, held, cname = int(d.parent.name.replace("seed", "")), d.name.replace("ho", ""), d.parent.parent.name
        fs, bs, bpg, batch = parse_config_name(cname)
        ident = {"config": cname, "feature_set": fs, "bag_size": bs, "bags_per_group": bpg,
                 "batch_size": batch, "seed": seed, "held_out_line": held}
        rows.append({**ident, **json.loads(mpath.read_text(encoding="utf-8"))})
        if (d / "passage_scores.csv").exists():
            t = pd.read_csv(d / "passage_scores.csv", dtype={"held_out_line": str, "cell_line": str})
            traj.append(t.assign(config=cname, feature_set=fs, seed=seed))
    return pd.DataFrame(rows), (pd.concat(traj, ignore_index=True) if traj else pd.DataFrame())


def aggregate(root: Path, rank_by: str = RANK_BY):
    runs, traj = collect_runs(root)
    if runs.empty:
        print("No finished runs with metrics.json found.")
        return None
    runs.sort_values(["config", "seed", "held_out_line"]).to_csv(root / "runs.csv", index=False)
    if not traj.empty:
        traj.to_csv(root / "passage_scores.csv", index=False)

    metric_cols = [c for c in runs.columns if c not in KEYS + ["seed", "held_out_line"] and pd.api.types.is_numeric_dtype(runs[c])]
    out = []
    for cfg_key, g in runs.groupby(KEYS):
        row = dict(zip(KEYS, cfg_key))
        row.update(n_runs=len(g), n_seeds=g["seed"].nunique(), n_lines=g["held_out_line"].nunique())
        for c in metric_cols:
            per_seed = g.groupby("seed")[c].mean()               # average held-out lines within a seed
            per_line = g.groupby("held_out_line")[c].mean()      # average seeds within a held-out line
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

    show = [c for c in ["rank", "config", "feature_set", "n_runs", f"{rank_by}_mean", f"{rank_by}_sd_seeds",
                        "innerval_mae_p_mean", "heldout_rho_mean", "heldout_mae_p_mean", "best_epoch_mean"] if c in agg.columns]
    print(f"\nAggregate (ranked by {rank_by}, inner-validation wells; held-out columns are for reporting only):")
    print(agg[show].head(24).round(3).to_string(index=False))
    print(f"\nWrote {root / 'runs.csv'}, {root / 'aggregate.csv'} and {root / 'passage_scores.csv'}")
    return agg


# -- Preflight -----------------------------------------------------------------
def preflight(project_root: Path):
    """Fail before any training if src/ lacks inner validation or the scoring helpers."""
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    problems = []
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            from src.dataset import load_processed, load_scalers, apply_scalers      # noqa: F401
            from src.evaluate import predict_group_age_score                          # noqa: F401
            from src.model import build_model                                         # noqa: F401
            from src.utils import get_device, resolve_block_weights, resolve_model_dims, filter_features  # noqa: F401
    except Exception as e:
        problems.append(f"scoring imports failed: {e!r}")
    for rel in ("src/train.py", "src/dataset.py"):
        if "inner_val" not in (project_root / rel).read_text(encoding="utf-8", errors="ignore"):
            problems.append(f"{rel} has no inner-validation support: checkpoints would be selected on the held-out line")
    if problems:
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=project_root, capture_output=True, text=True).stdout.strip()
        sys.exit("Preflight failed, nothing was run:\n  - " + "\n  - ".join(problems) +
                 f"\nCurrent git branch: {branch or 'unknown'}.")


# -- Main ------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="MILAgeScore per-passage LOCO ablation runner")
    ap.add_argument("--base-config", default=BASE_CONFIG)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--name", default=None, help="Study folder name")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="bag / init / inner-validation-well seeds")
    ap.add_argument("--held-out", nargs="+", default=HELD_OUT, help="held-out cell lines")
    ap.add_argument("--rank-by", default=RANK_BY)
    ap.add_argument("--resume", action="store_true", help="Skip runs that have a .done marker")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stop-on-error", action="store_true")
    ap.add_argument("--aggregate", action="store_true", help="Only (re)build runs.csv / aggregate.csv / passage_scores.csv")
    ap.add_argument("--rescore", action="store_true", help="Recompute passage scores and metrics from saved checkpoints")
    ap.add_argument("--wandb", default="online", choices=["online", "offline", "disabled"])
    ap.add_argument("--only-bag-sizes", type=int, nargs="+", default=None)
    ap.add_argument("--only-bags-per-group", type=int, nargs="+", default=None)
    ap.add_argument("--only-batch-sizes", type=int, nargs="+", default=None)
    ap.add_argument("--feature-sets", nargs="+", choices=VALID_FEATURE_SETS, default=None,
                    help="Run feature-block ablation across subsets (e.g. both manual latent morph morph_latent)")
    ap.add_argument("--configs-from", default=None, help="aggregate.csv from a previous study; restrict grid to its top-k configs")
    ap.add_argument("--top-k", type=int, default=4)
    args = ap.parse_args()

    project_root = Path(__file__).resolve().parent
    base_path = Path(args.base_config)
    if not base_path.is_absolute():
        base_path = project_root / base_path
    with open(base_path, encoding="utf-8") as f:
        base = yaml.safe_load(f)

    root_parent = project_root / args.root
    study = args.name
    if study is None and (args.resume or args.aggregate or args.rescore):
        study = latest_study(root_parent)
        if study:
            print(f"Using latest study '{study}'")
    if study is None:
        study = f"loco_{datetime.now():%Y%m%d_%H%M%S}"
    root = (root_parent / study).resolve()
    root.mkdir(parents=True, exist_ok=True)

    preflight(project_root)

    if args.rescore:
        for d in iter_run_dirs(root):
            if (d / ".done").exists():
                m = finish_run(d, project_root)
                print(f"rescored {d.relative_to(root)}: held-out rho {m['heldout_rho']:.3f}, MAE {m['heldout_mae_p']:.2f} passages")
    if args.aggregate or args.rescore:
        aggregate(root, args.rank_by)
        return

    processed = Path(str(base["data"]["processed_dir"]))
    processed = processed if processed.is_absolute() else project_root / processed
    if not (processed / "labels.csv").exists() and not args.dry_run:
        sys.exit(f"{processed} not found. Run prepare_data.py first.")

    if args.configs_from:
        prev = pd.read_csv(args.configs_from).sort_values("rank").head(args.top_k)
        base_configs = [parse_config_name(c)[1:] for c in prev["config"]]
        print(f"Restricting to top-{args.top_k} configs from {args.configs_from}:")
        for c in prev["config"]:
            print("  ", c)
    else:
        base_configs = list(itertools.product(args.only_bag_sizes or BAG_SIZES, args.only_bags_per_group or BAGS_PER_GROUP,
                                              args.only_batch_sizes or BATCH_SIZES))

    fs_list = args.feature_sets if args.feature_sets else [None]
    subset_map = resolve_feature_subset_files(processed, root, args.feature_sets) if (args.feature_sets and not args.dry_run) else {}
    configs = [(fs, bs, bpg, batch) for fs in fs_list for (bs, bpg, batch) in base_configs]
    grid = [(c, s, h) for c in configs for s in args.seeds for h in args.held_out]

    with open(root / "ablation_config.json", "w", encoding="utf-8") as f:
        json.dump({"wandb_project": WANDB_PROJECT, "base_config": str(base_path), "processed_dir": str(processed),
                   "feature_sets": args.feature_sets or [base["data"].get("feature_set", "both")],
                   "configs": [config_name(bs, bpg, batch, fs) for (fs, bs, bpg, batch) in configs],
                   "seeds": args.seeds, "held_out": args.held_out, "val_bags_per_group": VAL_BAGS_PER_GROUP,
                   "rank_by": args.rank_by, "n_runs": len(grid)}, f, indent=2)

    print(f"Study folder : {root}")
    print(f"Data         : {processed}")
    print(f"Feature sets : {args.feature_sets or [base['data'].get('feature_set', 'both')]}")
    print(f"Validation   : LOCO, held-out lines {args.held_out}, checkpoint selected on inner-validation wells")
    print(f"Configs x seeds x lines : {len(configs)} x {len(args.seeds)} x {len(args.held_out)} = {len(grid)} runs\n")

    env = os.environ.copy()
    env.update(PYTHONIOENCODING="utf-8", PYTHONUTF8="1", WANDB_MODE=args.wandb)

    n_ok = n_fail = n_skip = 0
    t_study = time.time()
    log_path = root / "run_log.csv"
    new_log = not log_path.exists()
    log_f = open(log_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(log_f)
    if new_log:
        writer.writerow(["config", "feature_set", "seed", "held_out_line", "status", "return_code", "minutes"])

    try:
        for i, ((fs, bag_size, bpg, batch), seed, held) in enumerate(grid, 1):
            cname = config_name(bag_size, bpg, batch, fs)
            eff_fs = fs or base["data"].get("feature_set", "both")
            run_name = f"{cname}_s{seed}_ho{held}"
            run_dir = root / cname / f"seed{seed}" / f"ho{held}"
            done = run_dir / ".done"
            tag = f"[{i}/{len(grid)}] {run_name}"

            if args.resume and done.exists():
                print(f"{tag} -> skipped (already done)")
                n_skip += 1
                continue

            cmd = [sys.executable, str(project_root / MAIN_SCRIPT), "--config", str(run_dir / "config.yaml"), "--mode", "train"]
            print(f"{tag}\n  {' '.join(cmd)}")
            if args.dry_run:
                continue

            if run_dir.exists():
                shutil.rmtree(run_dir)
            run_dir.mkdir(parents=True)
            cfg = build_run_config(base, bag_size, bpg, batch, seed, held, run_dir, run_name, study, project_root,
                                   feature_set=fs, subset_map=subset_map)
            with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)

            run_env = dict(env, WANDB_RUN_GROUP=f"{study}/{cname}")
            t0 = time.time()
            with open(run_dir / "stdout.log", "w", encoding="utf-8") as log:
                proc = subprocess.run(cmd, cwd=project_root, env=run_env, stdout=log, stderr=subprocess.STDOUT)
            status, msg = "failed", f"return code {proc.returncode}"
            if proc.returncode == 0:
                try:
                    m = finish_run(run_dir, project_root)
                    done.touch()
                    status = "ok"
                    msg = (f"inner-val MAE {m.get('innerval_mae', float('nan')):.3f} | held-out rho {m['heldout_rho']:.3f}, "
                           f"MAE {m['heldout_mae_p']:.2f} passages | best epoch {m.get('best_epoch', '?')}")
                except Exception as ex:
                    status, msg = "score_failed", repr(ex)
            minutes = (time.time() - t0) / 60
            if status == "ok":
                n_ok += 1
                print(f"  -> OK ({minutes:.1f} min)  {msg}")
            else:
                n_fail += 1
                print(f"  -> {status.upper()} ({minutes:.1f} min): {msg}\n     See: {run_dir / 'stdout.log'}")

            writer.writerow([cname, eff_fs, seed, held, status, proc.returncode, f"{minutes:.2f}"])
            log_f.flush()
            if status != "ok" and args.stop_on_error:
                print("Stopping on error.")
                break
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run with --resume to continue.")
    finally:
        log_f.close()

    print(f"\nFinished: {n_ok} ok, {n_fail} failed, {n_skip} skipped in {(time.time() - t_study) / 60:.1f} min")
    if not args.dry_run:
        aggregate(root, args.rank_by)


if __name__ == "__main__":
    main()
