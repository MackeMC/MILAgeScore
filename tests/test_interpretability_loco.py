"""End-to-end verification of scripts/run_interpretability_loco.py on synthetic arm5_geglu LOCO checkpoints."""
import json, pickle, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.losses import OrdinalLabelEncoder
from src.model import build_model


def _make_synthetic_study(tmp_path: Path):
    """Build a minimal 52-feature P5-P15 dataset + 2-seed x 2-line frozen arm5_geglu checkpoints."""
    rng = np.random.default_rng(7)
    pdir = tmp_path / "processed_reduced_p05_15"
    pdir.mkdir(parents=True)

    morph_cols = ["Area", "Perimeter", "Eccentricity", "Circularity", "MinAxisLength", "MaxAxisLength", "AspectRatio", "Extent"]
    inten_cols = ["mean_1", "mean_3", "mean_12", "mean_14", "rawIntDen_1", "rawIntDen_12", "rawIntDen_14"]
    ratio_cols = ["ratio1", "ratio10"]
    tex_cols   = [f"std_{c}" for c in (1, 3, 12, 14)] + [f"skew_{c}" for c in (1, 2, 4, 12, 14)] + [f"var_20per_{c}" for c in (3, 12, 14)] + [f"var_40per_{c}" for c in (1, 2, 5)] + [f"kurt_20per_{c}" for c in (1, 2, 3, 5, 12, 14)] + [f"kurt_40per_{c}" for c in (1, 2)]
    manual_cols = morph_cols + inten_cols + ratio_cols + tex_cols          # 40
    latent_cols = [f"latent_{i}" for i in range(12)]                       # 12

    rows_lab, fm_parts, fl_parts = [], [], []
    for line in (1, 2):
        p_arrest = 15.0 if line == 1 else 18.0
        for p in range(5, 16):
            frac = (p - 5.0) / (p_arrest - 5.0)
            for wi in range(3):
                n_w = int(rng.integers(25, 45))
                w_name = f"L{line}_P{p:02d}_R{wi+1:02d}-C{p:02d}.tif"
                xm = rng.normal(0.0, 1.0, size=(n_w, len(manual_cols))).astype(np.float32)
                xl = rng.normal(0.0, 1.0, size=(n_w, len(latent_cols))).astype(np.float32)
                # Inject real ageing signal into spectral + area features
                xm[:, 0] += 1.4 * frac                   # Area
                xm[:, 8] += 2.2 * frac                   # mean_1
                xm[:, 10] += 1.8 * frac                  # mean_12
                xm[:, 15] -= 1.6 * frac                  # ratio1
                fm_parts.append(xm); fl_parts.append(xl)
                s_val = (p - 5.0) / 10.0
                for _ in range(n_w):
                    rows_lab.append({"cell_line": line, "passage": p, "well_name": w_name, "s": s_val})

    labels = pd.DataFrame(rows_lab)
    fm = np.vstack(fm_parts); fl = np.vstack(fl_parts)
    np.save(pdir / "features_manual.npy", fm)
    np.save(pdir / "features_latent.npy", fl)
    labels.to_csv(pdir / "labels.csv", index=False)
    pickle.dump(manual_cols, open(pdir / "manual_cols.pkl", "wb"))
    pickle.dump(latent_cols, open(pdir / "latent_cols.pkl", "wb"))

    # Save fallback scalers in pdir
    sm = StandardScaler().fit(fm); sl = StandardScaler().fit(fl)
    pickle.dump(sm, open(pdir / "scaler_manual.pkl", "wb"))
    pickle.dump(sl, open(pdir / "scaler_latent.pkl", "wb"))

    base_cfg = yaml.safe_load((REPO / "config" / "config_geglu_final.yaml").read_text(encoding="utf-8"))
    encoder = OrdinalLabelEncoder(labels["s"].to_numpy())
    study_dir = tmp_path / "geglu_modality_loco"
    cfg_dir = study_dir / "fs_both_bs050_bpg0200_batch064"

    for seed in (0, 1):
        for ho in (1, 2):
            run_dir = cfg_dir / f"seed{seed}" / f"ho{ho}"
            (run_dir / "checkpoints").mkdir(parents=True)
            (run_dir / "logs" / "scalers").mkdir(parents=True)
            cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
            cfg["data"]["processed_dir"] = str(pdir)
            cfg["data"]["feature_set"] = "both"
            cfg["bags"]["cells_per_bag"] = 20
            cfg["bags"]["random_seed"] = seed
            cfg["validation"]["held_out_line"] = str(ho)
            cfg["outputs"]["checkpoint_dir"] = str(run_dir / "checkpoints")
            cfg["outputs"]["log_dir"] = str(run_dir / "logs")
            cfg["training"]["force_cpu"] = True

            tr_mask = (labels["cell_line"] != ho).to_numpy()
            pickle.dump(StandardScaler().fit(fm[tr_mask]), open(run_dir / "logs" / "scalers" / "scaler_manual.pkl", "wb"))
            pickle.dump(StandardScaler().fit(fl[tr_mask]), open(run_dir / "logs" / "scalers" / "scaler_latent.pkl", "wb"))

            torch.manual_seed(10 * seed + ho)
            model = build_model(cfg, in_features=52, num_classes=encoder.num_classes)
            torch.save({"model_state": model.state_dict(), "cfg": cfg, "encoder": encoder, "epoch": 10, "val_metrics": {}},
                       run_dir / "checkpoints" / f"run_s{seed}_ho{ho}_best.pt")

    return study_dir


def test_interpretability_runner_end_to_end(tmp_path):
    study_dir = _make_synthetic_study(tmp_path)
    out_dir = study_dir / "interpretability_both"
    cmd = [
        sys.executable, str(REPO / "scripts" / "run_interpretability_loco.py"),
        "--study-dir", str(study_dir), "--feature-set", "both",
        "--n-ig-bags", "4", "--n-ig-steps", "32", "--n-attn-bags", "12", "--n-well-bags", "6",
        "--device", "cpu",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Runner failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    expected = [
        "ig_feature_summary.csv", "ig_passage_feature.csv", "attention_bag_summary.csv",
        "attention_cell_drivers.csv", "attention_cell_stability.csv", "well_confound_audit.csv",
        "density_adjusted_trajectories.csv", "session_confound_features.csv",
        "confound_summary.csv", "run_metadata.json",
    ]
    for fn in expected:
        assert (out_dir / fn).exists(), f"Missing output file: {fn}"

    meta = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert len(meta["runs"]) == 4
    # Midpoint Riemann IG completeness should hold tightly in passage units
    max_err = max(r["ig_completeness_err_max"] for r in meta["runs"])
    assert max_err < 5e-2, f"IG completeness error too large: {max_err}"

    ig_feat = pd.read_csv(out_dir / "ig_feature_summary.csv")
    assert ig_feat["feature"].nunique() == 52
    assert ig_feat["mean_abs_ig_p"].notna().all()

    conf_sum = pd.read_csv(out_dir / "confound_summary.csv")
    assert set(conf_sum["held_out_line"]) == {1, 2}
    assert conf_sum["mae_raw_vs_p18"].notna().all()
