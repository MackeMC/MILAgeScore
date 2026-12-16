"""Unit & end-to-end smoke tests for the architecture ablation flags and runner."""
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import run_arch_ablation_loco as runner
from src.dataset import CellBagDataset
from src.explain import extract_attention_weights
from src.losses import ContinuousAgeLoss, CORALLoss, OrdinalLabelEncoder, build_loss
from src.model import CORALHead, build_model
from src.scoring import (
    expected_rank_from_logits,
    expected_rank_from_logits_diff,
    probs_from_logits,
    rank_from_logits,
    score_from_logits,
    scoring_mode_from_model,
)


def _cfg_for_arm(arm: str, pooling_override=None, head_override=None) -> dict:
    mp, tp, bp = runner.arm_patch(arm, pooling_override=pooling_override, head_override=head_override)
    return {"model": mp, "training": tp, "bags": bp}


def test_legacy_state_dict_keys_preserved():
    """Default config must keep exact legacy parameter names so old checkpoints load cleanly."""
    cfg = {"model": {"encoder_hidden": 32, "embedding_dim": 64, "attention_dim": 64, "head_hidden": 64,
                     "dropout_encoder": 0.3, "dropout_attention": 0.25, "dropout_head": 0.3}}
    model = build_model(cfg, in_features=42, num_classes=11)
    expected_keys = {
        "encoder.encoder.0.weight", "encoder.encoder.0.bias", "encoder.encoder.1.weight", "encoder.encoder.1.bias",
        "encoder.encoder.4.weight", "encoder.encoder.4.bias", "encoder.encoder.5.weight", "encoder.encoder.5.bias",
        "aggregator.V.weight", "aggregator.U.weight", "aggregator.w.weight",
        "corn_head.head.0.weight", "corn_head.head.0.bias", "corn_head.head.1.weight", "corn_head.head.1.bias",
        "corn_head.head.4.weight", "corn_head.head.4.bias",
    }
    assert set(model.state_dict().keys()) == expected_keys
    assert scoring_mode_from_model(model) == "corn"
    assert model.feature_gate_values() is None


@pytest.mark.parametrize("D,expected_params", [
    (42, {"arm0_baseline": 16874, "arm1_mean": 2482, "arm2_clean_softmax": 3095, "arm3a_softmax_prev": 3105,
          "arm3b_sigmoid_mean": 3095, "arm4_coral": 2879, "arm5_geglu": 4471, "arm6_feat_gate": 3137,
          "arm5a_geglu_ln": 4519, "arm5b_geglu_ln_wd1e3": 4519, "arm5c_geglu_ln_gate": 4561}),
    (52, {"arm0_baseline": 17194, "arm1_mean": 2802, "arm2_clean_softmax": 3415, "arm3a_softmax_prev": 3425,
          "arm3b_sigmoid_mean": 3415, "arm4_coral": 3199, "arm5_geglu": 5111, "arm6_feat_gate": 3467,
          "arm5a_geglu_ln": 5159, "arm5b_geglu_ln_wd1e3": 5159, "arm5c_geglu_ln_gate": 5211}),
])
def test_all_arms_param_counts_and_gradients(D, expected_params):
    K = 11
    labels_df = pd.DataFrame({"s": np.linspace(0.0, 1.0, K)})
    bags = torch.randn(4, 20, D)
    s_labels = torch.tensor([0.0, 0.3, 0.7, 1.0], dtype=torch.float32)

    for arm in runner.ALL_ARMS:
        cfg = _cfg_for_arm(arm)
        model = build_model(cfg, in_features=D, num_classes=K)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert n_params == expected_params[arm], f"{arm} D={D}: got {n_params}, expected {expected_params[arm]}"

        criterion, _ = build_loss(labels_df, cfg)
        logits, attn = model(bags)
        assert logits.shape == (4, K - 1)
        assert attn.shape == (4, 20)

        pooling = cfg["model"]["pooling"]
        if pooling in ("attention", "attention_prevalence", "mean"):
            assert torch.allclose(attn.sum(dim=1), torch.ones(4), atol=1e-5)
        else:
            assert (attn >= 0.0).all() and (attn <= 1.0).all()

        loss, comp = criterion(logits, s_labels, feature_gates=model.feature_gate_values())
        assert torch.isfinite(loss)
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"{arm}: missing grad for {name}"
            assert torch.isfinite(p.grad).all(), f"{arm}: non-finite grad for {name}"


def test_coral_monotonicity_and_scoring():
    K = 11
    head = CORALHead(in_features=24, num_classes=K)
    biases = head.ordered_biases()
    assert biases.shape == (K - 1,)
    assert (biases[:-1] >= biases[1:]).all()

    z = torch.randn(8, 24)
    logits = head(z)
    probs = probs_from_logits(logits, mode="coral")
    assert probs.shape == (8, K)
    assert (probs >= -1e-6).all()
    assert torch.allclose(probs.sum(dim=1), torch.ones(8), atol=1e-5)

    # Survival probabilities must be non-increasing
    surv = torch.sigmoid(logits)
    assert (surv[:, :-1] >= surv[:, 1:] - 1e-6).all()

    # Expected rank from survival sum must match sum_r r * P(Y=r)
    ranks = torch.arange(K, dtype=logits.dtype)
    er_from_probs = (probs * ranks).sum(dim=1)
    er_from_surv = expected_rank_from_logits(logits, mode="coral")
    assert torch.allclose(er_from_probs, er_from_surv, atol=1e-5)

    scores = score_from_logits(logits, K, mode="coral")
    assert torch.allclose(scores, er_from_surv / (K - 1), atol=1e-6)
    assert (scores >= 0.0).all() and (scores <= 1.0).all()

    # Discrete CORAL rank agrees with counting sigmoid(logits) > 0.5
    r_disc = rank_from_logits(logits, mode="coral")
    assert torch.equal(r_disc, (surv > 0.5).sum(dim=1))


@pytest.mark.parametrize("mode", ["corn", "coral"])
def test_continuous_age_loss_is_differentiable(mode):
    K = 11
    enc = OrdinalLabelEncoder(np.linspace(0.0, 1.0, K))
    loss_fn = ContinuousAgeLoss(enc, mode=mode)
    logits = torch.randn(6, K - 1, requires_grad=True)
    s_true = torch.tensor([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], dtype=torch.float32)

    val = loss_fn(logits, s_true)
    assert torch.isfinite(val)
    val.backward()
    assert logits.grad is not None
    assert logits.grad.abs().sum().item() > 0.0

    # Diff version matches no_grad version numerically
    with torch.no_grad():
        assert torch.allclose(
            expected_rank_from_logits_diff(logits, mode=mode),
            expected_rank_from_logits(logits, mode=mode),
            atol=1e-6,
        )


def test_loss_head_mismatch_raises_and_feature_gate_l1():
    K = 11
    labels_df = pd.DataFrame({"s": np.linspace(0.0, 1.0, K)})
    enc = OrdinalLabelEncoder(labels_df["s"].unique())

    with pytest.raises(ValueError):
        build_loss(labels_df, {"model": {"head_type": "coral"}, "training": {"loss_type": "corn"}})
    with pytest.raises(ValueError):
        build_loss(labels_df, {"model": {"head_type": "linear_corn"}, "training": {"loss_type": "coral"}})

    cfg = _cfg_for_arm("arm6_feat_gate")
    model = build_model(cfg, in_features=16, num_classes=K)
    criterion, _ = build_loss(labels_df, cfg)
    bags = torch.randn(4, 12, 16)
    s = torch.tensor([0.0, 0.3, 0.7, 1.0], dtype=torch.float32)

    logits, _ = model(bags)
    fg = model.feature_gate_values()
    loss, comp = criterion(logits, s, feature_gates=fg)
    assert abs(comp["loss/gate"] - float(fg.mean().item())) < 1e-5
    loss.backward()
    assert model.feature_gate.logits.grad is not None
    assert model.feature_gate.logits.grad.abs().sum().item() > 0.0

    # Check CORALLoss scale matches corn_loss order of magnitude (~ln(2) at zero logits)
    coral_l = CORALLoss(enc)(torch.zeros(4, K - 1), s)
    assert 0.5 < float(coral_l.item()) < 0.9


def test_deterministic_val_bags():
    rng = np.random.default_rng(7)
    n_cells = 120
    fm = rng.normal(size=(n_cells, 8)).astype(np.float32)
    fl = rng.normal(size=(n_cells, 4)).astype(np.float32)
    labels = pd.DataFrame({
        "cell_line": ["1"] * n_cells,
        "passage": [5] * 60 + [6] * 60,
        "well_name": [f"W{i % 3}" for i in range(n_cells)],
        "s": [0.0] * 60 + [1.0] * 60,
    })
    idx = np.arange(n_cells)

    ds_det = CellBagDataset(fm, fl, labels, idx, cells_per_bag=15, bags_per_group=5,
                            max_well_fraction=0.5, random_seed=0, deterministic=True)
    pass1 = [ds_det[i][0] for i in range(len(ds_det))]
    pass2 = [ds_det[i][0] for i in range(len(ds_det))]
    for a, b in zip(pass1, pass2):
        assert torch.equal(a, b)

    ds_sto = CellBagDataset(fm, fl, labels, idx, cells_per_bag=15, bags_per_group=5,
                            max_well_fraction=0.5, random_seed=0, deterministic=False)
    s1 = [ds_sto[i][0] for i in range(len(ds_sto))]
    s2 = [ds_sto[i][0] for i in range(len(ds_sto))]
    assert any(not torch.equal(a, b) for a, b in zip(s1, s2))


def _make_synthetic_processed(proc_dir: Path, n_manual=10, n_latent=6, passages=(5, 6, 7, 8)):
    proc_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    rows, fm_list, fl_list = [], [], []
    p_min, p_max = min(passages), max(passages)
    for line in ("1", "2"):
        for p in passages:
            s = (p - p_min) / (p_max - p_min)
            for w in range(3):
                n = 24
                # Inject a clean passage signal in first 2 manual & first 2 latent features
                fm = rng.normal(0.0, 1.0, size=(n, n_manual)).astype(np.float32)
                fl = rng.normal(0.0, 1.0, size=(n, n_latent)).astype(np.float32)
                fm[:, 0] += 1.5 * s
                fl[:, 0] += 1.2 * s
                fm_list.append(fm)
                fl_list.append(fl)
                for _ in range(n):
                    rows.append({"cell_line": line, "passage": p, "well_name": f"L{line}_P{p}_W{w}", "s": s})

    fm_all = np.vstack(fm_list)
    fl_all = np.vstack(fl_list)
    labels = pd.DataFrame(rows)
    np.save(proc_dir / "features_manual.npy", fm_all)
    np.save(proc_dir / "features_latent.npy", fl_all)
    labels.to_csv(proc_dir / "labels.csv", index=False)
    with open(proc_dir / "manual_cols.pkl", "wb") as f:
        pickle.dump([f"m{i}" for i in range(n_manual)], f)
    with open(proc_dir / "latent_cols.pkl", "wb") as f:
        pickle.dump([f"z{i}" for i in range(n_latent)], f)
    sm = StandardScaler().fit(fm_all)
    sl = StandardScaler().fit(fl_all)
    with open(proc_dir / "scaler_manual.pkl", "wb") as f:
        pickle.dump(sm, f)
    with open(proc_dir / "scaler_latent.pkl", "wb") as f:
        pickle.dump(sl, f)


def test_end_to_end_synthetic_loco_and_runner(tmp_path):
    """Run main.py + runner.finish_run + extract_attention_weights + aggregate across representative arms."""
    proc_dir = tmp_path / "processed"
    _make_synthetic_processed(proc_dir)

    base_cfg = {
        "data": {"processed_dir": str(proc_dir), "feature_set": "both", "grouping": {"mode": "individual"}},
        "bags": {"cells_per_bag": 12, "bags_per_group": 8, "val_bags_per_group": 4, "max_well_fraction": 0.5,
                 "deterministic_val_bags": True, "random_seed": 0},
        "model": dict(runner.COMPACT_BASE_MODEL),
        "training": {"epochs": 2, "batch_size": 8, "learning_rate": 5e-4, "weight_decay": 1e-2, "val_fraction": 0.2,
                     "patience": 5, "early_stop_min_delta": 1e-4, "scheduler_patience": 3, "min_lr": 1e-6,
                     "max_grad_norm": 1.0, "lambda_aux": 0.0, "lambda_feature_gate": 0.0, "force_cpu": True},
        "validation": {"scheme": "loco", "inner_val": True, "held_out_line": "2", "monitor_metric": "val/mae_s"},
        "evaluate": {"n_bag_samples": 4, "n_bag_samples_explain": 3, "skip_treatments": True, "checkpoint_path": None},
        "outputs": {"checkpoint_dir": "checkpoints", "log_dir": "logs", "figure_dir": "figures"},
        "wandb": {"project": "test", "run_name": "test", "tags": []},
    }

    study_root = tmp_path / "study"
    env = {"PATH": subprocess.os.environ.get("PATH", ""), "WANDB_MODE": "disabled"}

    for arm in ("arm0_baseline", "arm1_mean", "arm3a_softmax_prev", "arm3b_sigmoid_mean", "arm4_coral", "arm5_geglu", "arm5c_geglu_ln_gate", "arm6_feat_gate"):
        run_dir = study_root / arm / "seed0" / "ho2"
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg = runner.build_run_config(base_cfg, arm, seed=0, held_out="2", run_dir=run_dir,
                                      run_name=f"test_{arm}", study="test", project_root=PROJECT_ROOT)
        cfg_path = run_dir / "config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        res = subprocess.run([sys.executable, str(PROJECT_ROOT / "main.py"), "--config", str(cfg_path), "--mode", "train"],
                             cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True)
        assert res.returncode == 0, f"{arm} failed:\n{res.stdout}\n{res.stderr}"

        m = runner.finish_run(run_dir, PROJECT_ROOT)
        assert (run_dir / "metrics.json").exists()
        assert (run_dir / "passage_scores.csv").exists()
        assert (run_dir / "epochs.csv").exists()
        assert "innerval_mae_s" in pd.read_csv(run_dir / "epochs.csv").columns
        assert np.isfinite(m["heldout_mae_p"])
        assert np.isfinite(m["heldout_attn_eff_frac"])
        if arm == "arm1_mean":
            assert m["heldout_top25_minus_bot25_p"] == 0.0
        if arm == "arm3b_sigmoid_mean":
            assert "heldout_gate_mean" in m
        if arm in ("arm6_feat_gate", "arm5c_geglu_ln_gate"):
            assert (run_dir / "feature_gates.csv").exists()
            assert "n_gates_gt_05" in m

        # Verify explain.extract_attention_weights works with continuous score for CORN & CORAL
        ckpt = torch.load(sorted((run_dir / "checkpoints").glob("*_best.pt"))[0], map_location="cpu", weights_only=False)
        model = build_model(ckpt["cfg"], in_features=16, num_classes=ckpt["encoder"].num_classes)
        model.load_state_dict(ckpt["model_state"])
        dummy_feats = np.random.randn(30, 16).astype(np.float32)
        dummy_wells = np.array([f"W{i % 3}" for i in range(30)])
        ex = extract_attention_weights(model, dummy_feats, dummy_wells, ckpt["encoder"], torch.device("cpu"),
                                       cells_per_bag=12, n_bag_samples=3, max_well_fraction=0.5, random_seed=0)
        assert (ex["pred_scores"] >= 0.0).all() and (ex["pred_scores"] <= 1.0).all()

    agg = runner.aggregate(study_root)
    assert agg is not None and len(agg) == 8
    assert (study_root / "runs.csv").exists()
    assert (study_root / "aggregate.csv").exists()
    assert (study_root / "passage_scores.csv").exists()


def test_runner_dry_run_cli():
    res = subprocess.run([sys.executable, str(PROJECT_ROOT / "run_arch_ablation_loco.py"), "--dry-run"],
                         cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "8 arms x 3 seeds x 2 lines = 48 runs" in res.stdout
    for arm in runner.ARM_ORDER:
        assert arm in res.stdout

    res2 = subprocess.run([sys.executable, str(PROJECT_ROOT / "run_arch_ablation_loco.py"), "--dry-run",
                           "--arms", *runner.GEGLU_TUNE_ARMS],
                          cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    assert res2.returncode == 0, res2.stderr
    assert "3 arms x 3 seeds x 2 lines = 18 runs" in res2.stdout
    for arm in runner.GEGLU_TUNE_ARMS:
        assert arm in res2.stdout

    src = (PROJECT_ROOT / "run_arch_ablation_loco.py").read_text(encoding="utf-8")
    assert 'PYTHONIOENCODING="utf-8"' in src and 'PYTHONUTF8="1"' in src


def test_frozen_geglu_production_config():
    cfg_path = PROJECT_ROOT / "config" / "config_geglu_final.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    model = build_model(cfg, in_features=52, num_classes=11)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params == 5111

    mp, tp, _ = runner.arm_patch("arm5_geglu", pooling_override="attention")
    for key in ("encoder_type", "encoder_hidden", "embedding_dim", "encoder_output_norm", "pooling",
                "attention_dim", "attention_bias", "attention_gate_bias_init", "head_type",
                "feature_gate", "input_dropout", "dropout_encoder", "dropout_attention"):
        assert cfg["model"][key] == mp[key], f"Mismatch on model.{key}"
    assert cfg["training"]["learning_rate"] == tp["learning_rate"]
    assert cfg["training"]["weight_decay"] == tp["weight_decay"]
    assert cfg["validation"]["monitor_metric"] == "val/mae_s"
    assert cfg["bags"]["deterministic_val_bags"] is True

