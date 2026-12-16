"""
src/model.py

MILAgeScore model architecture with configurable encoder, pooling, and ordinal head.

Backward compatibility: all new config flags default to the original architecture
(MLP InstanceEncoder with trailing LayerNorm, unbiased gated softmax attention with
dropout, and 2-layer MLP CORNHead) so existing configs and checkpoints load unchanged.

Reference:
    Ilse M, Tomczak J, Welling M. Attention-based deep multiple instance
    learning. ICML 2018. https://proceedings.mlr.press/v80/ilse18a/ilse18a.pdf
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.scoring import rank_from_logits, score_from_logits


# ── Optional Sparse Input Feature Gate ─────────────────────────────────────────
class FeatureGate(nn.Module):
    """Learnable per-feature sigmoid gate m = sigmoid(alpha) in (0, 1)^D."""

    def __init__(self, in_features: int, init_logit: float = 2.0):
        super().__init__()
        self.logits = nn.Parameter(torch.full((in_features,), float(init_logit)))

    def gates(self) -> torch.Tensor:
        return torch.sigmoid(self.logits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gates()


# ── Instance Encoder ───────────────────────────────────────────────────────────
class InstanceEncoder(nn.Module):
    """
    Encodes each cell's feature vector into a fixed-size embedding (weight-shared
    across all instances in a bag).

    encoder_type:
      'mlp'   : Linear -> LayerNorm -> GELU -> Dropout -> Linear [-> LayerNorm]
      'geglu' : Linear(D, 2H) -> GELU(a) * b -> LayerNorm -> Dropout -> Linear(H, M) [-> LayerNorm]
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 256,
        embedding_dim: int = 128,
        dropout: float = 0.3,
        encoder_type: str = "mlp",
        output_norm: bool = True,
    ):
        super().__init__()
        self.encoder_type = encoder_type.lower()
        self.output_norm = bool(output_norm)

        if self.encoder_type == "mlp":
            layers: list[nn.Module] = [
                nn.Linear(in_features, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, embedding_dim),
            ]
            if self.output_norm:
                layers.append(nn.LayerNorm(embedding_dim))
            self.encoder = nn.Sequential(*layers)
        elif self.encoder_type == "geglu":
            self.in_proj = nn.Linear(in_features, 2 * hidden_dim)
            self.hidden_norm = nn.LayerNorm(hidden_dim)
            self.dropout = nn.Dropout(dropout)
            self.out_proj = nn.Linear(hidden_dim, embedding_dim)
            self.out_norm = nn.LayerNorm(embedding_dim) if self.output_norm else nn.Identity()
        else:
            raise ValueError(f"Unknown encoder_type '{encoder_type}'. Expected 'mlp' or 'geglu'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        flat = x.reshape(B * N, D)
        if self.encoder_type == "mlp":
            h = self.encoder(flat)
        else:
            a, b = self.in_proj(flat).chunk(2, dim=-1)
            u = self.dropout(self.hidden_norm(F.gelu(a) * b))
            h = self.out_norm(self.out_proj(u))
        return h.view(B, N, -1)


# ── Gated Attention / Prevalence-Aware MIL Aggregator ──────────────────────────
class AttentionMILAggregator(nn.Module):
    """
    Multiple-instance pooling layer.

    pooling:
      'attention'            : gated softmax attention (Ilse et al. 2018, Eq. 9)
      'mean'                 : unweighted mean pooling (returns uniform 1/N weights)
      'attention_prevalence' : gated softmax attention + prevalence scalar p_sel = mean(sigmoid(e_i)),
                               returning concat([z_sel, p_sel]) of dim (embedding_dim + 1)
      'sigmoid_mean'         : unnormalised sigmoid-gated mean z = (1/N) * sum_i sigmoid(e_i) * h_i,
                               preserving population prevalence linearly and returning gates g_i in (0, 1)
    """

    VALID_POOLING = {"attention", "mean", "attention_prevalence", "sigmoid_mean"}

    def __init__(
        self,
        embedding_dim: int = 128,
        attention_dim: int = 64,
        dropout: float = 0.25,
        pooling: str = "attention",
        attention_bias: bool = False,
        gate_bias_init: float = -1.0,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.pooling = pooling.lower()
        if self.pooling not in self.VALID_POOLING:
            raise ValueError(f"Invalid pooling '{pooling}'. Expected one of {sorted(self.VALID_POOLING)}.")
        if temperature <= 0.0:
            raise ValueError(f"attention_temperature must be > 0; got {temperature}.")

        self.temperature = float(temperature)
        self.out_dim = embedding_dim + 1 if self.pooling == "attention_prevalence" else embedding_dim

        if self.pooling == "mean":
            self.V = self.U = self.w = self.dropout = None
        else:
            self.V = nn.Linear(embedding_dim, attention_dim, bias=attention_bias)
            self.U = nn.Linear(embedding_dim, attention_dim, bias=attention_bias)
            self.w = nn.Linear(attention_dim, 1, bias=attention_bias)
            self.dropout = nn.Dropout(dropout)

            if attention_bias:
                nn.init.zeros_(self.V.bias)
                nn.init.constant_(self.U.bias, float(gate_bias_init))
                nn.init.zeros_(self.w.bias)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = h.shape

        if self.pooling == "mean":
            z = h.mean(dim=1)
            weights = torch.full((B, N), 1.0 / N, device=h.device, dtype=h.dtype)
            return z, weights

        gate = torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))
        scores = self.w(self.dropout(gate))                               # (B, N, 1)

        if self.pooling == "sigmoid_mean":
            gates = torch.sigmoid(scores / self.temperature)              # (B, N, 1)
            z = (gates * h).mean(dim=1)                                   # (B, M)
            return z, gates.squeeze(-1)

        weights = torch.softmax(scores / self.temperature, dim=1)         # (B, N, 1)
        z_sel = (weights * h).sum(dim=1)                                  # (B, M)

        if self.pooling == "attention_prevalence":
            p_sel = torch.sigmoid(scores).mean(dim=1)                     # (B, 1)
            return torch.cat([z_sel, p_sel], dim=-1), weights.squeeze(-1)

        return z_sel, weights.squeeze(-1)


# ── CORN Ordinal Head (MLP or Linear) ──────────────────────────────────────────
class CORNHead(nn.Module):
    """
    Rank-consistent ordinal regression output head using CORN (Shi et al. 2021).

    head_type:
      'mlp_corn'    : Linear -> LayerNorm -> GELU -> Dropout -> Linear(K-1)  (original)
      'linear_corn' : Linear(in_features, K-1)                               (Ilse et al. fc-1)
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 64,
        num_classes: int = 27,
        dropout: float = 0.3,
        head_type: str = "mlp_corn",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.head_type = head_type.lower()
        self.scoring_mode = "corn"

        if self.head_type == "mlp_corn":
            self.head = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes - 1),
            )
        elif self.head_type == "linear_corn":
            self.head = nn.Linear(in_features, num_classes - 1)
        else:
            raise ValueError(f"Invalid CORN head_type '{head_type}'. Expected 'mlp_corn' or 'linear_corn'.")

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(z)

    def predict_rank(self, logits: torch.Tensor) -> torch.Tensor:
        return rank_from_logits(logits, mode="corn")

    def predict_score(self, logits: torch.Tensor) -> torch.Tensor:
        return score_from_logits(logits, self.num_classes, mode="corn")


# ── CORAL Shared-Slope Ordinal Head ────────────────────────────────────────────
class CORALHead(nn.Module):
    """
    Shared-slope rank-consistent ordinal head (Cao et al. 2020):
        logit_k = w^T z + b_k,   b_0 >= b_1 >= ... >= b_{K-2}.

    Monotone bias parameterisation guarantees P(Y >= 1) >= ... >= P(Y >= K-1)
    at every step and forces a single linear ageing axis w in bag-embedding space.
    Pair with CORALLoss (training.loss_type='coral' or automatic from head_type='coral').
    """

    def __init__(self, in_features: int, num_classes: int = 11):
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2; got {num_classes}.")
        self.num_classes = num_classes
        self.head_type = "coral"
        self.scoring_mode = "coral"

        self.fc = nn.Linear(in_features, 1, bias=False)
        n_bounds = num_classes - 1
        if n_bounds == 1:
            self.bias_0 = nn.Parameter(torch.zeros(1))
            self.register_parameter("bias_deltas", None)
        else:
            # Initialise biases linearly from +1.0 to -1.0 (avoid initial sigmoid saturation)
            step = 2.0 / (n_bounds - 1)
            raw_delta = math.log(math.expm1(step))
            self.bias_0 = nn.Parameter(torch.tensor([1.0]))
            self.bias_deltas = nn.Parameter(torch.full((n_bounds - 1,), raw_delta))

    def ordered_biases(self) -> torch.Tensor:
        if self.bias_deltas is None:
            return self.bias_0
        steps = F.softplus(self.bias_deltas)
        return torch.cat([self.bias_0, self.bias_0 - torch.cumsum(steps, dim=0)], dim=0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc(z) + self.ordered_biases().unsqueeze(0)

    def predict_rank(self, logits: torch.Tensor) -> torch.Tensor:
        return rank_from_logits(logits, mode="coral")

    def predict_score(self, logits: torch.Tensor) -> torch.Tensor:
        return score_from_logits(logits, self.num_classes, mode="coral")


# ── Full MILAgeScore Model ─────────────────────────────────────────────────────
class MILAgeScoreModel(nn.Module):
    """
    Full MIL ordinal age scoring model.

    Pipeline:
        bag (B, N, D_in)
            [-> FeatureGate -> input Dropout]
            -> InstanceEncoder        -> (B, N, embedding_dim)
            -> AttentionMILAggregator -> (B, agg_out_dim), (B, N) instance weights
            -> CORNHead / CORALHead   -> (B, num_classes - 1) logits
    """

    def __init__(
        self,
        in_features: int,
        encoder_hidden: int = 256,
        embedding_dim: int = 128,
        attention_dim: int = 64,
        head_hidden: int = 64,
        num_classes: int = 27,
        dropout_encoder: float = 0.3,
        dropout_attention: float = 0.25,
        dropout_head: float = 0.3,
        pooling: str = "attention",
        encoder_type: str = "mlp",
        encoder_output_norm: bool = True,
        attention_bias: bool = False,
        attention_gate_bias_init: float = -1.0,
        attention_temperature: float = 1.0,
        head_type: str = "mlp_corn",
        input_dropout: float = 0.0,
        feature_gate: bool = False,
        feature_gate_init: float = 2.0,
    ):
        super().__init__()
        self.pooling = pooling.lower()
        self.encoder_type = encoder_type.lower()
        self.head_type = head_type.lower()
        self.scoring_mode = "coral" if self.head_type == "coral" else "corn"

        self.feature_gate = FeatureGate(in_features, init_logit=feature_gate_init) if feature_gate else None
        self.input_dropout = nn.Dropout(input_dropout) if input_dropout > 0.0 else None

        self.encoder = InstanceEncoder(
            in_features=in_features,
            hidden_dim=encoder_hidden,
            embedding_dim=embedding_dim,
            dropout=dropout_encoder,
            encoder_type=self.encoder_type,
            output_norm=encoder_output_norm,
        )

        self.aggregator = AttentionMILAggregator(
            embedding_dim=embedding_dim,
            attention_dim=attention_dim,
            dropout=dropout_attention,
            pooling=self.pooling,
            attention_bias=attention_bias,
            gate_bias_init=attention_gate_bias_init,
            temperature=attention_temperature,
        )

        head_in = self.aggregator.out_dim
        if self.head_type == "coral":
            self.corn_head = CORALHead(in_features=head_in, num_classes=num_classes)
        else:
            self.corn_head = CORNHead(
                in_features=head_in,
                hidden_dim=head_hidden,
                num_classes=num_classes,
                dropout=dropout_head,
                head_type=self.head_type,
            )

    def feature_gate_values(self) -> torch.Tensor | None:
        return self.feature_gate.gates() if self.feature_gate is not None else None

    def forward(self, bag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = bag
        if self.feature_gate is not None:
            x = self.feature_gate(x)
        if self.input_dropout is not None:
            x = self.input_dropout(x)
        h = self.encoder(x)
        z, attn = self.aggregator(h)
        logits = self.corn_head(z)
        return logits, attn

    def predict_score(self, bag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if bag.dim() == 2:
            bag = bag.unsqueeze(0)
        self.eval()
        with torch.no_grad():
            logits, attn = self.forward(bag)
        return self.corn_head.predict_score(logits), attn


# ── Model factory ──────────────────────────────────────────────────────────────
def build_model(cfg: dict, in_features: int, num_classes: int) -> MILAgeScoreModel:
    """Instantiate MILAgeScoreModel from cfg['model']."""
    m = cfg["model"]

    model = MILAgeScoreModel(
        in_features=in_features,
        encoder_hidden=m.get("encoder_hidden", 256),
        embedding_dim=m.get("embedding_dim", 128),
        attention_dim=m.get("attention_dim", 64),
        head_hidden=m.get("head_hidden", 64),
        num_classes=num_classes,
        dropout_encoder=m.get("dropout_encoder", 0.3),
        dropout_attention=m.get("dropout_attention", 0.25),
        dropout_head=m.get("dropout_head", 0.3),
        pooling=m.get("pooling", "attention"),
        encoder_type=m.get("encoder_type", "mlp"),
        encoder_output_norm=m.get("encoder_output_norm", True),
        attention_bias=m.get("attention_bias", False),
        attention_gate_bias_init=m.get("attention_gate_bias_init", -1.0),
        attention_temperature=m.get("attention_temperature", 1.0),
        head_type=m.get("head_type", "mlp_corn"),
        input_dropout=m.get("input_dropout", 0.0),
        feature_gate=m.get("feature_gate", False),
        feature_gate_init=m.get("feature_gate_init", 2.0),
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    head_desc = (
        f"CORAL({model.aggregator.out_dim} -> 1 + {num_classes - 1} biases)"
        if model.head_type == "coral"
        else f"Linear({model.aggregator.out_dim} -> {num_classes - 1})"
        if model.head_type == "linear_corn"
        else f"MLP({model.aggregator.out_dim} -> {m.get('head_hidden', 64)} -> {num_classes - 1})"
    )
    print(f"\nMILAgeScoreModel built:")
    print(f"  in_features   : {in_features}  (feature_gate={bool(m.get('feature_gate', False))}, input_dropout={m.get('input_dropout', 0.0)})")
    print(f"  num_classes   : {num_classes}  (scoring_mode={model.scoring_mode})")
    print(f"  Parameters    : {n_params:,}")
    print(f"  Architecture  :")
    print(f"    InstanceEncoder    : {model.encoder_type} {in_features} -> {m.get('encoder_hidden', 256)} -> {m.get('embedding_dim', 128)} (output_norm={m.get('encoder_output_norm', True)})")
    print(f"    Aggregator         : pooling={model.pooling}, attention_dim={m.get('attention_dim', 64)}, bias={m.get('attention_bias', False)}, out_dim={model.aggregator.out_dim}")
    print(f"    OrdinalHead        : {model.head_type} {head_desc}")

    return model
