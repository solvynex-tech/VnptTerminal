"""
strategy_ppo_model.py
─────────────────────
AlphaStar-Inspired PPO Neural Network for Quantitative Trading
───────────────────────────────────────────────────────────────

Architecture Overview (≈ 100 M parameters)
────────────────────────────────────────────

  ┌─────────────────────────────────────────────────────────────────┐
  │                    INPUT STREAMS                                │
  │                                                                 │
  │  30s bars ─► KlineEncoder(LSTM+proj)  ┐                        │
  │   1m bars ─► KlineEncoder(LSTM+proj)  ├──► CrossStreamAttn ─┐  │
  │   5m bars ─► KlineEncoder(LSTM+proj)  ┘                     │  │
  │                                                              │  │
  │  Footprint ─► FootprintEncoder(Conv2d+Attn)  ─────────────► │  │
  │  OrderBook ─► OrderBookEncoder(TransformerEncoder) ────────► │  │
  │                                                              │  │
  │  VWAP/POC/VCD ─► ScalarEncoder(MLP) ───────────────────────► │  │
  │  Position/Orders/Capital ─► ScalarEncoder(MLP) ────────────► │  │
  │  Volume Profile ─► ScalarEncoder(MLP) ─────────────────────► │  │
  └──────────────────────────────────────────────────────────────┘  │
                                                                    │
          Gating fusion (learned gates per stream)                  │
                        ▼                                           │
  ┌──────────────── CoreLSTM (3 layers, hidden=1024) ──────────────┘
  │    input = concat of all encoder outputs (dim=2048)
  │    residual connections between layers
  └───────────────────────────┬──────────────────────────────────────
                              │ h_t  (1024-d)
                   ┌──────────┴──────────┐
                   │                     │
          ┌────────▼────────┐   ┌────────▼────────┐
          │  POLICY HEAD    │   │  CRITIC HEAD     │
          │  MLP(1024→512   │   │  MLP(1024→512    │
          │       →256→act) │   │       →256→1)    │
          └─────────────────┘   └──────────────────┘

Action space
────────────
  direction : Categorical(3)  → {0=FLAT, 1=LONG, 2=SHORT}
  quantity  : Categorical(Q)  → 0..Q-1 (fraction of max position)
  Final action = MultiDiscrete([3, Q])

Parameter budget (rough per-component):
  3 × KlineEncoder           ≈  9 M
  FootprintEncoder           ≈ 18 M
  OrderBookEncoder           ≈ 10 M
  3 × ScalarEncoder          ≈  3 M
  CrossStreamAttention       ≈  8 M
  GatingFusion               ≈  2 M
  CoreLSTM (3L, h=1024)      ≈ 38 M
  PolicyHead + CriticHead    ≈  6 M
  Embeddings / layer norms   ≈  6 M
                          ─────────
  Total                      ≈ 100 M

Install:
  pip install torch ray[rllib] gymnasium numpy

Usage:
  from ray.rllib.models import ModelCatalog
  from vnpy_terminal.strategies.ppo.model import AlphaTraderModel
  ModelCatalog.register_custom_model("alpha_trader", AlphaTraderModel)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
    from ray.rllib.models.torch.recurrent_net import RecurrentNetwork
    from ray.rllib.utils.annotations import override
    from ray.rllib.utils.typing import ModelConfigDict, TensorType
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    # Stubs so file can be imported for inspection without GPU/RLlib
    class nn:
        class Module: pass
        class Linear: pass
        class LSTM: pass
    class TorchModelV2: pass
    class RecurrentNetwork: pass


# ═══════════════════════════════════════════════════════════════════════════════
# OBSERVATION SPACE LAYOUT  (flat numpy array, segmented by offset)
# ═══════════════════════════════════════════════════════════════════════════════

# Each K-line bar has: [open, high, low, close, volume, vwap, turnover] = 7 features
KLINE_FEAT   = 7
KLINE_SEQ    = 60     # lookback bars per timeframe

# Footprint: PRICE_LEVELS × TIME_STEPS × CHANNELS
# channels: [bid_vol, ask_vol, trade_vol, delta, cumulative_delta]
FP_LEVELS    = 20     # price levels in the footprint (10 up, 10 down from mid)
FP_STEPS     = 30     # time steps in footprint window
FP_CHANNELS  = 5

# Order book: 10 bid + 10 ask levels, each with [price, volume, order_count]
OB_LEVELS    = 10
OB_FEAT      = 3      # price, volume, order_count per level

# Scalar: VWAP, POC (price of control), VCD (volume cumulative delta)
SCALAR_MARKET_DIM  = 3      # vwap, poc, vcd

# Scalar: position (qty, cost, unrealised_pnl), open_orders (count, avg_px, total_qty), capital
SCALAR_ACCT_DIM    = 7      # pos_qty, pos_cost, pos_pnl, ord_count, ord_avg_px, ord_qty, capital

# Volume profile: volume per price bucket (20 buckets)
VOL_PROFILE_DIM    = 20

# Flat observation layout:
OBS_SEGMENTS = {
    "kline_30s": (0,                          KLINE_SEQ * KLINE_FEAT),
    "kline_1m":  (KLINE_SEQ * KLINE_FEAT,     2 * KLINE_SEQ * KLINE_FEAT),
    "kline_5m":  (2 * KLINE_SEQ * KLINE_FEAT, 3 * KLINE_SEQ * KLINE_FEAT),
    "footprint": (3 * KLINE_SEQ * KLINE_FEAT, 3 * KLINE_SEQ * KLINE_FEAT + FP_LEVELS * FP_STEPS * FP_CHANNELS),
    "orderbook": None,   # computed dynamically below
    "mkt_scalar": None,
    "acct_scalar": None,
    "vol_profile": None,
}
_FP_END   = OBS_SEGMENTS["footprint"][1]
_OB_SIZE  = OB_LEVELS * OB_FEAT * 2   # bids + asks
OBS_SEGMENTS["orderbook"]   = (_FP_END,              _FP_END + _OB_SIZE)
OBS_SEGMENTS["mkt_scalar"]  = (_FP_END + _OB_SIZE,   _FP_END + _OB_SIZE + SCALAR_MARKET_DIM)
OBS_SEGMENTS["acct_scalar"] = (_FP_END + _OB_SIZE + SCALAR_MARKET_DIM,
                                _FP_END + _OB_SIZE + SCALAR_MARKET_DIM + SCALAR_ACCT_DIM)
OBS_SEGMENTS["vol_profile"] = (OBS_SEGMENTS["acct_scalar"][1],
                                OBS_SEGMENTS["acct_scalar"][1] + VOL_PROFILE_DIM)

OBS_DIM = OBS_SEGMENTS["vol_profile"][1]   # total flat obs size

# Action dimensions
DIR_DIM  = 3       # {FLAT=0, LONG=1, SHORT=2}
QTY_BINS = 11      # 0%, 10%, 20%, ..., 100% of max position

def obs_segment(obs: "torch.Tensor", key: str) -> "torch.Tensor":
    """Slice a named segment from the flat observation tensor [B, OBS_DIM]."""
    lo, hi = OBS_SEGMENTS[key]
    return obs[:, lo:hi]


# ═══════════════════════════════════════════════════════════════════════════════
# SUB-MODULE BUILDING BLOCKS
# ═══════════════════════════════════════════════════════════════════════════════

def _make_mlp(dims: List[int], activation=None, dropout=0.0,
              layer_norm=True) -> "nn.Sequential":
    """Build a MLP with optional LayerNorm and dropout after each hidden layer."""
    if not _TORCH_AVAILABLE:
        return None
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:                 # not the last layer
            if layer_norm:
                layers.append(nn.LayerNorm(dims[i + 1]))
            layers.append(activation or nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


if _TORCH_AVAILABLE:

    class KlineEncoder(nn.Module):
        """
        Encodes a sequence of OHLCV bars for one timeframe.

        Architecture:
          Linear(KLINE_FEAT → proj_dim)
          → 2-layer bidirectional LSTM(proj_dim, lstm_hidden)
          → take last hidden state
          → Linear(lstm_hidden*2 → out_dim)   (* 2 for bidir)

        ~3 M params each at (proj=64, lstm_hidden=256, out=512).
        """
        def __init__(self, seq_len: int = KLINE_SEQ, feat_dim: int = KLINE_FEAT,
                     proj_dim: int = 64, lstm_hidden: int = 256,
                     num_layers: int = 2, out_dim: int = 512):
            super().__init__()
            self.seq_len    = seq_len
            self.proj       = nn.Linear(feat_dim, proj_dim)
            self.norm_in    = nn.LayerNorm(proj_dim)
            self.lstm       = nn.LSTM(proj_dim, lstm_hidden, num_layers=num_layers,
                                      batch_first=True, bidirectional=True,
                                      dropout=0.1 if num_layers > 1 else 0.0)
            self.out_proj   = nn.Linear(lstm_hidden * 2, out_dim)
            self.norm_out   = nn.LayerNorm(out_dim)
            self._out_dim   = out_dim

        def forward(self, x_flat: "torch.Tensor") -> "torch.Tensor":
            B = x_flat.size(0)
            x = x_flat.view(B, self.seq_len, -1)   # [B, T, KLINE_FEAT]
            x = self.norm_in(F.gelu(self.proj(x)))  # [B, T, proj_dim]
            _, (h, _) = self.lstm(x)                 # h: [num_layers*2, B, hidden]
            # Concat last layer forward + backward hidden states
            h_fwd = h[-2]; h_bwd = h[-1]            # [B, hidden]
            h_cat = torch.cat([h_fwd, h_bwd], dim=-1)  # [B, hidden*2]
            return self.norm_out(F.gelu(self.out_proj(h_cat)))  # [B, out_dim]


    class FootprintEncoder(nn.Module):
        """
        2-D convolutional encoder for the market footprint chart.

        Input shape: [B, FP_CHANNELS, FP_LEVELS, FP_STEPS]
        (price axis = FP_LEVELS, time axis = FP_STEPS, 5 channels)

        Architecture:
          Conv2d stack (local pattern extraction)
          → Squeeze-and-Excite channel attention
          → AdaptiveAvgPool → Flatten → MLP → out_dim

        ≈ 18 M params at base config.
        """
        def __init__(self, in_channels: int = FP_CHANNELS,
                     levels: int = FP_LEVELS, steps: int = FP_STEPS,
                     base_ch: int = 64, out_dim: int = 512):
            super().__init__()
            self.levels = levels; self.steps = steps
            ch = base_ch
            self.conv_blocks = nn.ModuleList([
                self._conv_block(in_channels, ch,  kernel=(3, 3), pad=1),
                self._conv_block(ch,          ch*2, kernel=(3, 3), pad=1),
                self._conv_block(ch*2,        ch*4, kernel=(3, 3), pad=1),
                self._conv_block(ch*4,        ch*8, kernel=(3, 3), pad=1),
            ])
            final_ch = ch * 8
            # Squeeze-and-Excite
            self.se_fc1 = nn.Linear(final_ch, final_ch // 4)
            self.se_fc2 = nn.Linear(final_ch // 4, final_ch)
            # Spatial attention
            self.spatial_attn = nn.Conv2d(final_ch, 1, kernel_size=1)
            # Pool → MLP
            self.pool = nn.AdaptiveAvgPool2d((2, 2))
            flat_dim = final_ch * 4
            self.head = _make_mlp([flat_dim, 1024, out_dim])
            self.norm = nn.LayerNorm(out_dim)
            self._out_dim = out_dim

        @staticmethod
        def _conv_block(cin, cout, kernel, pad):
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel, padding=pad, bias=False),
                nn.BatchNorm2d(cout),
                nn.GELU(),
                nn.Conv2d(cout, cout, kernel, padding=pad, bias=False),
                nn.BatchNorm2d(cout),
                nn.GELU(),
            )

        def forward(self, x_flat: "torch.Tensor") -> "torch.Tensor":
            B = x_flat.size(0)
            x = x_flat.view(B, FP_CHANNELS, self.levels, self.steps)
            for blk in self.conv_blocks:
                x = blk(x)
            # SE channel attention
            se = x.mean(dim=[2, 3])                    # [B, C]
            se = F.gelu(self.se_fc1(se))
            se = torch.sigmoid(self.se_fc2(se)).unsqueeze(-1).unsqueeze(-1)
            x  = x * se
            # Spatial attention
            sa = torch.sigmoid(self.spatial_attn(x))   # [B, 1, H, W]
            x  = x * sa
            x  = self.pool(x).flatten(1)               # [B, C*4]
            return self.norm(self.head(x))


    class OrderBookEncoder(nn.Module):
        """
        Transformer-based encoder for the 10×2 limit order book.

        Each of the 20 price levels (10 bid + 10 ask) is treated as a token:
          token_i = [level_type, level_idx, price_delta, volume, order_count]

        Architecture:
          Linear(OB_FEAT+2 → embed_dim)
          → 4-layer TransformerEncoder (8 heads, ffn=2048)
          → mean-pool over tokens → Linear → out_dim

        ≈ 10 M params at (embed=256, 4 layers, 8 heads).
        """
        def __init__(self, ob_levels: int = OB_LEVELS, ob_feat: int = OB_FEAT,
                     embed_dim: int = 256, nhead: int = 8, num_layers: int = 4,
                     out_dim: int = 512):
            super().__init__()
            self.ob_levels = ob_levels
            n_tokens  = ob_levels * 2  # bid + ask
            token_raw = ob_feat + 2    # + side_flag (0/1) + level_idx_norm
            self.token_proj = nn.Linear(token_raw, embed_dim)
            # Learnable positional encoding
            self.pos_emb = nn.Parameter(torch.randn(1, n_tokens, embed_dim) * 0.02)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=nhead,
                dim_feedforward=embed_dim * 4,
                dropout=0.1, activation="gelu", batch_first=True,
                norm_first=True,          # pre-norm (more stable)
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers,
                                                     enable_nested_tensor=False)
            self.out_proj = nn.Linear(embed_dim, out_dim)
            self.norm     = nn.LayerNorm(out_dim)
            self._out_dim = out_dim

        def forward(self, x_flat: "torch.Tensor") -> "torch.Tensor":
            B = x_flat.size(0)
            # Split bids / asks
            half = self.ob_levels * OB_FEAT
            bids = x_flat[:, :half].view(B, self.ob_levels, OB_FEAT)
            asks = x_flat[:, half:].view(B, self.ob_levels, OB_FEAT)
            # Augment with [side_flag, level_idx_norm]
            bid_side = torch.zeros(B, self.ob_levels, 1, device=x_flat.device)
            ask_side = torch.ones( B, self.ob_levels, 1, device=x_flat.device)
            idx  = torch.linspace(0, 1, self.ob_levels, device=x_flat.device
                                  ).unsqueeze(0).unsqueeze(-1).expand(B, -1, -1)
            bids = torch.cat([bids, bid_side, idx], dim=-1)   # [B, L, feat+2]
            asks = torch.cat([asks, ask_side, idx], dim=-1)
            tokens = torch.cat([bids, asks], dim=1)            # [B, 2L, feat+2]
            tokens = F.gelu(self.token_proj(tokens)) + self.pos_emb
            out    = self.transformer(tokens)                  # [B, 2L, embed]
            pooled = out.mean(dim=1)                           # [B, embed]
            return self.norm(F.gelu(self.out_proj(pooled)))


    class ScalarEncoder(nn.Module):
        """Small MLP encoder for scalar / low-dimensional inputs."""
        def __init__(self, in_dim: int, out_dim: int = 256,
                     hidden: int = 256, depth: int = 3):
            super().__init__()
            dims = [in_dim] + [hidden] * (depth - 1) + [out_dim]
            self.net = _make_mlp(dims, dropout=0.05)
            self.norm = nn.LayerNorm(out_dim)
            self._out_dim = out_dim

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.norm(self.net(x))


    class CrossStreamAttention(nn.Module):
        """
        Multi-head cross-attention across all encoder streams.

        All encoder outputs are stacked as tokens and attended over,
        producing a context-aware fusion with AlphaStar's scatter-style
        cross-stream information mixing.

        n_streams tokens of dim embed → same n_streams tokens → concat → out_dim
        ≈ 8 M params.
        """
        def __init__(self, stream_dims: List[int], embed_dim: int = 512,
                     nhead: int = 8, out_dim: int = 1024):
            super().__init__()
            self.projections = nn.ModuleList([
                nn.Linear(d, embed_dim) for d in stream_dims
            ])
            n = len(stream_dims)
            self.pos_emb = nn.Parameter(torch.randn(1, n, embed_dim) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=nhead,
                dim_feedforward=embed_dim * 4,
                dropout=0.05, activation="gelu",
                batch_first=True, norm_first=True,
            )
            self.attn = nn.TransformerEncoder(layer, num_layers=2,
                                              enable_nested_tensor=False)
            self.out_proj = nn.Linear(embed_dim * n, out_dim)
            self.norm     = nn.LayerNorm(out_dim)
            self._out_dim = out_dim

        def forward(self, streams: List["torch.Tensor"]) -> "torch.Tensor":
            # Project each stream to common embed_dim, stack as tokens
            tokens = torch.stack(
                [proj(s) for proj, s in zip(self.projections, streams)],
                dim=1
            )  # [B, n_streams, embed_dim]
            tokens = tokens + self.pos_emb
            ctx    = self.attn(tokens)                  # [B, n, embed]
            fused  = ctx.flatten(1)                     # [B, n * embed]
            return self.norm(F.gelu(self.out_proj(fused)))


    class GatingFusion(nn.Module):
        """
        Learned gating to weight each stream's contribution before the core LSTM.
        Implements AlphaStar-style 'feature gating'.

        G = sigmoid(W_g @ concat(streams))
        output = sum_i(G_i * stream_i)
        """
        def __init__(self, stream_dims: List[int], out_dim: int = 2048):
            super().__init__()
            total = sum(stream_dims)
            self.gate_proj = nn.Linear(total, len(stream_dims))
            self.out_proj   = nn.Linear(total, out_dim)
            self.norm       = nn.LayerNorm(out_dim)
            self._stream_dims = stream_dims
            self._out_dim = out_dim

        def forward(self, streams: List["torch.Tensor"]) -> "torch.Tensor":
            cat   = torch.cat(streams, dim=-1)           # [B, total]
            gates = torch.sigmoid(self.gate_proj(cat))   # [B, n_streams]
            # Scale each stream by its gate, then flatten
            gated = [gates[:, i:i+1] * s for i, s in enumerate(streams)]
            return self.norm(F.gelu(self.out_proj(torch.cat(gated, dim=-1))))


    class CoreLSTM(nn.Module):
        """
        3-layer LSTM with residual connections between layers.
        Processes the fused representation of all input streams.

        hidden=1024, ≈ 38 M params at 3 layers.
        Returns h_t (the final hidden state) for the action heads.
        """
        def __init__(self, input_dim: int = 2048, hidden: int = 1024,
                     num_layers: int = 3, dropout: float = 0.1):
            super().__init__()
            self.hidden    = hidden
            self.num_layers= num_layers
            # Stack of single-layer LSTMs for residual connections
            self.lstm_layers = nn.ModuleList([
                nn.LSTMCell(input_dim if i == 0 else hidden, hidden)
                for i in range(num_layers)
            ])
            self.layer_norms = nn.ModuleList([
                nn.LayerNorm(hidden) for _ in range(num_layers)
            ])
            self.residual_projs = nn.ModuleList([
                nn.Linear(input_dim if i == 0 else hidden, hidden, bias=False)
                for i in range(num_layers)
            ])
            self.dropout = nn.Dropout(dropout)
            self._out_dim = hidden

        def forward(self, x: "torch.Tensor",
                    state: Optional[List["torch.Tensor"]] = None
                    ) -> Tuple["torch.Tensor", List["torch.Tensor"]]:
            """
            x     : [B, input_dim]  — single time-step (RLlib recurrent mode)
            state : list of [h_i, c_i] per layer, each [B, hidden]
            returns (h_final, new_state_list)
            """
            B = x.size(0)
            if state is None:
                state = [(torch.zeros(B, self.hidden, device=x.device),
                          torch.zeros(B, self.hidden, device=x.device))
                         for _ in range(self.num_layers)]
            new_state = []
            inp = x
            for i, (cell, ln, rp) in enumerate(
                    zip(self.lstm_layers, self.layer_norms, self.residual_projs)):
                h, c = cell(inp, state[i])
                h    = ln(h + rp(inp))   # residual
                h    = self.dropout(h)
                new_state.append((h, c))
                inp  = h
            return h, new_state   # h = final layer hidden state


    class PolicyHead(nn.Module):
        """
        Outputs logits for direction and quantity independently.
        Two separate heads sharing the same LSTM output.

        Total ≈ 3 M params.
        """
        def __init__(self, in_dim: int = 1024, hidden: int = 512,
                     dir_dim: int = DIR_DIM, qty_dim: int = QTY_BINS):
            super().__init__()
            self.shared = _make_mlp([in_dim, hidden, 256])
            self.dir_head = nn.Linear(256, dir_dim)
            self.qty_head = nn.Linear(256, qty_dim)

        def forward(self, h: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
            feat = self.shared(h)
            return self.dir_head(feat), self.qty_head(feat)


    class CriticHead(nn.Module):
        """
        State-value estimator V(s).
        Uses a deeper MLP than the policy head to separately model value.

        ≈ 3 M params.
        """
        def __init__(self, in_dim: int = 1024, hidden: int = 512):
            super().__init__()
            self.net = _make_mlp([in_dim, hidden, hidden, 256, 1],
                                  dropout=0.05)

        def forward(self, h: "torch.Tensor") -> "torch.Tensor":
            return self.net(h).squeeze(-1)   # [B]


# ═══════════════════════════════════════════════════════════════════════════════
# FULL RLlib MODEL
# ═══════════════════════════════════════════════════════════════════════════════

if _TORCH_AVAILABLE:

    class AlphaTraderModel(TorchModelV2, nn.Module):
        """
        RLlib TorchModelV2 (recurrent) wrapping the full AlphaStar-inspired
        trading architecture.

        Register with RLlib:
            ModelCatalog.register_custom_model("alpha_trader", AlphaTraderModel)

        Config keys (model_config["custom_model_config"]):
            kline_lstm_hidden   : int  = 256
            kline_out_dim       : int  = 512
            fp_base_ch          : int  = 64
            fp_out_dim          : int  = 512
            ob_embed_dim        : int  = 256
            ob_out_dim          : int  = 512
            scalar_hidden       : int  = 256
            scalar_out_dim      : int  = 256
            cross_attn_embed    : int  = 512
            cross_attn_out      : int  = 1024
            gate_out_dim        : int  = 2048
            core_hidden         : int  = 1024
            core_layers         : int  = 3
            policy_hidden       : int  = 512
        """
        def __init__(self, obs_space, action_space, num_outputs,
                     model_config: "ModelConfigDict", name: str):
            TorchModelV2.__init__(self, obs_space, action_space,
                                  num_outputs, model_config, name)
            nn.Module.__init__(self)

            cc = model_config.get("custom_model_config", {})
            kl_hidden  = cc.get("kline_lstm_hidden",  256)
            kl_out     = cc.get("kline_out_dim",       512)
            fp_ch      = cc.get("fp_base_ch",           64)
            fp_out     = cc.get("fp_out_dim",           512)
            ob_emb     = cc.get("ob_embed_dim",         256)
            ob_out     = cc.get("ob_out_dim",           512)
            sc_hid     = cc.get("scalar_hidden",        256)
            sc_out     = cc.get("scalar_out_dim",       256)
            ca_emb     = cc.get("cross_attn_embed",     512)
            ca_out     = cc.get("cross_attn_out",      1024)
            g_out      = cc.get("gate_out_dim",        2048)
            core_hid   = cc.get("core_hidden",         1024)
            core_ly    = cc.get("core_layers",            3)
            pol_hid    = cc.get("policy_hidden",         512)

            # ── Per-input encoders ─────────────────────────────────────────────
            self.kline_enc_30s = KlineEncoder(KLINE_SEQ, KLINE_FEAT,
                                              lstm_hidden=kl_hidden, out_dim=kl_out)
            self.kline_enc_1m  = KlineEncoder(KLINE_SEQ, KLINE_FEAT,
                                              lstm_hidden=kl_hidden, out_dim=kl_out)
            self.kline_enc_5m  = KlineEncoder(KLINE_SEQ, KLINE_FEAT,
                                              lstm_hidden=kl_hidden, out_dim=kl_out)
            self.fp_enc        = FootprintEncoder(base_ch=fp_ch, out_dim=fp_out)
            self.ob_enc        = OrderBookEncoder(embed_dim=ob_emb, out_dim=ob_out)
            self.mkt_enc       = ScalarEncoder(SCALAR_MARKET_DIM, sc_out, sc_hid)
            self.acct_enc      = ScalarEncoder(SCALAR_ACCT_DIM,   sc_out, sc_hid)
            self.vol_enc       = ScalarEncoder(VOL_PROFILE_DIM,    sc_out, sc_hid)

            # ── Cross-stream fusion ────────────────────────────────────────────
            stream_dims = [kl_out, kl_out, kl_out, fp_out, ob_out, sc_out, sc_out, sc_out]
            self.cross_attn = CrossStreamAttention(stream_dims, ca_emb, out_dim=ca_out)
            self.gating     = GatingFusion(stream_dims, out_dim=g_out)

            # Combine cross-attn + gating
            fused_in = ca_out + g_out
            self.fusion_proj = nn.Sequential(
                nn.Linear(fused_in, core_hid * 2),
                nn.LayerNorm(core_hid * 2),
                nn.GELU(),
                nn.Linear(core_hid * 2, core_hid),
                nn.LayerNorm(core_hid),
            )

            # ── Core recurrent processor ───────────────────────────────────────
            self.core_lstm = CoreLSTM(core_hid, core_hid, core_ly)

            # ── Separate policy and critic heads ──────────────────────────────
            self.policy_head = PolicyHead(core_hid, pol_hid, DIR_DIM, QTY_BINS)
            self.critic_head = CriticHead(core_hid, pol_hid)

            # Cache for value during forward
            self._cur_value: Optional["torch.Tensor"] = None

            # RLlib requires total output logits = sum of action dims
            # MultiDiscrete([DIR_DIM, QTY_BINS]) → DIR_DIM + QTY_BINS
            assert num_outputs == DIR_DIM + QTY_BINS, (
                f"num_outputs ({num_outputs}) must equal DIR_DIM+QTY_BINS ({DIR_DIM+QTY_BINS})"
            )

        @override(TorchModelV2)
        def get_initial_state(self) -> List["torch.Tensor"]:
            """Return zero initial LSTM states (h,c) for each core layer."""
            h = self.core_lstm.hidden
            states = []
            for _ in range(self.core_lstm.num_layers):
                states.append(torch.zeros(h))   # h_i
                states.append(torch.zeros(h))   # c_i
            return states

        @override(TorchModelV2)
        def forward(self,
                    input_dict: Dict[str, "TensorType"],
                    state:      List["TensorType"],
                    seq_lens:   "TensorType") -> Tuple["TensorType", List["TensorType"]]:
            obs = input_dict["obs_flat"].float()   # [B, OBS_DIM]

            # ── Extract and encode each segment ───────────────────────────────
            k30s = obs_segment(obs, "kline_30s")
            k1m  = obs_segment(obs, "kline_1m")
            k5m  = obs_segment(obs, "kline_5m")
            fp   = obs_segment(obs, "footprint")
            ob   = obs_segment(obs, "orderbook")
            mkt  = obs_segment(obs, "mkt_scalar")
            acct = obs_segment(obs, "acct_scalar")
            vol  = obs_segment(obs, "vol_profile")

            e30s  = self.kline_enc_30s(k30s)
            e1m   = self.kline_enc_1m(k1m)
            e5m   = self.kline_enc_5m(k5m)
            efp   = self.fp_enc(fp)
            eob   = self.ob_enc(ob)
            emkt  = self.mkt_enc(mkt)
            eacct = self.acct_enc(acct)
            evol  = self.vol_enc(vol)

            streams = [e30s, e1m, e5m, efp, eob, emkt, eacct, evol]

            # ── Fuse streams ──────────────────────────────────────────────────
            ctx   = self.cross_attn(streams)    # [B, ca_out]
            gated = self.gating(streams)        # [B, g_out]
            fused = self.fusion_proj(torch.cat([ctx, gated], dim=-1))  # [B, core_hid]

            # ── Core LSTM (stateful) ──────────────────────────────────────────
            # Unpack state: [h0, c0, h1, c1, ...]
            lstm_state = [(state[2*i], state[2*i+1])
                          for i in range(self.core_lstm.num_layers)]
            h, new_state = self.core_lstm(fused, lstm_state)

            # ── Heads ─────────────────────────────────────────────────────────
            dir_logits, qty_logits = self.policy_head(h)
            self._cur_value = self.critic_head(h)

            # RLlib MultiDiscrete: concatenate logits
            logits = torch.cat([dir_logits, qty_logits], dim=-1)

            # Pack new state back: [h0, c0, h1, c1, ...]
            flat_state = []
            for (h_i, c_i) in new_state:
                flat_state.extend([h_i, c_i])

            return logits, flat_state

        @override(TorchModelV2)
        def value_function(self) -> "TensorType":
            assert self._cur_value is not None, "Must call forward() first"
            return self._cur_value

        def count_parameters(self) -> Dict[str, int]:
            """Return per-submodule and total parameter counts."""
            modules = {
                "kline_enc_30s": self.kline_enc_30s,
                "kline_enc_1m":  self.kline_enc_1m,
                "kline_enc_5m":  self.kline_enc_5m,
                "fp_enc":        self.fp_enc,
                "ob_enc":        self.ob_enc,
                "mkt_enc":       self.mkt_enc,
                "acct_enc":      self.acct_enc,
                "vol_enc":       self.vol_enc,
                "cross_attn":    self.cross_attn,
                "gating":        self.gating,
                "fusion_proj":   self.fusion_proj,
                "core_lstm":     self.core_lstm,
                "policy_head":   self.policy_head,
                "critic_head":   self.critic_head,
            }
            counts = {name: sum(p.numel() for p in mod.parameters())
                      for name, mod in modules.items()}
            counts["TOTAL"] = sum(p.numel() for p in self.parameters())
            return counts


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE PARAMETER COUNT UTILITY
# ═══════════════════════════════════════════════════════════════════════════════

def print_model_summary(verbose: bool = True) -> Optional[int]:
    """Instantiate a model with default config and print parameter counts."""
    if not _TORCH_AVAILABLE:
        print("[strategy_ppo_model] torch/rllib not available — skipping summary.")
        return None
    import gymnasium as gym
    import numpy as np
    from ray.rllib.models import ModelCatalog
    from ray.rllib.utils.spaces.simplex import Simplex

    obs_space    = gym.spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
    action_space = gym.spaces.MultiDiscrete([DIR_DIM, QTY_BINS])

    ModelCatalog.register_custom_model("alpha_trader", AlphaTraderModel)
    num_outputs  = DIR_DIM + QTY_BINS
    model = AlphaTraderModel(obs_space, action_space, num_outputs,
                             {"custom_model_config": {}}, "alpha_trader")
    counts = model.count_parameters()
    total  = counts.pop("TOTAL")
    if verbose:
        print("\n── AlphaTraderModel Parameter Counts ─────────────────────────────")
        for name, n in sorted(counts.items(), key=lambda x: -x[1]):
            bar = "█" * max(1, int(n / total * 40))
            print(f"  {name:<20s}  {n/1e6:7.2f} M  {bar}")
        print(f"  {'TOTAL':<20s}  {total/1e6:7.2f} M")
        print("──────────────────────────────────────────────────────────────────\n")
    return total


if __name__ == "__main__":
    print_model_summary()
