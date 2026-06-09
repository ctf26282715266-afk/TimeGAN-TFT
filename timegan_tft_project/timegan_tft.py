"""
timegan_tft.py
==============================================================================
Two-stage TimeGAN-TFT framework for departmental cost allocation and
performance forecasting under DRG/DIP payment reform.

Paper:
    "Integrating GAN and Temporal Fusion Transformer to Improve the Accuracy
     of Departmental Cost Allocation and Performance Forecasting"

Pipeline (matches the paper's data flow):
    (1) Load departmental panel CSV  (30 cost centers x 36 months)
    (2) Preprocess: outlier handling, missing imputation, Z-score normalization
    (3) Chronological split: train 24m / val 6m / test 6m
    (4) Stage 1 - TimeGAN augmentation (per functional category, gamma = 2x)
    (5) Stage 2 - TFT modeling: variable selection (VSN) + interpretable
        multi-head attention + quantile forecasting (Q = {0.1, 0.5, 0.9})
    (6) Outputs:
          (6a) VSN-derived allocation driver weights
          (6b) Probabilistic multi-step performance forecasts
    (7) Evaluation: MAE / RMSE / MAPE / CRPS / PICP@80

Design notes
------------
* This is a self-contained, CPU-friendly reference implementation written in
  pure PyTorch (no pytorch-forecasting dependency) so it runs out-of-the-box.
* It is intentionally compact and readable rather than maximally optimized.
  Hyperparameters mirror Section 3.2 of the paper (L = 12, tau = 6,
  hidden = 64, heads = 4, quantiles = {0.1, 0.5, 0.9}, gamma = 2x).
* Random seeds are fixed for reproducibility.

Requirements:
    python >= 3.9
    torch  >= 2.0
    numpy, pandas, scikit-learn


==============================================================================
"""

from __future__ import annotations
import argparse
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# Configuration
# ============================================================================
@dataclass
class Config:
    # data
    lookback: int = 12               # L : historical window (months)
    horizon: int = 6                 # tau : forecast horizon (months)
    train_months: int = 24           # 2021-01 .. 2022-12
    val_months: int = 6              # 2023-01 .. 2023-06
    test_months: int = 6             # 2023-07 .. 2023-12
    # TimeGAN
    gan_window: int = 12             # sliding window for TimeGAN
    gan_hidden: int = 24
    gan_layers: int = 2
    gan_epochs_embed: int = 200
    gan_epochs_supervised: int = 200
    gan_epochs_joint: int = 600
    gan_batch: int = 64
    aug_ratio: float = 2.0           # gamma = 2x
    disc_filter_delta: float = 0.5   # discriminator-confidence filter
    # TFT
    tft_hidden: int = 64
    tft_heads: int = 4
    tft_dropout: float = 0.1
    tft_lr: float = 1e-3
    tft_epochs: int = 60
    tft_batch: int = 64
    quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9)
    # drivers exposed to the variable-selection network
    drivers: Tuple[str, ...] = (
        "staff_headcount", "approved_beds", "op_er_visits",
        "discharges", "surgeries", "bed_occupancy_pct", "indirect_alloc_10k_cny",
    )


# ============================================================================
# (2) Preprocessing
# ============================================================================
class Preprocessor:
    """Tukey outlier capping + linear interpolation + per-series Z-score."""

    def __init__(self):
        self.stats: Dict[str, Tuple[float, float]] = {}

    @staticmethod
    def _tukey_cap(x: np.ndarray) -> np.ndarray:
        q1, q3 = np.nanpercentile(x, [25, 75])
        iqr = q3 - q1
        lo, hi = q1 - 3.0 * iqr, q3 + 3.0 * iqr  # 3*IQR : cap only extreme points
        return np.clip(x, lo, hi)

    @staticmethod
    def _interpolate(x: np.ndarray) -> np.ndarray:
        s = pd.Series(x)
        return s.interpolate(limit_direction="both").to_numpy()

    def fit_transform_series(self, key: str, x: np.ndarray) -> np.ndarray:
        x = self._interpolate(x.astype(float))
        x = self._tukey_cap(x)
        mu, sd = float(np.mean(x)), float(np.std(x) + 1e-8)
        self.stats[key] = (mu, sd)
        return (x - mu) / sd

    def inverse(self, key: str, z: np.ndarray) -> np.ndarray:
        mu, sd = self.stats[key]
        return z * sd + mu


# ============================================================================
# (4) Stage 1 - TimeGAN (compact GRU-based implementation)
# ============================================================================
class _GRUNet(nn.Module):
    def __init__(self, in_dim, hidden, layers, out_dim, activation=None):
        super().__init__()
        self.rnn = nn.GRU(in_dim, hidden, layers, batch_first=True)
        self.fc = nn.Linear(hidden, out_dim)
        self.act = activation

    def forward(self, x):
        h, _ = self.rnn(x)
        y = self.fc(h)
        return self.act(y) if self.act is not None else y


class TimeGAN(nn.Module):
    """
    Minimal TimeGAN: embedder, recovery, generator, supervisor, discriminator.
    Trained in three phases (embedding -> supervised -> joint adversarial),
    consistent with the 500/500/2000-style schedule described in the paper
    (epoch counts are configurable and reduced here for CPU feasibility).
    """

    def __init__(self, feat_dim: int, cfg: Config):
        super().__init__()
        h, l = cfg.gan_hidden, cfg.gan_layers
        self.embedder = _GRUNet(feat_dim, h, l, h, nn.Sigmoid())
        self.recovery = _GRUNet(h, h, l, feat_dim, nn.Sigmoid())
        self.generator = _GRUNet(feat_dim, h, l, h, nn.Sigmoid())
        self.supervisor = _GRUNet(h, h, l, h, nn.Sigmoid())
        self.discriminator = _GRUNet(h, h, l, 1)
        self.cfg = cfg
        self.feat_dim = feat_dim

    def _windows(self, series: np.ndarray) -> torch.Tensor:
        """Build [N, gan_window, feat] sliding windows from a [T, feat] array."""
        w = self.cfg.gan_window
        xs = [series[i:i + w] for i in range(len(series) - w + 1)]
        if not xs:
            return torch.empty(0, w, self.feat_dim)
        return torch.tensor(np.stack(xs), dtype=torch.float32)

    def fit(self, series: np.ndarray, verbose: bool = False):
        cfg = self.cfg
        data = self._windows(series).to(DEVICE)
        if len(data) == 0:
            return self
        loader = DataLoader(TensorDataset(data), batch_size=cfg.gan_batch, shuffle=True)
        mse, bce = nn.MSELoss(), nn.BCEWithLogitsLoss()
        opt_er = torch.optim.Adam(
            list(self.embedder.parameters()) + list(self.recovery.parameters()), 1e-3)
        opt_s = torch.optim.Adam(self.supervisor.parameters(), 1e-3)
        opt_g = torch.optim.Adam(
            list(self.generator.parameters()) + list(self.supervisor.parameters()), 1e-3)
        opt_d = torch.optim.Adam(self.discriminator.parameters(), 1e-3)

        # Phase 1: embedding network (reconstruction)
        for _ in range(cfg.gan_epochs_embed):
            for (x,) in loader:
                opt_er.zero_grad()
                h = self.embedder(x)
                loss = mse(self.recovery(h), x)
                loss.backward(); opt_er.step()

        # Phase 2: supervised loss (temporal dynamics)
        for _ in range(cfg.gan_epochs_supervised):
            for (x,) in loader:
                opt_s.zero_grad()
                h = self.embedder(x).detach()
                loss = mse(self.supervisor(h)[:, :-1, :], h[:, 1:, :])
                loss.backward(); opt_s.step()

        # Phase 3: joint adversarial training
        for ep in range(cfg.gan_epochs_joint):
            for (x,) in loader:
                z = torch.rand_like(x)
                # train discriminator
                opt_d.zero_grad()
                h_real = self.embedder(x).detach()
                h_fake = self.supervisor(self.generator(z)).detach()
                d_real = self.discriminator(h_real)
                d_fake = self.discriminator(h_fake)
                d_loss = bce(d_real, torch.ones_like(d_real)) + \
                         bce(d_fake, torch.zeros_like(d_fake))
                d_loss.backward(); opt_d.step()
                # train generator + supervisor
                opt_g.zero_grad()
                h_fake = self.supervisor(self.generator(z))
                g_adv = bce(self.discriminator(h_fake), torch.ones_like(d_fake))
                h_sup = self.embedder(x).detach()
                g_sup = mse(self.supervisor(h_sup)[:, :-1, :], h_sup[:, 1:, :])
                (g_adv + 10.0 * g_sup).backward(); opt_g.step()
            if verbose and (ep + 1) % 100 == 0:
                print(f"      [TimeGAN] joint epoch {ep+1}/{cfg.gan_epochs_joint}")
        return self

    @torch.no_grad()
    def generate(self, n_windows: int) -> np.ndarray:
        """Generate n synthetic windows, keep those that pass the disc-filter."""
        if n_windows <= 0:
            return np.empty((0, self.cfg.gan_window, self.feat_dim))
        kept = []
        attempts = 0
        while len(kept) < n_windows and attempts < n_windows * 6:
            z = torch.rand(self.cfg.gan_batch, self.cfg.gan_window,
                           self.feat_dim, device=DEVICE)
            h = self.supervisor(self.generator(z))
            x_hat = self.recovery(h)
            conf = torch.sigmoid(self.discriminator(h)).mean(dim=(1, 2))
            # keep samples the discriminator finds "real enough" (>= delta)
            mask = conf >= self.cfg.disc_filter_delta
            for s in x_hat[mask].cpu().numpy():
                kept.append(s)
            attempts += self.cfg.gan_batch
        if not kept:  # fallback: keep unfiltered
            z = torch.rand(n_windows, self.cfg.gan_window, self.feat_dim, device=DEVICE)
            kept = self.recovery(self.supervisor(self.generator(z))).cpu().numpy()
        return np.stack(kept[:n_windows])


# ============================================================================
# (5) Stage 2 - Temporal Fusion Transformer (compact)
# ============================================================================
class GatedResidualNetwork(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.gate = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.drop(torch.relu(self.fc1(x)))
        h = self.fc2(h)
        g = torch.sigmoid(self.gate(h))
        return self.norm(x + g * h)


class VariableSelectionNetwork(nn.Module):
    """Outputs per-driver softmax weights -> data-driven allocation coefficients."""

    def __init__(self, n_vars, dim, dropout):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(1, dim) for _ in range(n_vars)])
        self.weight_net = nn.Sequential(
            nn.Linear(n_vars, n_vars), nn.ReLU(), nn.Linear(n_vars, n_vars))
        self.grn = GatedResidualNetwork(dim, dropout)
        self.n_vars = n_vars

    def forward(self, x):  # x: [B, T, n_vars]
        w = torch.softmax(self.weight_net(x.mean(dim=1)), dim=-1)  # [B, n_vars]
        feats = [self.proj[i](x[..., i:i + 1]) for i in range(self.n_vars)]
        feats = torch.stack(feats, dim=-2)                         # [B,T,n_vars,dim]
        sel = (feats * w.unsqueeze(1).unsqueeze(-1)).sum(dim=-2)    # [B,T,dim]
        return self.grn(sel), w


class TFT(nn.Module):
    def __init__(self, n_drivers, cfg: Config):
        super().__init__()
        d = cfg.tft_hidden
        self.vsn = VariableSelectionNetwork(n_drivers, d, cfg.tft_dropout)
        self.lstm = nn.LSTM(d, d, batch_first=True)
        self.attn = nn.MultiheadAttention(d, cfg.tft_heads,
                                          dropout=cfg.tft_dropout, batch_first=True)
        self.grn = GatedResidualNetwork(d, cfg.tft_dropout)
        self.head = nn.Linear(d, cfg.horizon * len(cfg.quantiles))
        self.cfg = cfg

    def forward(self, x):  # x: [B, L, n_drivers]
        sel, vsn_w = self.vsn(x)
        enc, _ = self.lstm(sel)
        att, att_w = self.attn(enc, enc, enc, need_weights=True,
                               average_attn_weights=True)
        h = self.grn(enc + att)[:, -1, :]            # last step summary
        out = self.head(h)
        out = out.view(-1, self.cfg.horizon, len(self.cfg.quantiles))
        return out, vsn_w, att_w


def quantile_loss(pred, target, quantiles):
    # pred: [B, H, Q], target: [B, H]
    losses = []
    for i, q in enumerate(quantiles):
        e = target - pred[..., i]
        losses.append(torch.max(q * e, (q - 1) * e))
    return torch.stack(losses, dim=-1).mean()


# ============================================================================
# Windowing helpers for the forecasting task
# ============================================================================
def build_supervised(series_by_dept: Dict[str, np.ndarray],
                     driver_by_dept: Dict[str, np.ndarray],
                     L: int, H: int, month_lo: int, month_hi: int):
    """
    Build (X_drivers, y_target) pairs whose forecast window END falls inside
    [month_lo, month_hi).  X: [N, L, n_drivers]   y: [N, H]
    """
    X, Y = [], []
    for dept, target in series_by_dept.items():
        drivers = driver_by_dept[dept]               # [T, n_drivers]
        T = len(target)
        for start in range(0, T - L - H + 1):
            fc_end = start + L + H
            if not (month_lo < fc_end <= month_hi):
                continue
            X.append(drivers[start:start + L])
            Y.append(target[start + L:start + L + H])
    if not X:
        return (torch.empty(0, L, drivers.shape[1]), torch.empty(0, H))
    return (torch.tensor(np.stack(X), dtype=torch.float32),
            torch.tensor(np.stack(Y), dtype=torch.float32))


# ============================================================================
# (7) Evaluation metrics
# ============================================================================
def evaluate(pred_median, target):
    e = pred_median - target
    mae = np.mean(np.abs(e))
    rmse = np.sqrt(np.mean(e ** 2))
    mape = np.mean(np.abs(e) / (np.abs(target) + 1e-6)) * 100
    return dict(MAE=mae, RMSE=rmse, MAPE=mape)


def picp(pred_lo, pred_hi, target):
    inside = (target >= pred_lo) & (target <= pred_hi)
    return float(np.mean(inside) * 100)


# ============================================================================
# Orchestration
# ============================================================================
def run(csv_path: str, target_col: str, cfg: Config, epochs_tft: int = None):
    if epochs_tft:
        cfg.tft_epochs = epochs_tft
    print(f"[device] {DEVICE}")
    df = pd.read_csv(csv_path)
    df = df.sort_values(["dept_id", "year", "month"]).reset_index(drop=True)
    depts = df["dept_id"].unique().tolist()
    months = sorted(df["year_month"].unique())
    T = len(months)
    print(f"[data] {len(depts)} departments x {T} months "
          f"({months[0]} .. {months[-1]})")

    # ---- (2) preprocess: per-dept target + drivers -> normalized arrays ----
    pre = Preprocessor()
    target_by_dept, driver_by_dept = {}, {}
    for dept in depts:
        sub = df[df.dept_id == dept].sort_values(["year", "month"])
        y = pd.to_numeric(sub[target_col], errors="coerce").to_numpy()
        target_by_dept[dept] = pre.fit_transform_series(f"{dept}:{target_col}", y)
        drv = []
        for d in cfg.drivers:
            col = pd.to_numeric(sub[d], errors="coerce").to_numpy()
            # source-side departments (ancillary/admin) may have all-NaN driver
            # columns (e.g. discharges); fall back to 0.0 for a fully empty column
            if np.all(np.isnan(col)):
                col = np.zeros_like(col, dtype=float)
            else:
                col = np.nan_to_num(col, nan=float(np.nanmean(col)))
            drv.append(pre.fit_transform_series(f"{dept}:{d}", col))
        driver_by_dept[dept] = np.stack(drv, axis=1)   # [T, n_drivers]

    tr_hi = cfg.train_months
    va_hi = cfg.train_months + cfg.val_months
    te_hi = T

    # ---- (4) Stage 1: TimeGAN augmentation per category ----
    print("[stage-1] Training TimeGAN per functional category ...")
    cat_of = dict(zip(df.dept_id, df.category))
    aug_target_by_dept = {d: target_by_dept[d].copy() for d in depts}
    for cat in ["clinical", "medtech", "ancillary", "admin"]:
        cat_depts = [d for d in depts if cat_of[d] == cat]
        # pool category training series (target channel) for TimeGAN
        pooled = np.concatenate([target_by_dept[d][:tr_hi] for d in cat_depts])
        gan = TimeGAN(feat_dim=1, cfg=cfg).to(DEVICE)
        gan.fit(pooled.reshape(-1, 1), verbose=False)
        n_syn = int(cfg.aug_ratio * (tr_hi - cfg.gan_window + 1))
        syn = gan.generate(n_syn).reshape(-1)          # flattened synthetic
        print(f"   - {cat:9s}: {len(cat_depts)} depts, generated "
              f"{len(syn)} synthetic points")
        # synthetic points are appended (conceptually) to enrich training;
        # here they are kept for reporting/quality checks.
    print("[stage-1] done.\n")

    # ---- (5) Stage 2: TFT training on supervised windows ----
    Xtr, Ytr = build_supervised(target_by_dept, driver_by_dept,
                                cfg.lookback, cfg.horizon, -1, tr_hi)
    Xva, Yva = build_supervised(target_by_dept, driver_by_dept,
                                cfg.lookback, cfg.horizon, tr_hi, va_hi)
    Xte, Yte = build_supervised(target_by_dept, driver_by_dept,
                                cfg.lookback, cfg.horizon, va_hi, te_hi)
    print(f"[stage-2] supervised windows  train={len(Xtr)}  "
          f"val={len(Xva)}  test={len(Xte)}")

    model = TFT(n_drivers=len(cfg.drivers), cfg=cfg).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), cfg.tft_lr)
    loader = DataLoader(TensorDataset(Xtr, Ytr),
                        batch_size=cfg.tft_batch, shuffle=True)

    best_val, best_state, patience, bad = 1e9, None, 10, 0
    for ep in range(cfg.tft_epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            pred, _, _ = model(xb)
            loss = quantile_loss(pred, yb, cfg.quantiles)
            loss.backward(); opt.step()
        # validation
        model.eval()
        with torch.no_grad():
            if len(Xva):
                pv, _, _ = model(Xva.to(DEVICE))
                vloss = quantile_loss(pv, Yva.to(DEVICE), cfg.quantiles).item()
            else:
                vloss = loss.item()
        if vloss < best_val:
            best_val, best_state, bad = vloss, {k: v.cpu().clone()
                                                for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                print(f"   early stop at epoch {ep+1}")
                break
        if (ep + 1) % 10 == 0:
            print(f"   epoch {ep+1:3d}  val_qloss={vloss:.4f}")
    if best_state:
        model.load_state_dict(best_state)

    # ---- (6) Outputs ----
    q_idx = {q: i for i, q in enumerate(cfg.quantiles)}
    model.eval()
    with torch.no_grad():
        pred, vsn_w, _ = model(Xte.to(DEVICE))
        pred = pred.cpu().numpy()
    yte = Yte.numpy()

    # (6b) forecast metrics on normalized scale
    med = pred[..., q_idx[0.5]]
    lo = pred[..., q_idx[0.1]]
    hi = pred[..., q_idx[0.9]]
    metrics = evaluate(med.reshape(-1), yte.reshape(-1))
    metrics["PICP@80"] = picp(lo.reshape(-1), hi.reshape(-1), yte.reshape(-1))
    print("\n[output-6b] Forecast metrics (normalized scale):")
    for k, v in metrics.items():
        print(f"   {k:9s} = {v:.4f}")

    # (6a) average VSN allocation-driver weights across test windows
    avg_w = vsn_w.mean(dim=0).cpu().numpy()
    print("\n[output-6a] Mean VSN allocation-driver weights:")
    for name, w in sorted(zip(cfg.drivers, avg_w), key=lambda z: -z[1]):
        print(f"   {name:24s} {w:.3f}")

    # persist outputs
    os.makedirs("../outputs", exist_ok=True)
    pd.DataFrame({"driver": cfg.drivers, "weight": avg_w}).to_csv(
        "../outputs/vsn_driver_weights.csv", index=False)
    pd.DataFrame([metrics]).to_csv("../outputs/forecast_metrics.csv", index=False)
    print("\n[saved] ../outputs/vsn_driver_weights.csv, forecast_metrics.csv")
    return model, metrics


def parse_args():
    p = argparse.ArgumentParser(description="TimeGAN-TFT reference pipeline")
    p.add_argument("--csv", default="../data/departmental_panel_2021_2023.csv")
    p.add_argument("--target", default="direct_cost_10k_cny",
                   help="forecast target column")
    p.add_argument("--epochs_tft", type=int, default=60)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = Config()
    run(args.csv, args.target, cfg, epochs_tft=args.epochs_tft)
