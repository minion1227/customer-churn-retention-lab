"""Capacity-based ranking metrics, computed per scoring week."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def top_k_mask(score: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask of the k highest scores (stable: earlier rows win exact ties)."""
    order = np.argsort(-score, kind="stable")
    mask = np.zeros(len(score), dtype=bool)
    mask[order[: min(k, len(score))]] = True
    return mask


def week_metrics(y: np.ndarray, score: np.ndarray, k: int) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    top = top_k_mask(score, k)
    hits = int(y[top].sum())
    positives = int(y.sum())
    base_rate = y.mean() if len(y) else np.nan
    prec = hits / min(k, len(y))
    rec = hits / positives if positives else np.nan
    max_rec = min(k, positives) / positives if positives else np.nan
    f1 = 2 * prec * rec / (prec + rec) if positives and (prec + rec) > 0 else 0.0
    return {
        "n_accounts": len(y),
        "n_churners": positives,
        "base_rate": base_rate,
        "hits_at_k": hits,
        "precision_at_k": prec,
        "recall_at_k": rec,
        "normalized_recall_at_k": rec / max_rec if positives else np.nan,
        "lift_at_k": prec / base_rate if base_rate else np.nan,
        "f1_at_k": f1,
        "pr_auc": average_precision_score(y, score) if 0 < positives < len(y) else np.nan,
        "roc_auc": roc_auc_score(y, score) if 0 < positives < len(y) else np.nan,
    }


def weekly_metrics(
    df: pd.DataFrame, score_col: str, k: int, label_col: str = "churn_30d"
) -> pd.DataFrame:
    rows = []
    for week, g in df.groupby("scoring_date", sort=True):
        m = week_metrics(g[label_col].to_numpy(), g[score_col].to_numpy(), k)
        m["scoring_date"] = week
        rows.append(m)
    return pd.DataFrame(rows)


def summarize(weekly: pd.DataFrame) -> dict[str, float]:
    """Headline = mean of weekly values (each week is one Monday list)."""
    cols = [
        "precision_at_k",
        "recall_at_k",
        "normalized_recall_at_k",
        "lift_at_k",
        "f1_at_k",
        "pr_auc",
        "roc_auc",
        "hits_at_k",
        "base_rate",
    ]
    out = {c: float(weekly[c].mean()) for c in cols}
    out["precision_at_k_min"] = float(weekly["precision_at_k"].min())
    out["precision_at_k_max"] = float(weekly["precision_at_k"].max())
    out["n_weeks"] = int(len(weekly))
    return out


def paired_week_comparison(
    weekly_a: pd.DataFrame,
    weekly_b: pd.DataFrame,
    metric: str = "hits_at_k",
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """Compare model A vs B on the same weeks: mean paired difference, bootstrap CI over weeks,
    and a sign test on weekly wins (easy to explain: 'A beat B in 11 of 13 weeks')."""
    a = weekly_a.set_index("scoring_date")[metric]
    b = weekly_b.set_index("scoring_date")[metric]
    diff = (a - b.reindex(a.index)).to_numpy()
    rng = np.random.default_rng(seed)
    boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
    sign_p = stats.binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else np.nan
    return {
        "metric": metric,
        "mean_diff": float(diff.mean()),
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "weeks_a_better": wins,
        "weeks_b_better": losses,
        "weeks_tied": int((diff == 0).sum()),
        "sign_test_p": float(sign_p),
    }


def block_bootstrap_ci(
    diff: np.ndarray, block_len: int, n_boot: int = 10_000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Circular moving-block bootstrap CI for the mean of a weekly series.

    Adjacent Mondays share most of their accounts and their 30-day outcome windows overlap, so weekly
    differences are serially correlated and an iid bootstrap over weeks can be too narrow. Resampling
    runs of `block_len` contiguous weeks keeps that dependence. block_len = 1 is the iid bootstrap."""
    d = np.asarray(diff, dtype=float)
    n = len(d)
    b = max(1, min(block_len, n))
    n_blocks = -(-n // b)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(b)[None, None, :]) % n
    means = d[idx.reshape(n_boot, -1)[:, :n]].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def paired_with_blocks(
    weekly_a: pd.DataFrame,
    weekly_b: pd.DataFrame,
    metric: str = "hits_at_k",
    block_lens=(1, 2, 4, 6),
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict:
    """Paired weekly comparison plus how the CI moves when contiguous weeks are resampled together.
    The reported interval is the widest one across block lengths (the conservative choice)."""
    base = paired_week_comparison(weekly_a, weekly_b, metric, n_boot, seed)
    a = weekly_a.set_index("scoring_date")[metric]
    diff = (a - weekly_b.set_index("scoring_date")[metric].reindex(a.index)).to_numpy()
    cis = {int(L): block_bootstrap_ci(diff, int(L), n_boot, seed) for L in block_lens}
    lo, hi = min(c[0] for c in cis.values()), max(c[1] for c in cis.values())
    lag1 = float(pd.Series(diff).autocorr(1)) if len(diff) > 2 else float("nan")
    return {
        **base,
        "n_weeks": int(len(diff)),
        "lag1_autocorr": lag1,
        "block_ci": {str(L): list(c) for L, c in cis.items()},
        "ci_low_conservative": lo,
        "ci_high_conservative": hi,
    }


def calibration_summary(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    tab = (
        pd.DataFrame({"y": y, "p": p, "bin": q})
        .groupby("bin")
        .agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    )
    return {
        "brier": float(brier_score_loss(y, p)),
        "mean_abs_calibration_error": float(
            np.average(np.abs(tab["pred"] - tab["obs"]), weights=tab["n"])
        ),
        "table": tab.reset_index().to_dict(orient="records"),
    }


def gains_curve(y: np.ndarray, score: np.ndarray, max_k: int = 1000) -> pd.DataFrame:
    order = np.argsort(-np.asarray(score), kind="stable")
    ys = np.asarray(y)[order][:max_k]
    k = np.arange(1, len(ys) + 1)
    return pd.DataFrame({"k": k, "cum_hits": np.cumsum(ys), "precision": np.cumsum(ys) / k})
