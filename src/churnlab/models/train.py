"""Train and compare: usage-drop rule vs logistic regression vs decision tree vs random forest
vs XGBoost vs a PyTorch MLP. Tune on the validation weeks; report once on the test weeks."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from churnlab.evaluation.metrics import summarize, weekly_metrics
from churnlab.models.baseline import UsageDropRule, select_rule
from churnlab.models.features import (
    FEATURES,
    TARGET,
    add_derived,
    linear_preprocessor,
    tree_preprocessor,
)

XGB_SPACE = {
    "n_estimators": [200, 300, 400],
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.03, 0.05, 0.08, 0.1],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "min_child_weight": [1, 5, 20, 50],
    "reg_lambda": [1.0, 5.0, 10.0],
}


@dataclass
class ModelResult:
    name: str
    params: dict
    val_summary: dict
    fit_seconds: float
    tuning_log: list = field(default_factory=list)


def split_blocks(snap: pd.DataFrame) -> dict[str, pd.DataFrame]:
    snap = add_derived(snap[snap["label_complete"]])
    return {
        b: snap[snap["block"] == b].reset_index(drop=True)
        for b in ("train", "val", "test", "experiment")
    }


def score_frame(model, df: pd.DataFrame) -> np.ndarray:
    if isinstance(model, UsageDropRule):
        return model.predict_score(df)
    return model.predict_proba(df[FEATURES])[:, 1]


def evaluate(model, df: pd.DataFrame, k: int) -> tuple[pd.DataFrame, dict]:
    tmp = df[["scoring_date", "account_id", TARGET]].copy()
    tmp["score"] = score_frame(model, df)
    wk = weekly_metrics(tmp, "score", k)
    return wk, summarize(wk)


def make_candidates(random_state: int) -> dict[str, list[tuple[dict, Pipeline]]]:
    """Each model family -> list of (params, unfitted pipeline) to try on validation."""
    from churnlab.models.mlp import TorchMLPClassifier

    lr = [
        (
            {"C": c},
            Pipeline(
                [("prep", linear_preprocessor()), ("clf", LogisticRegression(C=c, max_iter=2000))]
            ),
        )
        for c in (0.01, 0.1, 1.0)
    ]
    tree = [
        (
            {"max_depth": d},
            Pipeline(
                [
                    ("prep", tree_preprocessor()),
                    (
                        "clf",
                        DecisionTreeClassifier(
                            max_depth=d, min_samples_leaf=300, random_state=random_state
                        ),
                    ),
                ]
            ),
        )
        for d in (3, 4, 5)
    ]
    rf = [
        (
            {"min_samples_leaf": leaf},
            Pipeline(
                [
                    ("prep", tree_preprocessor()),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=300,
                            min_samples_leaf=leaf,
                            max_features="sqrt",
                            max_samples=0.3,
                            n_jobs=-1,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
        )
        for leaf in (20, 80)
    ]
    mlp = [
        (
            {"hidden": h, "epochs": 6},
            Pipeline(
                [
                    ("prep", linear_preprocessor()),
                    ("clf", TorchMLPClassifier(hidden=h, epochs=6, random_state=random_state)),
                ]
            ),
        )
        for h in ((64, 32), (128, 64))
    ]
    return {"logistic_regression": lr, "decision_tree": tree, "random_forest": rf, "mlp_torch": mlp}


def xgb_candidates(n_iter: int, random_state: int) -> list[tuple[dict, Pipeline]]:
    out = []
    for params in ParameterSampler(XGB_SPACE, n_iter=n_iter, random_state=random_state):
        clf = XGBClassifier(
            objective="binary:logistic",
            tree_method="hist",
            n_jobs=-1,
            random_state=random_state,
            eval_metric="aucpr",
            **params,
        )
        out.append((params, Pipeline([("prep", tree_preprocessor()), ("clf", clf)])))
    return out


def tune_family(name, candidates, train, val, k) -> tuple[ModelResult, Pipeline]:
    """Pick the candidate with the best mean weekly precision@k on validation (PR-AUC breaks ties)."""
    best, best_key, log = None, None, []
    for params, pipe in candidates:
        t0 = time.time()
        pipe.fit(train[FEATURES], train[TARGET])
        secs = time.time() - t0
        _, s = evaluate(pipe, val, k)
        log.append(
            {
                "params": params,
                "val_precision_at_k": s["precision_at_k"],
                "val_pr_auc": s["pr_auc"],
                "fit_seconds": round(secs, 1),
            }
        )
        key = (round(s["precision_at_k"], 4), s["pr_auc"])
        if best_key is None or key > best_key:
            best_key, best = key, (params, pipe, s, secs)
        print(
            f"  {name} {params} -> val P@{k}={s['precision_at_k']:.3f} PR-AUC={s['pr_auc']:.3f} ({secs:.0f}s)"
        )
    params, pipe, s, secs = best
    return ModelResult(name, params, s, secs, log), pipe


def run_model_comparison(
    snap: pd.DataFrame,
    k: int,
    out_dir: Path,
    xgb_iter: int = 20,
    random_state: int = 42,
    families: list[str] | None = None,
) -> dict:
    blocks = split_blocks(snap)
    train, val, test = blocks["train"], blocks["val"], blocks["test"]
    print(f"rows: train={len(train):,} val={len(val):,} test={len(test):,}")
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = make_candidates(random_state)
    candidates["xgboost"] = xgb_candidates(xgb_iter, random_state)
    if families:
        candidates = {f: c for f, c in candidates.items() if f in families}

    results: dict[str, ModelResult] = {}
    chosen: dict[str, Pipeline] = {}
    rule, rule_log = select_rule(val, k)
    _, rule_val = evaluate(rule, val, k)
    results["usage_drop_rule"] = ModelResult(
        "usage_drop_rule", {"variant": rule.variant}, rule_val, 0.0, rule_log
    )
    print(
        f"usage rule: chose '{rule.variant}' on validation (P@{k}={rule_val['precision_at_k']:.3f})"
    )
    for name, cands in candidates.items():
        print(f"tuning {name} ({len(cands)} candidates)")
        res, _ = tune_family(name, cands, train, val, k)
        results[name] = res
        chosen[name] = res.params

    # Refit the chosen configuration of each family on train + val, then score test ONCE.
    trainval = pd.concat([train, val], ignore_index=True)
    final_models: dict[str, object] = {"usage_drop_rule": rule}
    all_cands = make_candidates(random_state)
    all_cands["xgboost"] = xgb_candidates(xgb_iter, random_state)
    for name, params in chosen.items():
        pipe = next(p for prm, p in all_cands[name] if prm == params)
        pipe.fit(trainval[FEATURES], trainval[TARGET])
        final_models[name] = pipe
        joblib.dump(pipe, out_dir / f"{name}.joblib")

    test_scores = test[
        [
            "scoring_date",
            "account_id",
            TARGET,
            "churn_type",
            "plan",
            "billing_cycle",
            "in_dunning",
            "tenure_days",
            "industry",
        ]
    ].copy()
    summary = {}
    weekly_all = []
    for name, model in final_models.items():
        test_scores[f"score_{name}"] = score_frame(model, test)
        wk, s = evaluate(model, test, k)
        wk["model"] = name
        weekly_all.append(wk)
        summary[name] = {
            "val": results[name].val_summary,
            "test": s,
            "params": results[name].params,
            "tuning_log": results[name].tuning_log,
        }
    weekly = pd.concat(weekly_all, ignore_index=True)
    test_scores.to_parquet(out_dir / "test_scores.parquet", index=False)
    weekly.to_csv(out_dir / "test_weekly_metrics.csv", index=False)
    with open(out_dir / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    return {
        "summary": summary,
        "weekly": weekly,
        "test_scores": test_scores,
        "models": final_models,
    }


def fit_production_model(
    snap: pd.DataFrame, params: dict, out_dir: Path, random_state: int = 42, k: int = 100
):
    """Production model for the experiment period: the chosen XGBoost config fit on train + val,
    then calibrated on the test block (the newest labels that closed before the experiment starts)
    so its probabilities can be used for expected-value decisions. The calibrator is chosen by a
    pre-specified rule in `churnlab.models.calibration` and must preserve the ranking."""
    from churnlab.models.calibration import fit_calibrated

    blocks = split_blocks(snap)
    fit_df = pd.concat([blocks["train"], blocks["val"]], ignore_index=True)
    clf = XGBClassifier(
        objective="binary:logistic",
        tree_method="hist",
        n_jobs=-1,
        random_state=random_state,
        eval_metric="aucpr",
        **params,
    )
    pipe = Pipeline([("prep", tree_preprocessor()), ("clf", clf)])
    pipe.fit(fit_df[FEATURES], fit_df[TARGET])
    # Calibrate on the later, held-out test block (time-ordered; never random CV folds).
    cal_df = blocks["test"][blocks["test"]["label_complete"]]
    calibrated = fit_calibrated(
        pipe,
        cal_df[FEATURES],
        cal_df[TARGET].to_numpy(),
        cal_df["scoring_date"].to_numpy(),
        (cal_df["in_dunning"] == 0).to_numpy(),
        k,
    )
    joblib.dump(calibrated, out_dir / "production_model.joblib")
    with open(out_dir / "calibration_selection.json", "w", encoding="utf-8") as f:
        json.dump(calibrated.selection, f, indent=2)
    return calibrated, pipe
