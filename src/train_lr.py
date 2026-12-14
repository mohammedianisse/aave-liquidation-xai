#!/usr/bin/env python3
"""Logistic Regression baseline (roadmap: 'start with Logistic Regression and XGBoost').  Same split, features and metrics.

  python train_lr.py --snapshots out/snapshots.parquet
"""
import argparse, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from train_xgb import evaluate, RULE_LIKE, LIQ_HIST, MARKET, DROP


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--snapshots", default="out/snapshots.parquet"); ap.add_argument("--out", default="lr_results.csv"); a = ap.parse_args()
    S = pd.read_parquet(a.snapshots); allf = [c for c in S.columns if c not in DROP]
    sets = {"ltv_proxy_only": ["ltv_proxy"], "all": allf, "all_minus_rule": [c for c in allf if c not in RULE_LIKE],
            "no_rule_no_liqhist": [c for c in allf if c not in RULE_LIKE + LIQ_HIST], "no_rule_no_liqhist_no_market": [c for c in allf if c not in RULE_LIKE + LIQ_HIST + MARKET]}
    tr, va, te = (S[S.split == s] for s in ("train", "val", "test")); rows = []
    for name, cols in sets.items():
        f = lambda d: np.sign(d[cols].values) * np.log1p(np.abs(d[cols].values)); Xtr = f(tr); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=300).fit((Xtr - mu) / sd, tr.y)
        for sp, d in (("val", va), ("test", te)): rows.append(dict(features=name, split=sp, **evaluate(d.y.values, m.predict_proba((f(d) - mu) / sd)[:, 1])))
    R = pd.DataFrame(rows); R.to_csv(a.out, index=False)
    for sp in ("val", "test"): print(f"\n=== {sp.upper()} ===\n" + R[R.split == sp].drop(columns="split").set_index("features").round(4).to_string())


if __name__ == "__main__":
    main()
