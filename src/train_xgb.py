#!/usr/bin/env python3
"""XGBoost baseline on out/snapshots.parquet. 3 feature sets x N seeds, evaluated on val and test.

  python train_xgb.py --snapshots out/snapshots.parquet --seeds 5

Metrics: PR-AUC (main), ROC-AUC, and recall/precision when only the top 1% / 5% riskiest wallet-weeks raise an alert.
Early stopping uses the VALIDATION split only; test is touched once at the end. mean +- std over seeds.
"""
import argparse, numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

RULE_LIKE = ["supply_usd", "debt_usd", "ltv_proxy"]
LIQ_HIST = ["n_liq_prior", "days_since_last_liq"]
MARKET = ["coll_ret_1d", "coll_ret_7d", "debt_ret_1d", "debt_ret_7d", "ltv_chg_7d", "coll_vol_30d", "eth_ret_7d", "eth_dd_30d"]
DROP = {"snapshot_td", "wallet_code", "y", "split", "wallet", "snapshot_date"}


def alert_stats(y, p, frac):
    n = max(1, int(round(len(y) * frac))); top = np.argsort(-p)[:n]
    return y[top].sum() / max(y.sum(), 1), y[top].mean()          # recall, precision at that alert rate


def evaluate(y, p):
    r1, p1 = alert_stats(y, p, 0.01); r5, p5 = alert_stats(y, p, 0.05)
    return dict(pr_auc=average_precision_score(y, p), roc_auc=roc_auc_score(y, p), recall_top1=r1, prec_top1=p1, recall_top5=r5, prec_top5=p5)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--snapshots", default="out/snapshots.parquet")
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--tuned", action="store_true", help="stronger regularisation (shallower trees, bigger leaves)"); ap.add_argument("--out", default="xgb_results.csv")
    a = ap.parse_args()
    S = pd.read_parquet(a.snapshots); allf = [c for c in S.columns if c not in DROP]
    sets = {"ltv_proxy_only": ["ltv_proxy"], "all": allf, "all_minus_rule": [c for c in allf if c not in RULE_LIKE],
            "no_rule_no_liqhist": [c for c in allf if c not in RULE_LIKE + LIQ_HIST],
            "no_rule_no_liqhist_no_market": [c for c in allf if c not in RULE_LIKE + LIQ_HIST + MARKET],
            "market_only": [c for c in allf if c in MARKET]}
    tr, va, te = (S[S.split == s] for s in ("train", "val", "test"))
    print(f"train {len(tr)} ({tr.y.sum()} pos) | val {len(va)} ({va.y.sum()}) | test {len(te)} ({te.y.sum()})   [embargo rows excluded]")
    spw = (len(tr) - tr.y.sum()) / max(tr.y.sum(), 1); rows = []; imp = {}
    for name, cols in sets.items():
        for seed in range(a.seeds):
            m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03 if a.tuned else 0.05, max_depth=3 if a.tuned else 5, subsample=0.7 if a.tuned else 0.8, colsample_bytree=0.6 if a.tuned else 0.8, min_child_weight=100 if a.tuned else 5, reg_lambda=20.0 if a.tuned else 1.0,
                                  scale_pos_weight=min(spw, 50), eval_metric="aucpr", early_stopping_rounds=50, tree_method="hist", random_state=seed, n_jobs=-1)
            m.fit(tr[cols], tr.y, eval_set=[(va[cols], va.y)], verbose=False)
            for sp, d in (("val", va), ("test", te)):
                rows.append(dict(features=name, seed=seed, split=sp, best_iter=m.best_iteration, **evaluate(d.y.values, m.predict_proba(d[cols])[:, 1])))
            if seed == 0: imp[name] = pd.Series(m.feature_importances_, index=cols).sort_values(ascending=False)
    R = pd.DataFrame(rows); R.to_csv(a.out, index=False)
    g = R.groupby(["split", "features"])[["pr_auc", "roc_auc", "recall_top1", "prec_top1", "recall_top5", "prec_top5"]].agg(["mean", "std"]).round(4)
    for sp in ("val", "test"):
        base = va.y.mean() if sp == "val" else te.y.mean()
        print(f"\n=== {sp.upper()}  (random PR-AUC = {base:.4f}) ==="); print(g.loc[sp].to_string())
    print("\nTop features (seed 0, 'all'):"); print(imp["all"].head(8).round(3).to_string())
    print("\nTop features (seed 0, 'all_minus_rule'):"); print(imp["all_minus_rule"].head(8).round(3).to_string())


if __name__ == "__main__":
    main()
