#!/usr/bin/env python3
"""Write a MOCK explanations.json with exactly the schema explain_quality.py produces, so phase 4 can be tested
before the real run finishes.  Optionally also a mock explain_quality.csv and explain_global_seeds.csv.

  python make_mock.py --out mock/explanations.json --n-tp 15 --n-fp 10

Schema (one dict per case, seed 0, cases in the same order as `case` in explain_quality.csv):
  case_type             "true_liquidation" | "false_alarm"
  wallet, snapshot      str
  model_risk            float, GNN risk score 0-1
  liquidated_within_7d  bool (ground truth; NOT shown to the LLM)
  top_features          [{feature, mask, raw_value}]  8 features, GNNExplainer feature mask, sorted by mask desc
  own_edges_gnnexplainer, own_edges_pgexplainer   [{asset, type supply|borrow, usd_90d, score}]  up to 5
  neighbour_assets_gnnexplainer                   [{asset, mean_mask, n_edges}]                    up to 4
"""
import argparse, json, os, numpy as np, pandas as pd

FEATS = ["ltv_proxy", "n_liq_prior", "days_since_last_liq", "eth_dd_30d", "coll_ret_1d", "coll_ret_7d", "eth_ret_7d", "coll_vol_30d",
         "n_borrow_30d", "debt_usd", "supply_usd", "days_since_last_repay", "ltv_chg_7d", "n_assets_supplied", "n_assets_borrowed",
         "stable_debt_share", "n_repay_30d", "wallet_age_days"]
ASSETS = ["WETH", "USDC", "USDT", "WBTC", "DAI", "wstETH", "LINK", "cbETH"]


def raw(f, r):
    return {"ltv_proxy": r.uniform(.5, .98), "n_liq_prior": float(r.integers(0, 40)), "days_since_last_liq": float(r.integers(1, 300)),
            "eth_dd_30d": -r.uniform(0, .35), "coll_ret_1d": r.normal(0, .04), "coll_ret_7d": r.normal(-.03, .08), "eth_ret_7d": r.normal(-.02, .08),
            "coll_vol_30d": r.uniform(.2, 1.1), "n_borrow_30d": float(r.integers(0, 25)), "debt_usd": float(np.round(np.exp(r.uniform(6, 14)))),
            "supply_usd": float(np.round(np.exp(r.uniform(6, 14.5)))), "days_since_last_repay": float(r.integers(0, 200)), "ltv_chg_7d": r.normal(.03, .08),
            "n_assets_supplied": float(r.integers(1, 5)), "n_assets_borrowed": float(r.integers(1, 4)), "stable_debt_share": r.uniform(0, 1),
            "n_repay_30d": float(r.integers(0, 15)), "wallet_age_days": float(r.integers(30, 900))}[f]


def case(i, kind, r, flat=False):
    # informative features get high masks; some cases get a deliberately flat mask (the "weak ranking" situation)
    imp = r.permutation(FEATS[:9])[:3].tolist() if kind == "TP" else ["n_liq_prior", "ltv_proxy", r.choice(FEATS[3:9])]
    m = {f: r.uniform(.05, .45) for f in FEATS}
    for j, f in enumerate(imp): m[f] = .95 - .1 * j + r.uniform(-.03, .03)
    if flat: m = {f: r.uniform(.80, .90) for f in FEATS}
    top = sorted(m.items(), key=lambda kv: -kv[1])[:8]
    own = [dict(asset=a, type=t, usd_90d=float(np.round(np.exp(r.uniform(7, 13)))), score=round(float(r.uniform(.1, .95)), 3))
           for a, t in zip(r.choice(ASSETS, 3, replace=False), ["supply", "borrow", "borrow"])]
    own_ge = sorted(own, key=lambda e: -e["score"])
    own_pg = sorted([dict(e, score=round(float(np.clip(e["score"] + r.normal(0, .2), 0, 1)), 3)) for e in own], key=lambda e: -e["score"])
    nb = sorted([dict(asset=a, mean_mask=round(float(r.uniform(.55, .65)), 3), n_edges=int(r.integers(50, 20000))) for a in r.choice(ASSETS, 4, replace=False)],
                key=lambda d: -d["mean_mask"])                                     # near-uniform, like the real graph signal
    risk = r.uniform(.75, .99) if kind == "TP" else r.uniform(.6, .95)
    return dict(case_type="true_liquidation" if kind == "TP" else "false_alarm", wallet="0x" + "".join(r.choice(list("0123456789abcdef"), 40)),
                snapshot=str((pd.Timestamp("2025-06-01") + pd.Timedelta(weeks=int(r.integers(0, 20)))).date()), model_risk=round(float(risk), 4),
                liquidated_within_7d=kind == "TP", top_features=[dict(feature=f, mask=round(float(v), 3), raw_value=float(np.round(raw(f, r), 4))) for f, v in top],
                own_edges_gnnexplainer=own_ge, own_edges_pgexplainer=own_pg, neighbour_assets_gnnexplainer=nb)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="mock/explanations.json"); ap.add_argument("--n-tp", type=int, default=15)
    ap.add_argument("--n-fp", type=int, default=10); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    r = np.random.default_rng(a.seed); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    cases = [case(i, "TP", r, flat=(i % 7 == 6)) for i in range(a.n_tp)] + [case(i, "FP", r) for i in range(a.n_fp)]
    json.dump(cases, open(a.out, "w"), indent=1)
    d = os.path.dirname(a.out) or "."
    q = [dict(seed=0, case=ci, kind="TP" if c["case_type"] == "true_liquidation" else "FP", explainer="GNNExplainer", k=k, p_full=c["model_risk"],
              fid_plus=r.uniform(0, .02), fid_minus=r.uniform(0, .02), sparsity=1 - k, feat_fid_plus=r.uniform(.05, .6), feat_fid_minus=r.uniform(.1, .5))
         for ci, c in enumerate(cases) for k in (.05, .1, .2)]
    pd.DataFrame(q).to_csv(f"{d}/explain_quality.csv", index=False)
    g = pd.DataFrame({f"seed{s}": pd.Series({f: max(0, .03 - .002 * i + r.normal(0, .002)) for i, f in enumerate(FEATS)}) for s in range(3)})
    g["mean"] = g.mean(axis=1); g.sort_values("mean", ascending=False).to_csv(f"{d}/explain_global_seeds.csv")
    print(f"wrote {len(cases)} mock cases to {a.out} (+ explain_quality.csv, explain_global_seeds.csv in {d}/)")


if __name__ == "__main__":
    main()
