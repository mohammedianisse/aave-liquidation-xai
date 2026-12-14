#!/usr/bin/env python3
"""Explainability for the liquidation models.  Run after train_xgb.py / train_gnn.py (same folder, same out/).

  python explain.py --snapshots out/snapshots.parquet --events out/events_usd.parquet --tokens tokens.csv

GLOBAL  : which features drive predictions?  GNN permutation importance (drop in test PR-AUC when a feature is shuffled)
          vs XGBoost SHAP (mean |contribution|).  Do the two models agree?  -> explain_global.csv, explain_global.png
LOCAL   : why is THIS wallet flagged?  GNNExplainer-style: learn a soft mask over (a) input features and (b) graph edges
          (the wallet's own supply/borrow edges + other wallets holding the same assets) that keeps the prediction while
          being as sparse as possible.  3 correctly flagged liquidations + 2 false alarms -> explain_local.txt
"""
import argparse, time, numpy as np, pandas as pd, torch, torch.nn.functional as F, xgboost as xgb
from sklearn.metrics import average_precision_score
import train_gnn as G
from train_xgb import RULE_LIKE, LIQ_HIST, MARKET, DROP


def load(a):
    S = pd.read_parquet(a.snapshots); S = S[S.split != "embargo"].reset_index(drop=True); S["snapshot_date"] = pd.to_datetime(S.snapshot_date)
    EV = pd.read_parquet(a.events, columns=["ts", "event", "asset", "wallet", "usd"]); EV["ts"] = pd.to_datetime(EV.ts)
    graphs, G.N_A[0] = G.build_graphs(S, EV)
    snap_split = {t: g.split.iloc[0] for t, g in S.groupby("snapshot_td")}; ts_sorted = sorted(snap_split)
    ids = {sp: np.array([i for i, t in enumerate(ts_sorted) if snap_split[t] == sp]) for sp in ("train", "val", "test")}
    cols = [c for c in S.columns if c not in DROP]
    Xr = S[cols].values.astype(np.float64); Xr = np.sign(Xr) * np.log1p(np.abs(Xr))
    tr = np.concatenate([graphs[i]["rows"] for i in ids["train"]]); mu, sd = Xr[tr].mean(0), Xr[tr].std(0) + 1e-6
    return S, graphs, ids, cols, ((Xr - mu) / sd).astype(np.float32), S.y.values.astype(np.float32)


def global_importance(S, graphs, ids, cols, X, y, model, seed):
    rng = np.random.default_rng(seed); rows = np.concatenate([graphs[i]["rows"] for i in ids["test"]]); yt = y[rows]
    base = average_precision_score(yt, G.predict(model, graphs, ids["test"], X)); gnn = {}
    for j, c in enumerate(cols):
        keep = X[rows, j].copy(); X[rows, j] = keep[rng.permutation(len(rows))]
        gnn[c] = base - average_precision_score(yt, G.predict(model, graphs, ids["test"], X)); X[rows, j] = keep
        print(f"  permuted {c:<28} PR-AUC drop {gnn[c]:+.4f}", flush=True)
    # XGBoost on the raw (un-logged) features, same split, SHAP via native pred_contribs
    tr = S[S.split == "train"]; va = S[S.split == "val"]; te = S[S.split == "test"]
    spw = (len(tr) - tr.y.sum()) / max(tr.y.sum(), 1)
    m = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, scale_pos_weight=min(spw, 50),
                          eval_metric="aucpr", early_stopping_rounds=50, tree_method="hist", random_state=seed, n_jobs=-1).fit(tr[cols], tr.y, eval_set=[(va[cols], va.y)], verbose=False)
    smp = te.sample(min(100000, len(te)), random_state=seed)
    contrib = m.get_booster().predict(xgb.DMatrix(smp[cols]), pred_contribs=True)[:, :-1]
    shap = pd.Series(np.abs(contrib).mean(0), index=cols)
    D = pd.DataFrame({"gnn_perm_drop": pd.Series(gnn), "xgb_mean_abs_shap": shap})
    D["gnn_rank"] = D.gnn_perm_drop.rank(ascending=False); D["xgb_rank"] = D.xgb_mean_abs_shap.rank(ascending=False)
    D = D.sort_values("gnn_perm_drop", ascending=False); D.to_csv("explain_global.csv")
    print("\n=== GLOBAL importance (test) ===\n" + D.round(4).to_string())
    print(f"\nRank agreement GNN vs XGBoost (Spearman): {D.gnn_rank.corr(D.xgb_rank, method='spearman'):.2f}")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        T = D.head(12).iloc[::-1]; fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        ax[0].barh(T.index, T.gnn_perm_drop, color="#3b6fb6"); ax[0].set_title("GNN: PR-AUC drop when shuffled")
        ax[1].barh(T.index, T.xgb_mean_abs_shap, color="#c46a2d"); ax[1].set_title("XGBoost: mean |SHAP|"); plt.tight_layout(); plt.savefig("explain_global.png", dpi=150)
    except Exception as e: print("plot skipped:", e)
    return D


def explain_case(model, graphs, gi, local, X, cols, steps, sym):
    g = graphs[gi]; x = torch.from_numpy(X[g["rows"]]); w = torch.from_numpy(g["w"]); a = torch.from_numpy(g["a"]); ef = torch.from_numpy(g["ef"])
    for p in model.parameters(): p.requires_grad_(False)
    direct = g["w"] == local; my_assets = np.unique(g["a"][direct]); hop2 = np.isin(g["a"], my_assets) & ~direct       # other wallets holding my assets
    sub = np.flatnonzero(direct | hop2); sub_t = torch.from_numpy(sub); isd = torch.from_numpy(direct[sub])
    em = torch.nn.Parameter(torch.zeros(len(sub))); fm = torch.nn.Parameter(torch.zeros(x.shape[1]))
    opt = torch.optim.Adam([em, fm], lr=0.05); model.eval()
    fwd = lambda xm, ew: model(xm, w, a, ef, 1, ew=ew)[local]
    with torch.no_grad(): p_full = torch.sigmoid(fwd(x, None)).item()
    for _ in range(steps):
        opt.zero_grad(); me, mf = torch.sigmoid(em), torch.sigmoid(fm)
        ew = torch.ones(len(w)).index_put((sub_t,), me); logit = fwd(x * mf, ew)
        ent = lambda m: -(m * torch.log(m + 1e-9) + (1 - m) * torch.log(1 - m + 1e-9)).mean()
        loss = F.binary_cross_entropy_with_logits(logit, torch.tensor(p_full)) + 0.01 * me[isd].sum() + 0.5 * me[~isd].mean() + 0.03 * mf.sum() + 0.05 * (ent(me) + ent(mf))   # keep the ORIGINAL prediction, as sparse as possible
        loss.backward(); opt.step()
    with torch.no_grad():
        me, mf = torch.sigmoid(em).numpy(), torch.sigmoid(fm).numpy(); ew = torch.ones(len(w)).index_put((sub_t,), torch.sigmoid(em)); p_mask = torch.sigmoid(fwd(x * torch.sigmoid(fm), ew)).item()
    feats = pd.Series(mf, index=cols).sort_values(ascending=False)
    de = pd.DataFrame({"asset": [sym(i) for i in g["a"][sub][direct[sub]]], "type": np.where(g["ef"][sub][direct[sub], 0] > 0.5, "borrow", "supply"),
                       "usd": np.expm1(g["ef"][sub][direct[sub], 1]).round(0), "mask": me[direct[sub]]}).sort_values("mask", ascending=False)
    ha = pd.DataFrame({"asset": [sym(i) for i in g["a"][sub][~direct[sub]]], "mask": me[~direct[sub]]}).groupby("asset").mask.agg(["mean", "count"]).sort_values("mean", ascending=False)
    return p_full, p_mask, feats, de, ha


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--snapshots", default="out/snapshots.parquet"); ap.add_argument("--events", default="out/events_usd.parquet")
    ap.add_argument("--tokens", default="tokens.csv"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps", type=int, default=200); ap.add_argument("--n-tp", type=int, default=3); ap.add_argument("--n-fp", type=int, default=2)
    a = ap.parse_args(); t0 = time.time()
    S, graphs, ids, cols, X, y = load(a); print(f"data ready ({time.time() - t0:.0f}s); training the GNN (seed {a.seed}) on ALL features: {len(cols)}")
    G.run("GNN", True, X, y, graphs, ids, S, a.seed, a.epochs, 2, 4); model = G.LAST["model"]; print(f"GNN trained ({time.time() - t0:.0f}s)")
    tok = pd.read_csv(a.tokens); tok["asset"] = tok.asset.str.lower(); symmap = dict(zip(tok.asset, tok.symbol)); sym = lambda i: symmap.get(G.ASSETS[i], G.ASSETS[i][:8])
    global_importance(S, graphs, ids, cols, X, y, model, a.seed)
    # ---- local cases: highest-scored test wallet-weeks; true liquidations first, then false alarms
    P, where = [], []
    for i in ids["test"]:
        P.append(G.predict(model, graphs, [i], X)); where += [(i, k) for k in range(len(graphs[i]["rows"]))]
    P = np.concatenate(P); rows = np.concatenate([graphs[i]["rows"] for i in ids["test"]]); order = np.argsort(-P); picked, seen = [], set()
    for kind, n in (("TRUE POSITIVE (was liquidated)", a.n_tp), ("FALSE ALARM (not liquidated)", a.n_fp)):
        cnt = 0
        for j in order:
            want = y[rows[j]] == (1 if kind.startswith("TRUE") else 0); wal = S.wallet.iloc[rows[j]]
            if want and wal not in seen: picked.append((kind, j)); seen.add(wal); cnt += 1
            if cnt == n: break
    out = []
    for kind, j in picked:
        gi, loc = where[j]; r = S.iloc[rows[j]]
        pf, pm, feats, de, ha = explain_case(model, graphs, gi, loc, X, cols, a.steps, sym)
        txt = [f"\n##### {kind}: wallet {r.wallet[:10]}..  snapshot {r.snapshot_date.date()}  | model risk {pf:.3f} (with mask {pm:.3f})",
               f"  position: supply ${r.supply_usd:,.0f}  debt ${r.debt_usd:,.0f}  LTV {r.ltv_proxy:.2f}  prior liquidations {int(r.n_liq_prior)}  7d LTV change {r.ltv_chg_7d:+.2f}  ETH 30d drawdown {r.eth_dd_30d:.1%}",
               "  features the prediction depends on (mask 0-1; the rest are < " + f"{feats.iloc[6]:.2f}):  " + ", ".join(f"{k} {v:.2f}" for k, v in feats.head(6).items()),
               "  this wallet's own positions that matter:\n" + (de.head(5).to_string(index=False) if len(de) else "    (none)"),
               "  other wallets holding the same assets (mean edge mask, #edges):\n" + (ha.head(4).round(2).to_string() if len(ha) else "    (none)")]
        out.append("\n".join(txt)); print(out[-1])
    open("explain_local.txt", "w").write("\n".join(out)); print(f"\nSaved explain_global.csv, explain_global.png, explain_local.txt ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
