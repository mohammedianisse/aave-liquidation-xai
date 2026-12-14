#!/usr/bin/env python3
"""Phase 3: PGExplainer + explanation QUALITY (fidelity, sparsity, stability).  Same folder as train_gnn.py / explain.py.

  python explain_quality.py --snapshots out/snapshots.parquet --events out/events_usd.parquet --tokens tokens.csv --seeds 3

What it does
  1. Trains (or reloads from models/) the edge-aware GNN-bip on ALL features, one model per seed.
  2. Picks the same test cases for every seed: the highest-risk true liquidations and false alarms by MEAN score over seeds.
  3. Explains every case with four explainers:
       GNNExplainer  per-case optimised soft masks over edges AND features (size + entropy penalties)
       PGExplainer   one small MLP trained once on TRAIN snapshots, then explains any wallet in one forward pass (edges only)
       Saliency      |gradient| of the risk logit w.r.t. each edge weight / input feature (cheap baseline)
       Random        random ranking (the floor every explainer must beat)
  4. Scores them:
       fidelity+  (necessity)   p_full - p(top-k edges REMOVED)          higher = the explanation found edges that matter
       fidelity-  (sufficiency) |p_full - p(ONLY top-k edges kept)|       lower  = the explanation alone reproduces the prediction
       sparsity                 1 - k / (#candidate edges), at k = 5%, 10%, 20% of the candidate edges
       feature fidelity+/-      same idea with the top-3 features set to their training mean (0 after standardising)
       stability                Jaccard of top-10% edge sets and Spearman of feature masks: across model seeds, and across
                                two GNNExplainer restarts on the same model
       global stability         permutation importance of every feature, per seed; Spearman between seeds
  Edges are truly removed from the graph when scoring (not just down-weighted), the same way for every explainer.

Outputs: explain_quality.csv (per case/explainer/seed/k), explain_stability.csv, explain_global_seeds.csv,
         explanations.json (structured per-case explanations, seed 0: the input for the LLM explanation layer, phase 4).
"""
import argparse, json, os, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
import train_gnn as G
from explain import load

KS = (0.05, 0.10, 0.20)
ent = lambda m: -(m * torch.log(m + 1e-9) + (1 - m) * torch.log(1 - m + 1e-9)).mean()


# ---------------------------------------------------------------- model + graph helpers
def tensors(graphs, gi, X):
    g = graphs[gi]
    return torch.from_numpy(X[g["rows"]]), torch.from_numpy(g["w"]), torch.from_numpy(g["a"]), torch.from_numpy(g["ef"])


def candidates(g, loc):
    """edges that can explain wallet `loc`: its own supply/borrow edges + edges of other wallets on the same assets."""
    direct = g["w"] == loc; hop2 = np.isin(g["a"], np.unique(g["a"][direct])) & ~direct
    sub = np.flatnonzero(direct | hop2); return sub, direct[sub]


def prob(model, T, loc, x=None, keep=None, ew=None):
    xx, w, a, ef = T; x = xx if x is None else x
    if keep is not None: w, a, ef = w[keep], a[keep], ef[keep]
    return torch.sigmoid(model(x, w, a, ef, 1, ew=ew)[loc])


def logit_of(model, T, loc, x=None, ew=None):
    xx, w, a, ef = T; return model(xx if x is None else x, w, a, ef, 1, ew=ew)[loc]


def embeddings(model, T):
    x, w, a, ef = T
    with torch.no_grad():
        hw = model.enc(x); ha = model.aemb.weight.clone()
        for l in model.L: hw, ha = l(hw, ha, w, a, ef)
    return hw, ha


def get_model(seed, X, y, graphs, ids, S, epochs, mdir):
    path = f"{mdir}/gnn_bip_all_seed{seed}.pt"; os.makedirs(mdir, exist_ok=True)
    model = G.make_model(True, X.shape[1])
    if os.path.exists(path): model.load_state_dict(torch.load(path)); print(f"  seed {seed}: loaded {path}")
    else:
        r = G.run("GNN-bip", True, X, y, graphs, ids, S, seed, epochs, 2, 4); model = G.LAST["model"]; torch.save(model.state_dict(), path)
        print(f"  seed {seed}: trained, test PR-AUC {r[-1]['pr_auc']:.4f}, saved {path}")
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model


# ---------------------------------------------------------------- explainers (each returns edge scores over `sub`, feature scores or None)
def gnnexplainer(model, T, loc, sub, steps, init_seed):
    """Two masks, learned separately so the strong feature signal does not swamp the weak graph signal:
       edges    keep the risk LOGIT (probabilities near 0.99 are saturated and would hide which edges matter)
       features keep the predicted class (log-probability), as in the original GNNExplainer"""
    x, w = T[0], T[1]; gen = torch.Generator().manual_seed(init_seed); sub_t = torch.from_numpy(sub)
    with torch.no_grad(): target = logit_of(model, T, loc); cls = float(target > 0)
    em = nn.Parameter(1.0 + 0.5 * torch.randn(len(sub), generator=gen)); opt = torch.optim.Adam([em], lr=0.05)
    for _ in range(steps):
        opt.zero_grad(); me = torch.sigmoid(em); lg = logit_of(model, T, loc, ew=torch.ones(len(w)).index_put((sub_t,), me))
        ((lg - target) ** 2 + 0.1 * me.mean() + 0.05 * ent(me)).backward(); opt.step()
    fm = nn.Parameter(1.0 + 0.5 * torch.randn(x.shape[1], generator=gen)); opt = torch.optim.Adam([fm], lr=0.05)
    for _ in range(steps):
        opt.zero_grad(); mf = torch.sigmoid(fm); lg = logit_of(model, T, loc, x=x * mf)
        (F.binary_cross_entropy_with_logits(lg, torch.tensor(cls)) + 0.5 * mf.mean() + 0.1 * ent(mf)).backward(); opt.step()
    return torch.sigmoid(em).detach().numpy(), torch.sigmoid(fm).detach().numpy()


def saliency(model, T, loc, sub):
    x, w = T[0], T[1]; ew = torch.ones(len(w), requires_grad=True); xg = x.clone().requires_grad_(True)
    logit = model(xg, T[1], T[2], T[3], 1, ew=ew)[loc]; logit.backward()
    return ew.grad[sub].abs().numpy(), (xg.grad[loc] * xg[loc]).abs().detach().numpy()        # grad x input for features


class PGExplainer(nn.Module):
    """edge mask = MLP([h_wallet(edge), h_asset(edge), edge feats, h_target]).  Trained once, then inductive."""
    def __init__(s, h=64):
        super().__init__(); s.mlp = nn.Sequential(nn.Linear(3 * h + 3, 64), nn.ReLU(), nn.Linear(64, 1))

    def logits(s, hw, ha, T, loc, sub):
        w, a, ef = T[1][sub], T[2][sub], T[3][sub]
        return s.mlp(torch.cat([hw[w], ha[a], ef, hw[loc].expand(len(sub), -1)], 1)).squeeze(1)


def train_pg(model, graphs, ids, X, iters, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); pg = PGExplainer(); opt = torch.optim.Adam(pg.parameters(), lr=3e-3)
    for it in range(iters):
        gi = rng.choice(ids["train"]); T = tensors(graphs, gi, X)
        with torch.no_grad(): L = model(*T, 1); P = torch.sigmoid(L).numpy()
        loc = rng.choice(len(P), p=P / P.sum())                     # train on wallets the model thinks are risky
        sub, isd = candidates(graphs[gi], loc)
        if len(sub) == 0: continue
        hw, ha = embeddings(model, T); lg = pg.logits(hw, ha, T, loc, sub); tau = 5.0 * (0.2 ** (it / iters))        # temperature 5 -> 1
        u = torch.rand(len(sub)).clamp(1e-6, 1 - 1e-6); m = torch.sigmoid((torch.log(u) - torch.log(1 - u) + lg) / tau)   # concrete relaxation
        ew = torch.ones(len(T[1])).index_put((torch.from_numpy(sub),), m)
        loss = (logit_of(model, T, loc, ew=ew) - L[loc]) ** 2 + 0.03 * m.mean() + 0.05 * ent(torch.sigmoid(lg))
        opt.zero_grad(); loss.backward(); opt.step()
    pg.eval(); return pg


# ---------------------------------------------------------------- metrics
def topk(scores, frac): return np.argsort(-scores)[:max(1, int(round(len(scores) * frac)))]


def edge_fidelity(model, T, loc, sub, scores, p_full):
    out = {}
    for k in KS:
        top = sub[topk(scores, k)]; n = len(T[1])
        rm = np.ones(n, bool); rm[top] = False                                         # remove the explanation
        only = np.ones(n, bool); only[sub] = False; only[top] = True                   # keep only the explanation among candidates
        with torch.no_grad(): pr, po = prob(model, T, loc, keep=torch.from_numpy(rm)).item(), prob(model, T, loc, keep=torch.from_numpy(only)).item()
        out[k] = dict(fid_plus=p_full - pr, fid_minus=abs(p_full - po), sparsity=1 - len(top) / len(sub))
    return out


def feat_fidelity(model, T, loc, fscores, p_full, k=3):
    x = T[0]; top = np.argsort(-fscores)[:k]
    xr = x.clone(); xr[loc, top] = 0.0; xo = torch.zeros_like(x[loc]); xo[top] = x[loc, top]; xk = x.clone(); xk[loc] = xo
    with torch.no_grad(): return dict(feat_fid_plus=p_full - prob(model, T, loc, x=xr).item(), feat_fid_minus=abs(p_full - prob(model, T, loc, x=xk).item()))


def jacc(a, b): a, b = set(a), set(b); return len(a & b) / max(1, len(a | b))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--snapshots", default="out/snapshots.parquet"); ap.add_argument("--events", default="out/events_usd.parquet")
    ap.add_argument("--tokens", default="tokens.csv"); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n-tp", type=int, default=15); ap.add_argument("--n-fp", type=int, default=10); ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--pg-iters", type=int, default=600); ap.add_argument("--models", default="models"); ap.add_argument("--no-global", action="store_true")
    a = ap.parse_args(); t0 = time.time(); torch.set_num_threads(max(1, torch.get_num_threads()))
    S, graphs, ids, cols, X, y = load(a); print(f"data ready ({time.time() - t0:.0f}s): {len(cols)} features, {len(ids['test'])} test snapshots")
    tok = pd.read_csv(a.tokens); symmap = dict(zip(tok.asset.str.lower(), tok.symbol)); sym = lambda i: symmap.get(str(G.ASSETS[i]).lower(), str(G.ASSETS[i])[:8])
    models = [get_model(s, X, y, graphs, ids, S, a.epochs, a.models) for s in range(a.seeds)]; print(f"models ready ({time.time() - t0:.0f}s)")

    # --- same cases for every seed, chosen by MEAN score over seeds
    where = [(i, k) for i in ids["test"] for k in range(len(graphs[i]["rows"]))]; rows = np.concatenate([graphs[i]["rows"] for i in ids["test"]])
    P = np.mean([G.predict(m, graphs, ids["test"], X) for m in models], 0); order = np.argsort(-P); cases, seen = [], set()
    for kind, n, lab in (("TP", a.n_tp, 1), ("FP", a.n_fp, 0)):
        for j in order:
            if sum(c[0] == kind for c in cases) == n: break
            wal = S.wallet.iloc[rows[j]]
            if y[rows[j]] == lab and wal not in seen and len(candidates(graphs[where[j][0]], where[j][1])[0]) > 0: cases.append((kind, j)); seen.add(wal)
    print(f"cases: {sum(c[0] == 'TP' for c in cases)} true liquidations + {sum(c[0] == 'FP' for c in cases)} false alarms (mean test risk {P[[j for _, j in cases]].mean():.3f})")

    Q, STAB, store, J = [], [], {}, []
    for s, model in enumerate(models):
        tp = time.time(); pg = train_pg(model, graphs, ids, X, a.pg_iters, s); print(f"  seed {s}: PGExplainer trained ({time.time() - tp:.0f}s)", flush=True)
        for ci, (kind, j) in enumerate(cases):
            gi, loc = where[j]; T = tensors(graphs, gi, X); sub, isd = candidates(graphs[gi], loc)
            with torch.no_grad(): p_full = prob(model, T, loc).item()
            tt = time.time(); ge, gf = gnnexplainer(model, T, loc, sub, a.steps, 100 + s); t_ge = time.time() - tt
            tt = time.time(); hw, ha = embeddings(model, T)
            with torch.no_grad(): pe = pg.logits(hw, ha, T, loc, sub).numpy()      # rank by logit (sigmoid can saturate)
            t_pg = time.time() - tt
            se, sf = saliency(model, T, loc, sub); rnd = np.random.default_rng(1000 * s + ci); re_, rf = rnd.random(len(sub)), rnd.random(len(cols))
            E = {"GNNExplainer": (ge, gf, t_ge), "PGExplainer": (pe, None, t_pg), "Saliency": (se, sf, None), "Random": (re_, rf, None)}
            for name, (es, fs, tsec) in E.items():
                ff = feat_fidelity(model, T, loc, fs, p_full) if fs is not None else {}
                for k, m in edge_fidelity(model, T, loc, sub, es, p_full).items():
                    Q.append(dict(seed=s, case=ci, kind=kind, explainer=name, k=k, p_full=p_full, n_cand=len(sub), own_share_topk=isd[topk(es, k)].mean(), secs=tsec, **m, **ff))
                store[(s, ci, name)] = (es, fs)
            if s == 0:                                                                   # restart stability for GNNExplainer (same model)
                ge2, gf2 = gnnexplainer(model, T, loc, sub, a.steps, 999)
                STAB.append(dict(kind="restart", explainer="GNNExplainer", case=ci, edge_jaccard=jacc(topk(ge, .1), topk(ge2, .1)), feat_spearman=spearmanr(gf, gf2)[0]))
                J.append(dict(kind=kind, case=ci, row=int(rows[j]), p_full=p_full, sub=sub, isd=isd, gi=gi, loc=loc, ge=ge, gf=gf, pe=1 / (1 + np.exp(-pe))))
        print(f"  seed {s}: {len(cases)} cases explained ({time.time() - t0:.0f}s)", flush=True)
    for s1 in range(a.seeds):                                                            # cross-seed stability (same graph, different models)
        for s2 in range(s1 + 1, a.seeds):
            for ci in range(len(cases)):
                for name in ("GNNExplainer", "PGExplainer", "Saliency", "Random"):
                    (e1, f1), (e2, f2) = store[(s1, ci, name)], store[(s2, ci, name)]
                    STAB.append(dict(kind="seeds", explainer=name, case=ci, edge_jaccard=jacc(topk(e1, .1), topk(e2, .1)), feat_spearman=spearmanr(f1, f2)[0] if f1 is not None else np.nan))
    Q, STAB = pd.DataFrame(Q), pd.DataFrame(STAB); Q.to_csv("explain_quality.csv", index=False); STAB.to_csv("explain_stability.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n=== EDGE FIDELITY (mean over cases and seeds; fid+ higher = better, fid- lower = better) ===")
    print(Q.groupby(["k", "explainer"])[["fid_plus", "fid_minus", "sparsity", "own_share_topk"]].mean().round(4).to_string())
    print("\n=== FEATURE FIDELITY, top-3 features (fid+ higher = better, fid- lower = better) ===")
    print(Q[Q.k == KS[0]].dropna(subset=["feat_fid_plus"]).groupby("explainer")[["feat_fid_plus", "feat_fid_minus"]].mean().round(4).to_string())
    print("\n=== STABILITY (top-10% edge Jaccard, feature-mask Spearman; higher = more stable) ===")
    print(STAB.groupby(["kind", "explainer"])[["edge_jaccard", "feat_spearman"]].mean().round(3).to_string())
    tg = Q[(Q.k == KS[0]) & Q.secs.notna()].groupby("explainer").secs.mean()
    print("\nseconds per explanation: " + ", ".join(f"{k} {v:.3f}" for k, v in tg.items()) + "  (PGExplainer excludes its one-off training)")
    print("by case type, k=10%:\n" + Q[Q.k == 0.10].groupby(["kind", "explainer"])[["fid_plus", "fid_minus"]].mean().round(4).to_string())

    # --- structured explanations for the LLM layer (seed 0)
    out = []
    for c in J:
        r = S.iloc[c["row"]]; g = graphs[c["gi"]]; sub, isd = c["sub"], c["isd"]
        def edges(sc, n=5, own=True):
            idx = np.flatnonzero(isd if own else ~isd); idx = idx[np.argsort(-sc[idx])][:n]
            return [dict(asset=sym(int(g["a"][sub[i]])), type="borrow" if g["ef"][sub[i], 0] > .5 else "supply", usd_90d=float(np.expm1(g["ef"][sub[i], 1]).round(0)), score=round(float(sc[i]), 3)) for i in idx]
        hop = pd.DataFrame(dict(asset=[sym(int(g["a"][sub[i]])) for i in np.flatnonzero(~isd)], m=c["ge"][~isd])).groupby("asset").m.agg(["mean", "count"]).sort_values("mean", ascending=False).head(4) if (~isd).any() else pd.DataFrame()
        fz = pd.Series(c["gf"], index=cols).sort_values(ascending=False).head(8)
        out.append(dict(case_type="true_liquidation" if c["kind"] == "TP" else "false_alarm", wallet=r.wallet, snapshot=str(pd.Timestamp(r.snapshot_date).date()),
                        model_risk=round(c["p_full"], 4), liquidated_within_7d=bool(r.y),
                        top_features=[dict(feature=f, mask=round(float(v), 3), raw_value=float(r[f])) for f, v in fz.items()],
                        own_edges_gnnexplainer=edges(c["ge"]), own_edges_pgexplainer=edges(c["pe"]),
                        neighbour_assets_gnnexplainer=[dict(asset=k, mean_mask=round(float(v["mean"]), 3), n_edges=int(v["count"])) for k, v in hop.iterrows()]))
    json.dump(out, open("explanations.json", "w"), indent=1)

    if not a.no_global:                                                                  # global importance stability across seeds
        trows = np.concatenate([graphs[i]["rows"] for i in ids["test"]]); yt = y[trows]; GI = {}
        for s, model in enumerate(models):
            rng = np.random.default_rng(s); base = average_precision_score(yt, G.predict(model, graphs, ids["test"], X)); d = {}
            for jj, c in enumerate(cols):
                keep = X[trows, jj].copy(); X[trows, jj] = keep[rng.permutation(len(trows))]
                d[c] = base - average_precision_score(yt, G.predict(model, graphs, ids["test"], X)); X[trows, jj] = keep
            GI[f"seed{s}"] = pd.Series(d); print(f"  global importance seed {s} done ({time.time() - t0:.0f}s)", flush=True)
        GI = pd.DataFrame(GI); GI["mean"] = GI.mean(axis=1); GI = GI.sort_values("mean", ascending=False); GI.to_csv("explain_global_seeds.csv")
        sp = [spearmanr(GI[f"seed{i}"], GI[f"seed{j}"])[0] for i in range(a.seeds) for j in range(i + 1, a.seeds)]
        print("\n=== GLOBAL permutation importance across seeds (PR-AUC drop) ===\n" + GI.head(12).round(4).to_string())
        if sp: print(f"rank agreement between seeds (Spearman): mean {np.mean(sp):.2f}, min {np.min(sp):.2f}")
        top5 = [set(GI[f"seed{i}"].nlargest(5).index) for i in range(a.seeds)]; print("top-5 features shared by ALL seeds: " + ", ".join(sorted(set.intersection(*top5))))
    print(f"\nSaved explain_quality.csv, explain_stability.csv, explanations.json" + ("" if a.no_global else ", explain_global_seeds.csv") + f"  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
