#!/usr/bin/env python3
"""GNN vs MLP on the weekly wallet-asset graph. Same features, same split, same metrics as train_xgb.py.

  python train_gnn.py --snapshots out/snapshots.parquet --events out/events_usd.parquet --seeds 3

Graph per weekly snapshot t: wallet nodes = wallets with debt at t (the snapshot rows); asset nodes = the 68 tokens;
edge wallet-asset = the wallet supplied/borrowed that asset in (t-90d, t]  (edge features: is_borrow, log USD, log count).
Two rounds of message passing (wallet->asset->wallet) let a wallet see what the OTHER wallets holding its assets look like.
MLP = identical network without the graph, so (GNN - MLP) isolates what the graph adds. Early stopping on VAL only.
"""
import argparse, time, numpy as np, pandas as pd, torch, torch.nn as nn
from train_xgb import evaluate, RULE_LIKE, LIQ_HIST, MARKET, DROP

ALPHA = 90.0
ASSETS = []      # asset addresses in graph-index order (set by build_graphs)
LAST = {}        # last trained model (used by explain.py)


def build_graphs(S, EV):
    """list of dicts per snapshot: rows (indices into S), edges (wallet_local, asset, feats)."""
    wl = pd.Index(S.wallet.unique()); al = pd.Index(EV.asset.unique()); n_a = len(al); ASSETS[:] = list(al)
    EV = EV[EV.event.isin(["supply", "borrow"])].sort_values("ts"); ew_all = wl.get_indexer(EV.wallet); keep = ew_all >= 0
    EV, ew_all = EV[keep], ew_all[keep]
    origin = S.snapshot_date.min() - pd.to_timedelta(S.snapshot_td[S.snapshot_date.idxmin()], unit="D")
    td = ((EV.ts - origin).dt.total_seconds() / 86400).values; a_all = al.get_indexer(EV.asset); ty_all = (EV.event == "borrow").values.astype(int); usd_all = EV.usd.values
    sw = wl.get_indexer(S.wallet); graphs = []; local = np.full(len(wl), -1)
    for t, g in S.groupby("snapshot_td"):
        rows = g.index.values; local[:] = -1; local[sw[rows]] = np.arange(len(rows))
        lo, hi = np.searchsorted(td, t - ALPHA, "right"), np.searchsorted(td, t, "right")
        lw = local[ew_all[lo:hi]]; m = lw >= 0
        key = lw[m] * (2 * n_a) + a_all[lo:hi][m] * 2 + ty_all[lo:hi][m]
        uk, inv = np.unique(key, return_inverse=True); usd = np.bincount(inv, usd_all[lo:hi][m]); cnt = np.bincount(inv).astype(float)
        ef = np.stack([uk % 2, np.log1p(usd), np.log1p(cnt)], 1).astype(np.float32)
        graphs.append(dict(rows=rows, w=(uk // (2 * n_a)).astype(np.int64), a=((uk % (2 * n_a)) // 2).astype(np.int64), ef=ef))
    return graphs, n_a


def mean_agg(msg, idx, n, ew=None):
    if ew is not None: msg = msg * ew.unsqueeze(1)          # edge mask (explanations only); counts stay unmasked
    out = torch.zeros(n, msg.shape[1]).index_add_(0, idx, msg); cnt = torch.zeros(n).index_add_(0, idx, torch.ones(len(idx)))
    return out / cnt.clamp(min=1).unsqueeze(1)


class Layer(nn.Module):
    def __init__(s, h):
        super().__init__(); s.w2a = nn.Linear(h + 3, h); s.a2w = nn.Linear(h + 3, h); s.ua = nn.Linear(2 * h, h); s.uw = nn.Linear(2 * h, h)

    def forward(s, hw, ha, w, a, ef, ew=None):
        agg_a = mean_agg(torch.relu(s.w2a(torch.cat([hw[w], ef], 1))), a, ha.shape[0], ew)
        ha = torch.relu(s.ua(torch.cat([ha, agg_a], 1)))
        agg_w = mean_agg(torch.relu(s.a2w(torch.cat([ha[a], ef], 1))), w, hw.shape[0], ew)
        return hw + torch.relu(s.uw(torch.cat([hw, agg_w], 1))), ha


class Net(nn.Module):
    def __init__(s, d_in, n_a, h=64, graph=True, layers=2):
        super().__init__(); s.graph, s.n_a = graph, n_a
        s.enc = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        s.aemb = nn.Embedding(n_a, h); s.L = nn.ModuleList([Layer(h) for _ in range(layers)]) if graph else None
        s.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Dropout(0.1), nn.Linear(h, 1))

    def forward(s, x, w=None, a=None, ef=None, n_snap=1, ew=None):
        hw = s.enc(x)
        if s.graph:
            ha = s.aemb.weight.repeat(n_snap, 1)
            for l in s.L: hw, ha = l(hw, ha, w, a, ef, ew)
        return s.head(hw).squeeze(1)


class HLayer(nn.Module):
    """Standard homogeneous GNN layers (wallets and assets treated as one node set, edges both ways, no edge features)."""
    def __init__(s, h, arch, heads=4):
        super().__init__(); s.arch, s.heads, s.d = arch, heads, h // heads
        if arch == "gcn": s.lin = nn.Linear(h, h)
        elif arch == "sage": s.ls, s.ln = nn.Linear(h, h), nn.Linear(h, h)
        else: s.lin = nn.Linear(h, h, bias=False); s.att_s = nn.Parameter(torch.randn(heads, s.d) * 0.1); s.att_d = nn.Parameter(torch.randn(heads, s.d) * 0.1); s.bias = nn.Parameter(torch.zeros(h))

    def forward(s, h, src, dst, N):
        if s.arch == "sage": return torch.relu(s.ls(h) + s.ln(mean_agg(h[src], dst, N)))
        loop = torch.arange(N); src, dst = torch.cat([src, loop]), torch.cat([dst, loop])               # self loops
        if s.arch == "gcn":                                                                              # symmetric-normalised sum
            deg = torch.zeros(N).index_add_(0, dst, torch.ones(len(dst))); norm = (deg[src] * deg[dst]).pow(-0.5)
            return torch.relu(s.lin(torch.zeros_like(h).index_add_(0, dst, h[src] * norm.unsqueeze(1))))
        z = s.lin(h).view(N, s.heads, s.d); e = torch.nn.functional.leaky_relu((z * s.att_s).sum(-1)[src] + (z * s.att_d).sum(-1)[dst], 0.2)   # GAT attention
        mx = torch.full((N, s.heads), -1e9).scatter_reduce(0, dst.unsqueeze(1).expand(-1, s.heads), e, "amax", include_self=True)
        ex = torch.exp(e - mx[dst]); den = torch.zeros(N, s.heads).index_add_(0, dst, ex); alpha = ex / den[dst].clamp(min=1e-9)
        return torch.relu(torch.zeros(N, s.heads, s.d).index_add_(0, dst, z[src] * alpha.unsqueeze(-1)).reshape(N, -1) + s.bias)


class Homo(nn.Module):
    def __init__(s, d_in, n_a, arch, h=64, layers=2):
        super().__init__(); s.n_a = n_a
        s.enc = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU()); s.aemb = nn.Embedding(n_a, h)
        s.L = nn.ModuleList([HLayer(h, arch) for _ in range(layers)]); s.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Dropout(0.1), nn.Linear(h, 1))

    def forward(s, x, w=None, a=None, ef=None, n_snap=1, ew=None):
        nw = x.shape[0]; h = torch.cat([s.enc(x), s.aemb.weight.repeat(n_snap, 1)], 0); ai = a + nw
        src, dst = torch.cat([w, ai]), torch.cat([ai, w])
        for l in s.L: h = l(h, src, dst, h.shape[0])
        return s.head(h[:nw]).squeeze(1)


def make_model(graph, d_in):
    """graph: False -> MLP, True -> edge-aware bipartite GNN (ours), or one of 'gcn' / 'sage' / 'gat'."""
    if graph is False: return Net(d_in, N_A[0], graph=False)
    if graph is True: return Net(d_in, N_A[0], graph=True)
    return Homo(d_in, N_A[0], graph)


def batch(graphs, ids, X, y=None):
    xs, ws, as_, efs, ys, off = [], [], [], [], [], 0
    for j, i in enumerate(ids):
        g = graphs[i]; xs.append(X[g["rows"]]); ws.append(g["w"] + off); as_.append(g["a"] + j * N_A[0]); efs.append(g["ef"]); off += len(g["rows"])
        if y is not None: ys.append(y[g["rows"]])
    t = lambda z, d: torch.from_numpy(np.concatenate(z)).to(d)
    return (t(xs, torch.float32), t(ws, torch.long), t(as_, torch.long), t(efs, torch.float32), len(ids)), (t(ys, torch.float32) if y is not None else None)


N_A = [0]


def predict(model, graphs, ids, X):
    model.eval(); out = []
    with torch.no_grad():
        for i in ids:
            (x, w, a, ef, n), _ = batch(graphs, [i], X); out.append(torch.sigmoid(model(x, w, a, ef, n)).numpy())
    return np.concatenate(out)


def run(name, graph, X, y, graphs, split_ids, S, seed, epochs, bs, patience):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = make_model(graph, X.shape[1]); opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(10.0)); best, best_state, bad = -1, None, 0
    yv = np.concatenate([y[graphs[i]["rows"]] for i in split_ids["val"]])
    for ep in range(epochs):
        model.train(); order = rng.permutation(split_ids["train"])
        for k in range(0, len(order), bs):
            (x, w, a, ef, n), yb = batch(graphs, order[k:k + bs], X, y)
            opt.zero_grad(); loss = lossf(model(x, w, a, ef, n), yb); loss.backward(); opt.step()
        from sklearn.metrics import average_precision_score
        ap = average_precision_score(yv, predict(model, graphs, split_ids["val"], X))
        if ap > best: best, bad, best_state = ap, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state); LAST["model"] = model; rows = []
    for sp in ("val", "test"):
        ids = split_ids[sp]; yy = np.concatenate([y[graphs[i]["rows"]] for i in ids])
        rows.append(dict(model=name, seed=seed, split=sp, best_epoch=ep - bad, **evaluate(yy, predict(model, graphs, ids, X))))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--snapshots", default="out/snapshots.parquet"); ap.add_argument("--events", default="out/events_usd.parquet")
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--batch-snapshots", type=int, default=2)
    ap.add_argument("--patience", type=int, default=4); ap.add_argument("--sets", default="all,no_rule_no_liqhist"); ap.add_argument("--out", default="gnn_results.csv"); ap.add_argument("--archs", default="mlp,bip", help="comma list of: mlp, bip (edge-aware, ours), gcn, sage, gat")
    a = ap.parse_args(); t0 = time.time(); torch.set_num_threads(max(1, torch.get_num_threads()))
    S = pd.read_parquet(a.snapshots); S = S[S.split != "embargo"].reset_index(drop=True); S["snapshot_date"] = pd.to_datetime(S.snapshot_date)
    EV = pd.read_parquet(a.events, columns=["ts", "event", "asset", "wallet", "usd"]); EV["ts"] = pd.to_datetime(EV.ts)
    graphs, N_A[0] = build_graphs(S, EV); print(f"graphs built: {len(graphs)} snapshots, {sum(len(g['w']) for g in graphs)} edges ({time.time() - t0:.0f}s)")
    snap_split = {t: g.split.iloc[0] for t, g in S.groupby("snapshot_td")}; ts_sorted = sorted(snap_split)
    ids = {sp: np.array([i for i, t in enumerate(ts_sorted) if snap_split[t] == sp]) for sp in ("train", "val", "test")}
    allf = [c for c in S.columns if c not in DROP]
    sets = {"all": allf, "all_minus_rule": [c for c in allf if c not in RULE_LIKE], "no_rule_no_liqhist": [c for c in allf if c not in RULE_LIKE + LIQ_HIST],
            "no_rule_no_liqhist_no_market": [c for c in allf if c not in RULE_LIKE + LIQ_HIST + MARKET]}
    y = S.y.values.astype(np.float32); R = []
    for sname in a.sets.split(","):
        cols = sets[sname]; Xr = S[cols].values.astype(np.float64); Xr = np.sign(Xr) * np.log1p(np.abs(Xr))
        tr_rows = np.concatenate([graphs[i]["rows"] for i in ids["train"]]); mu, sd = Xr[tr_rows].mean(0), Xr[tr_rows].std(0) + 1e-6
        X = ((Xr - mu) / sd).astype(np.float32)
        for seed in range(a.seeds):
            for name, graph in [dict(mlp=("MLP", False), bip=("GNN-bip", True), gcn=("GCN", "gcn"), sage=("GraphSAGE", "sage"), gat=("GAT", "gat"))[k] for k in a.archs.split(",")]:
                R += [dict(features=sname, **r) for r in run(name, graph, X, y, graphs, ids, S, seed, a.epochs, a.batch_snapshots, a.patience)]
                print(f"  {sname:<20} seed {seed} {name}: test PR-AUC {R[-1]['pr_auc']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    R = pd.DataFrame(R); R.to_csv(a.out, index=False)
    g = R.groupby(["split", "features", "model"])[["pr_auc", "roc_auc", "recall_top1", "prec_top1", "recall_top5", "prec_top5"]].agg(["mean", "std"]).round(4)
    for sp in ("val", "test"): print(f"\n=== {sp.upper()} ==="); print(g.loc[sp].to_string())


if __name__ == "__main__":
    main()
