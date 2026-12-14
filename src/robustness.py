#!/usr/bin/env python3
"""Phase 3 add-on: ROBUSTNESS of the explanations to small input perturbations (proposal section 3.4).
Same folder as train_gnn.py, explain.py, explain_quality.py and out/.

  python robustness.py --snapshots out/snapshots.parquet --events out/events_usd.parquet --explanations explanations.json

For the SAME 25 cases as explanations.json, with the seed-0 GNN-bip model (reloaded from models/ if present, else retrained):
  add Gaussian noise (sigma in standardised feature units) to the explained wallet's own features, then re-explain and compare
  with the clean explanation:
    pred_change       |p_noisy - p_clean|                                         (how much the input change moves the model)
    feat_spearman     Spearman of feature scores, clean vs noisy                   (Saliency every draw; GNNExplainer on --gnnx-cases)
    feat_top3         overlap of the top-3 features (0..1)
    feat_selected_j   Jaccard of the SELECTED feature set (mask >= 0.5)           (GNNExplainer only)
    edge_jaccard      Jaccard of top-10% candidate edges                           (Saliency, PGExplainer, GNNExplainer)
  GNNExplainer uses the same initialisation for the clean and noisy run, so differences come from the input, not the restart.
Output: explain_robustness.csv + a printed summary.  Runtime: ~7 min to retrain the model if models/ is empty,
~2 min PGExplainer, ~2 min Saliency/PGExplainer draws, then ~80 s per GNNExplainer run (default 8 cases x 3 runs = ~30 min).
Use --gnnx-cases 0 for the fast part only (~10 min).
"""
import argparse, json, time, numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
import train_gnn as G
from explain import load
from explain_quality import tensors, candidates, prob, gnnexplainer, saliency, embeddings, train_pg, get_model, topk, jacc

ROB_VERSION = "robustness v1 2026-12-12"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--snapshots", default="out/snapshots.parquet"); ap.add_argument("--events", default="out/events_usd.parquet")
    ap.add_argument("--explanations", default="explanations.json"); ap.add_argument("--models", default="models"); ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--sigmas", default="0.05,0.1"); ap.add_argument("--draws", type=int, default=5); ap.add_argument("--gnnx-cases", type=int, default=8)
    ap.add_argument("--gnnx-draws", type=int, default=2); ap.add_argument("--steps", type=int, default=200); ap.add_argument("--pg-iters", type=int, default=600)
    ap.add_argument("--out", default="explain_robustness.csv")
    a = ap.parse_args(); t0 = time.time(); print(ROB_VERSION)
    S, graphs, ids, cols, X, y = load(a); print(f"data ready ({time.time() - t0:.0f}s)")
    model = get_model(0, X, y, graphs, ids, S, a.epochs, a.models)
    pg = train_pg(model, graphs, ids, X, a.pg_iters, 0); print(f"PGExplainer trained ({time.time() - t0:.0f}s)", flush=True)

    # locate the 25 cases of explanations.json (wallet + snapshot date) in the test graphs
    E = json.load(open(a.explanations)); sd = pd.to_datetime(S.snapshot_date).dt.date.astype(str)
    row2loc = {int(r): (gi, k) for gi in ids["test"] for k, r in enumerate(graphs[gi]["rows"])}
    cases = []
    for ci, e in enumerate(E):
        r = np.flatnonzero((S.wallet.values == e["wallet"]) & (sd.values == e["snapshot"]))
        r = [int(x) for x in r if int(x) in row2loc]
        if r: cases.append((ci, e["case_type"], *row2loc[r[0]]))
        else: print(f"  case {ci}: not found in the test graphs, skipped")
    print(f"{len(cases)} of {len(E)} cases located")

    sigmas = [float(s) for s in a.sigmas.split(",")]; R = []
    for n_case, (ci, kind, gi, loc) in enumerate(cases):
        T = tensors(graphs, gi, X); sub, _ = candidates(graphs[gi], loc)
        with torch.no_grad(): p0 = prob(model, T, loc).item()
        se0, sf0 = saliency(model, T, loc, sub); hw, ha = embeddings(model, T)
        with torch.no_grad(): pe0 = pg.logits(hw, ha, T, loc, sub).numpy()
        do_gx = n_case < a.gnnx_cases
        if do_gx: ge0, gf0 = gnnexplainer(model, T, loc, sub, a.steps, 100)
        for sig in sigmas:
            for d in range(a.draws):
                gen = torch.Generator().manual_seed(10_000 * ci + 100 * d + int(1000 * sig))
                xn = T[0].clone(); xn[loc] = xn[loc] + sig * torch.randn(xn.shape[1], generator=gen); Tn = (xn, *T[1:])
                with torch.no_grad(): pn = prob(model, Tn, loc).item()
                base = dict(case=ci, kind=kind, sigma=sig, draw=d, p_clean=p0, pred_change=abs(pn - p0))
                se, sf = saliency(model, Tn, loc, sub)
                R.append(dict(base, explainer="Saliency", feat_spearman=spearmanr(sf0, sf)[0], feat_top3=len(set(topk(sf0, 3 / len(sf0))) & set(topk(sf, 3 / len(sf)))) / 3,
                              edge_jaccard=jacc(topk(se0, .1), topk(se, .1))))
                hwn, han = embeddings(model, Tn)
                with torch.no_grad(): pe = pg.logits(hwn, han, Tn, loc, sub).numpy()
                R.append(dict(base, explainer="PGExplainer", edge_jaccard=jacc(topk(pe0, .1), topk(pe, .1))))
                if do_gx and sig == max(sigmas) and d < a.gnnx_draws:
                    ge, gf = gnnexplainer(model, Tn, loc, sub, a.steps, 100)
                    s0, s1 = set(np.flatnonzero(gf0 >= .5)), set(np.flatnonzero(gf >= .5))
                    R.append(dict(base, explainer="GNNExplainer", feat_spearman=spearmanr(gf0, gf)[0], feat_top3=len(set(np.argsort(-gf0)[:3]) & set(np.argsort(-gf)[:3])) / 3,
                                  feat_selected_j=len(s0 & s1) / max(1, len(s0 | s1)), edge_jaccard=jacc(topk(ge0, .1), topk(ge, .1))))
        print(f"  case {ci} done ({time.time() - t0:.0f}s)", flush=True)

    R = pd.DataFrame(R); R.to_csv(a.out, index=False); pd.set_option("display.width", 200)
    print("\n=== ROBUSTNESS: clean vs perturbed explanation (higher = more robust; pred_change = how much the score moved) ===")
    cols_out = [c for c in ["pred_change", "feat_spearman", "feat_top3", "feat_selected_j", "edge_jaccard"] if c in R]
    print(R.groupby(["sigma", "explainer"])[cols_out].mean().round(3).to_string())
    print("\nn rows per group:\n" + R.groupby(["sigma", "explainer"]).size().to_string())
    print(f"\nSaved {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
