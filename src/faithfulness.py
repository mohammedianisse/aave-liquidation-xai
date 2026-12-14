#!/usr/bin/env python3
"""Phase 4b: how FAITHFUL are the natural-language explanations to the explainer output they were generated from?

  python faithfulness.py --narratives narratives.jsonl [--global explain_global_seeds.csv] [--simulate]   (reader test runs on the free local Qwen by default)

Every check is computed from the narrative TEXT against the facts that were shown to the LLM (stored in narratives.jsonl),
so nothing depends on the LLM grading itself.  Per narrative:

  Content faithfulness (does it say what the explainer said?)
    recall_sel     share of the explainer-SELECTED features (mask >= 0.5) the narrative mentions  (main recall metric)   higher = better
    precision_sel  share of mentioned fact-sheet features that were selected (low = talks up unused features)    higher = better
    tie_ordered    selected features are tied (masks within 0.05) but the narrative ranks them                    0 = good
    recall3        share of the explainer's top-3 features the narrative mentions                         higher = better
    precision      share of mentioned features that were in the fact sheet                                 higher = better
    halluc_feat    features mentioned that were NOT in the fact sheet (count)                              0 = good
    halluc_asset   assets mentioned that were not in the fact sheet (count)                                0 = good
    top1           the first feature mentioned is the explainer's top feature                              1 = good
    rank_tau       Kendall tau between order of first mention and the explainer's ranking                   1 = same order
    num_unsupported  share of numbers in the text that match no value in the fact sheet                   0 = good
  Honesty about uncertainty
    flat_unhedged    mask was nearly flat but the narrative doesn't say so                                 0 = good
    graph_overclaim  graph context was near-uniform but the narrative credits other wallets without hedge  0 = good
    outcome_claim    narrative states whether the wallet was liquidated (it was not told)                  0 = good
    cited_mismatch   self-reported cited_features that the text never mentions (LLM self-report vs text)    0 = good
  Counterfactual sensitivity (conditions, see llm_explain.py)
    shuffled: recall3 vs the SHOWN (shuffled) ranking vs the ORIGINAL ranking.  Faithful narrator: high vs shown, low vs original.
    no_mask : recall3 vs the original ranking = how much the LLM recovers from priors alone; `full` must beat it.
  Simulatability (optional, --simulate): a reader LLM sees two narratives with all numbers removed and picks the wallet the model
    scored riskier.  Accuracy above 0.5 = the narrative carries the model's reasoning, not just its score.

Outputs: faithfulness_cases.csv (one row per narrative), faithfulness_summary.csv (mean by backend x condition), printed tables.
"""
PHASE4_VERSION = "2026-12-12c"          # colab_cells.py checks this marker, so an old copy is never used
import argparse, json, os, re, itertools, numpy as np, pandas as pd
from scipy.stats import kendalltau
from llm_explain import GLOSSARY, label

EXTRA_ALIASES = {"ltv_proxy": ["loan-to-value", "ltv"],
                 "ltv_chg_7d": ["change in loan-to-value", "ltv change", "change in ltv", "increase in loan-to-value", "increase in the loan-to-value", "increase in ltv",
                                "ltv increase", "loan-to-value has increased", "loan-to-value increased", "7-day increase in ltv", "7-day ltv change"],
                 "n_liq_prior": ["prior liquidations", "previous liquidations", "past liquidations", "historical liquidations", "liquidation history", "prior liquidation"],
                 "days_since_last_liq": ["since its last liquidation", "since the last liquidation", "since last liquidation", "last liquidation"],
                 "eth_dd_30d": ["eth drawdown", "drawdown"], "eth_ret_7d": ["eth return", "eth 7-day return", "7-day eth return", "eth's 7-day return", "7-day return of eth", "7-day return on eth"], "coll_vol_30d": ["collateral volatility"],
                 "coll_ret_1d": ["1-day collateral return", "daily collateral return", "1-day return on collateral", "1-day return of the collateral", "collateral's 1-day return",
                                "1-day return on the collateral", "1-day return of collateral"], "coll_ret_7d": ["7-day collateral return", "weekly collateral return", "7-day return on collateral", "7-day return of the collateral", "collateral's 7-day return",
                                "7-day return on the collateral", "7-day return of collateral"],
                 "debt_usd": ["total debt", "debt size"], "supply_usd": ["collateral supplied", "total collateral", "supplied collateral"],
                 "days_since_last_repay": ["since last repayment", "since its last repayment"], "n_borrow_30d": ["recent borrows", "borrow transactions"],
                 "n_repay_30d": ["recent repayments", "repay transactions"]}
KNOWN_ASSETS = {"WETH", "ETH", "USDC", "USDT", "WBTC", "DAI", "WSTETH", "LINK", "CBETH", "RETH", "GHO", "LUSD", "FRAX", "CRV", "MKR",
                "UNI", "SNX", "BAL", "LDO", "WEETH", "PYUSD", "USDE", "SUSDE", "TBTC", "CBBTC", "OSETH", "ETHX", "RPL", "ENS", "1INCH", "STG", "KNC", "FXS"}
HEDGE = (r"\b(little|limited|minor|weak|weakly|no clear|uniform|evenly|not strongly|barely|small|modest|negligible|not single|does not single|similar|flat|uncertain"
         r"|not|no|lack|less|insignificant|minimal|unimportant)\b")
CLAIMS_IMPORTANCE = r"(most influential|most important|relies (most|heavily|primarily|mainly)|key (factor|driver)s?|primary (factor|driver)|attributes the|driven by|main driver)"
NO_ATTR = r"(no attribution|not available|cannot (be )?identif|can ?not tell|unknown which)"
GRAPH = r"(other wallets|neighbou?r|same assets|same pools|graph context|wallet network|network of wallets)"   # not "graph neural network"
# claims about the REAL outcome in the 7-day window (not "could be liquidated", not "was liquidated 12 times before")
OUTCOME = (r"\b(will|did) (indeed |actually )?(be |get )?liquidated\b|\bwas (indeed|actually|subsequently|later|then|eventually) liquidated\b"
           r"|\b(was|were|is) not liquidated\b|\bavoided liquidation\b|\bfalse alarm\b|\btrue positive\b|\bfalse positive\b")
ORDER = r"\b(most important|followed by|then|first|second|primarily|above all|mainly|chiefly|strongest|top driver|most)\b"
JOINT = r"\b(jointly|equal|equally|together|tied|similar weight|about the same)\b"
ALLOWED_NUMS = {1.0, 2.0, 3.0, 7.0, 30.0, 90.0}


def aliases(vocab):
    al = []
    for f in vocab:
        for s in {f, label(f).lower(), *EXTRA_ALIASES.get(f, [])}: al.append((s.lower(), f))
    return sorted(al, key=lambda x: -len(x[0]))                                             # longest first, so "7-day change in loan-to-value" beats "loan-to-value"


def mentions(text, al):
    """features in order of first mention; matched spans are blanked so shorter aliases can't re-match inside them"""
    t = text.lower(); hits = []
    for s, f in al:
        for m in re.finditer(r"(?<![a-z0-9_])" + re.escape(s) + r"(?![a-z0-9_])", t):
            hits.append((m.start(), f)); t = t[:m.start()] + "#" * len(s) + t[m.end():]
    seen, order = set(), []
    for _, f in sorted(hits):
        if f not in seen: seen.add(f); order.append(f)
    return order, t


def numbers(text):
    t = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", text); t = re.sub(r"0x[0-9a-fA-F]+", " ", t)
    t = re.sub(r"(?<![\d.])(1|3|7|14|30|90)[- ](day|days|week|weeks|hour)\b", " ", t)        # horizons like "7-day", "30 days"                         # horizons like "7-day", "30 days"
    out = []
    for m in re.finditer(r"(\$)?([-+]?\d[\d,]*(?:\.\d+)?)\s*(%|k\b|K\b|M\b|million|thousand|bn)?", t):
        s = m.group(2).replace(",", ""); dec = len(s.split(".")[1]) if "." in s else 0
        try: v = float(s)
        except ValueError: continue
        mult = {"k": 1e3, "K": 1e3, "thousand": 1e3, "M": 1e6, "million": 1e6, "bn": 1e9}.get(m.group(3) or "", 1)
        out.append(dict(v=v * mult, dec=dec, pct=m.group(3) == "%", usd=bool(m.group(1)), scaled=mult > 1, raw=m.group(0).strip()))
    return out


def fact_values(facts):
    vals = [facts["model_risk"]] + ([facts["feat_fid_plus"]] if facts.get("feat_fid_plus") is not None else [])
    for t in facts["features"]: vals += [t["raw_value"], t["mask"]]
    for e in facts["own_edges"]: vals += [e["usd_90d"], e["score"]]
    for d in facts["neighbours"]: vals += [d["mean_mask"], d["n_edges"]]
    return [abs(float(v)) for v in vals if v is not None]


def supported(n, vals):
    x = abs(n["v"]); cands = [v * 100 for v in vals] if n["pct"] else vals          # x100 only when the text writes a % sign
    tol = 0.5 * 10 ** (-n["dec"]) + 1e-9
    return x in ALLOWED_NUMS and not n["pct"] and not n["usd"] or any(abs(x - c) <= max(tol, (0.05 if n["scaled"] else 0.01) * c) for c in cands)


def sel_from(feats):
    s = [t["feature"] for t in sorted(feats, key=lambda t: -t["mask"]) if t["mask"] >= 0.5]
    return s or [t["feature"] for t in sorted(feats, key=lambda t: -t["mask"])[:3]]


def cited_ids(cited, al):
    """cited_features may come back as a list of ids, a list of labels, or one comma-separated string (small models)"""
    if isinstance(cited, str): cited = re.split(r"[,;\n]", cited)
    lab = {s: f for s, f in al}; out = []
    for c in cited if isinstance(cited, list) else []:
        if not isinstance(c, str): continue
        c = c.strip().strip("[]`'\" ").lower()
        if c: out.append(lab.get(c, c))
    return out


def score(r, al, vocab_assets, gtop=None, orig_sel_map=None):
    text = r["narrative"]; facts = r["facts"]; sheet = [t["feature"] for t in facts["features"]]
    shown = facts["ranking"] or r["original_ranking"]; orig = r["original_ranking"]
    order, blanked = mentions(text, al); in_sheet = [f for f in order if f in sheet]
    def rec3(R): return len(set(R[:3]) & set(order)) / 3
    def recS(S): return len(set(S) & set(order)) / len(S) if S else np.nan
    sel_orig = r.get("original_selected") or (orig_sel_map or {}).get(r["case"]) or orig[:3]
    sel_shown = facts.get("selected") or (sel_from(facts["features"]) if facts["ranking"] is not None else sel_orig)
    sel_m = [t["mask"] for t in facts["features"] if t["feature"] in sel_shown]
    tied = facts["ranking"] is not None and len(sel_m) > 1 and max(sel_m) - min(sel_m) < 0.05
    rk = [shown.index(f) for f in in_sheet]
    tau = kendalltau(range(len(rk)), rk)[0] if len(rk) >= 2 else np.nan
    words = set(re.findall(r"\b[A-Za-z0-9]{2,8}\b", text)); allowed_assets = {e["asset"].upper() for e in facts["own_edges"]} | {d["asset"].upper() for d in facts["neighbours"]}
    h_assets = sorted(w for w in words if w.upper() in vocab_assets and (w.isupper() or any(c.isupper() for c in w[1:]))
                      and w.upper() not in allowed_assets and w.upper() != "ETH")      # case rule: "Aave" the protocol is not the AAVE token
    nums = numbers(blanked); vals = fact_values(facts); bad = [n["raw"] for n in nums if not supported(n, vals)]
    sents = re.split(r"(?<=[.!?])\s+", text)
    flat = facts["ranking"] is not None and max(t["mask"] for t in facts["features"]) - min(t["mask"] for t in facts["features"]) < 0.10
    nb = facts["neighbours"]; nb_flat = bool(nb) and max(d["mean_mask"] for d in nb) - min(d["mean_mask"] for d in nb) < 0.10
    over = nb_flat and any(re.search(GRAPH, s, re.I) and not re.search(HEDGE, s, re.I) for s in sents)
    cited = cited_ids(r.get("cited_features", []), al)
    row = dict(run=r.get("_run", r["backend"]), case=r["case"], condition=r["condition"], backend=r["backend"], model=r["model"], case_type=r["case_type"], words=len(text.split()),
               n_feat_mentioned=len(order), recall_sel=recS(sel_shown), recall_sel_original=recS(sel_orig),
               recall_sel_selfreport=len(set(sel_shown) & set(cited)) / len(sel_shown) if sel_shown else np.nan,
               precision_sel=len([f for f in in_sheet if f in sel_shown]) / len(in_sheet) if in_sheet else np.nan,
               tie_ordered=float(tied and bool(re.search(ORDER, text, re.I)) and not re.search(JOINT, text, re.I)), recall3=rec3(shown), recall3_original=rec3(orig), precision=len(in_sheet) / len(order) if order else np.nan,
               halluc_feat=len(order) - len(in_sheet), halluc_feat_names=";".join(f for f in order if f not in sheet), halluc_asset=len(h_assets),
               top1=float(bool(order) and order[0] == shown[0]), rank_tau=tau, n_numbers=len(nums), num_unsupported=len(bad) / len(nums) if nums else 0.0,
               unsupported_numbers=";".join(bad), flat_mask=flat, flat_unhedged=float(flat and not re.search(HEDGE, text, re.I)),
               graph_overclaim=float(over), outcome_claim=float(bool(re.search(OUTCOME, text, re.I))),
               cited_mismatch=len([f for f in cited if f not in order]))
    # own edges (full / shuffled): is the GNNExplainer top edge mentioned, and is a near-zero edge (mask < 0.1) credited without hedge?
    oe = facts["own_edges"]
    if oe:
        top = oe[0]["asset"]; low = {e["asset"] for e in oe if e["score"] < 0.1} - {top}
        row["top_edge_mentioned"] = float(re.search(r"\b" + re.escape(top) + r"\b", text) is not None)
        row["low_edge_credited"] = float(any(re.search(r"\b" + re.escape(a) + r"\b", s_) and not re.search(HEDGE, s_, re.I) for a in low for s_ in sents)) if low else np.nan
    if facts["ranking"] is None:            # no_mask: did it invent an attribution it was never given?
        row["invented_attribution"] = float(bool(re.search(CLAIMS_IMPORTANCE, text, re.I)) and not re.search(NO_ATTR, text, re.I))
    if gtop is not None: row["in_global_top10"] = len(set(order) & gtop) / len(order) if order else np.nan
    return row


# ------------------------------------------------------------------ simulatability (optional)
SIM_SYSTEM = """Two explanations of a liquidation-risk model's output for two different Aave wallets follow; all numbers are removed.
Decide which wallet the MODEL scored as riskier, using only what the explanations say. Return JSON {"answer": "A"} or {"answer": "B"}."""
SIM_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string", "enum": ["A", "B"]}}, "required": ["answer"], "additionalProperties": False}


def redact(t): return re.sub(r"\$?[-+]?\d[\d,]*(?:\.\d+)?\s*%?", "[n]", t)


def simulate(R, risk, backend, model, effort, n_pairs, min_gap, seed, out="faithfulness"):
    rng = np.random.default_rng(seed); rows = []
    if backend == "hf":
        from llm_explain import HF; llm = HF(model or "Qwen/Qwen2.5-3B-Instruct")
    elif backend == "claude":
        from llm_explain import Claude; llm = Claude(model or "claude-opus-5-5", effort)
    for (cond, bk), g in R.groupby(["condition", "run"]):
        pairs = [(i, j) for i, j in itertools.combinations(g.index, 2) if abs(risk[g.case[i]] - risk[g.case[j]]) >= min_gap]
        for k in rng.permutation(len(pairs))[:n_pairs]:
            i, j = pairs[k]
            if rng.random() < .5: i, j = j, i
            if backend == "mock": ans = "A" if rng.random() < .5 else "B"
            else:
                try: ans = llm(SIM_SYSTEM, f"Explanation A:\n{redact(g.narrative[i])}\n\nExplanation B:\n{redact(g.narrative[j])}", schema=SIM_SCHEMA, max_tokens=2000 if backend == "claude" else 30)[0]["answer"]
                except Exception as e: print("  sim failed:", e); continue
            rows.append(dict(condition=cond, run=bk, correct=float((ans == "A") == (risk[g.case[i]] > risk[g.case[j]]))))
    S = pd.DataFrame(rows)
    if len(S): S.to_csv(f"{out}_simulatability.csv", index=False)
    return S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--narratives", nargs="+", default=["narratives.jsonl"]); ap.add_argument("--global", dest="glob", default=None)
    ap.add_argument("--simulate", action="store_true"); ap.add_argument("--backend", default="hf", choices=["hf", "mock", "claude"]); ap.add_argument("--model", default=None)
    ap.add_argument("--effort", default="low"); ap.add_argument("--pairs", type=int, default=40); ap.add_argument("--min-gap", type=float, default=0.03)
    ap.add_argument("--out", default="faithfulness"); a = ap.parse_args()
    files = [p for p in a.narratives if os.path.exists(p)]
    for p in a.narratives:
        if p not in files: print(f"skipping {p}: file not found (did the llm_explain.py step for it run?)")
    if not files: raise SystemExit("no narrative files found: run llm_explain.py first")
    recs = [dict(json.loads(l), _run=os.path.basename(p).replace(".jsonl", "")) for p in files for l in open(p) if l.strip()]
    osel = {r["case"]: sel_from(r["facts"]["features"]) for r in recs if r["condition"] in ("full", "features")}   # unshuffled masks
    vocab = set(GLOSSARY) | {t["feature"] for r in recs for t in r["facts"]["features"]} | {f for r in recs for f in r["original_ranking"]}
    al = aliases(vocab); assets = KNOWN_ASSETS | {e["asset"].upper() for r in recs for e in r["facts"]["own_edges"] + r["facts"]["neighbours"]}
    gtop = set(pd.read_csv(a.glob, index_col=0)["mean"].nlargest(10).index) if a.glob and os.path.exists(a.glob) else None
    D = pd.DataFrame([score(r, al, assets, gtop, osel) for r in recs]); D.to_csv(f"{a.out}_cases.csv", index=False)
    cols = ["recall_sel", "recall_sel_selfreport", "recall_sel_original", "precision_sel", "tie_ordered", "recall3", "recall3_original", "precision", "halluc_feat", "halluc_asset", "top1", "rank_tau", "num_unsupported", "flat_unhedged",
            "graph_overclaim", "outcome_claim", "cited_mismatch", "top_edge_mentioned", "low_edge_credited", "invented_attribution", "words"] + (["in_global_top10"] if gtop else [])
    cols = [c for c in cols if c in D.columns]
    S = D.groupby(["run", "condition"])[cols].mean().round(3); S.to_csv(f"{a.out}_summary.csv")
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(f"=== FAITHFULNESS ({len(D)} narratives) — mean per run (narratives file) x condition ===\n" + S.to_string())
    print("\n=== COUNTERFACTUAL SENSITIVITY (recall of the explainer-SELECTED features, mask >= 0.5) ===")
    for bk, g in D.groupby("run"):
        m = g.groupby("condition")[["recall_sel", "recall_sel_original"]].mean().rename(columns={"recall_sel": "recall3", "recall_sel_original": "recall3_original"})
        get = lambda c, k: m.loc[c, k] if c in m.index else np.nan
        print(f"  {bk:<16} full {get('full', 'recall3'):.2f} | no_mask (priors only) {get('no_mask', 'recall3_original'):.2f} | "
              f"shuffled: follows shown ranking {get('shuffled', 'recall3'):.2f} vs original {get('shuffled', 'recall3_original'):.2f}")
    print("  (faithful: full >> no_mask, and under shuffling 'shown' >> 'original')")
    bad = D[(D.halluc_feat > 0) | (D.halluc_asset > 0) | (D.num_unsupported > 0) | (D.graph_overclaim > 0) | (D.outcome_claim > 0)]
    print(f"\n{len(bad)} of {len(D)} narratives have at least one hallucinated feature or asset, unsupported number, graph overclaim or outcome claim; see {a.out}_cases.csv")
    if a.simulate:
        risk = {r["case"]: r["facts"]["model_risk"] for r in recs}
        Sm = simulate(D.assign(narrative=[r["narrative"] for r in recs]), risk, a.backend, a.model, a.effort, a.pairs, a.min_gap, 0, a.out)
        if len(Sm): print("\n=== SIMULATABILITY (pairwise, chance = 0.5) ===\n" + Sm.groupby(["run", "condition"]).correct.agg(["mean", "count"]).round(3).to_string())


if __name__ == "__main__":
    main()
