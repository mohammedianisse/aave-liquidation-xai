#!/usr/bin/env python3
"""Phase 4a: turn the structured per-case explanations (explanations.json from explain_quality.py) into
natural-language explanations with an LLM, under several input CONDITIONS so their faithfulness can be tested.

  python llm_explain.py --explanations explanations.json --out narr_qwen.jsonl                # free: Qwen on the Colab GPU
  python llm_explain.py --explanations explanations.json --backend template          # no API, deterministic baseline
  python llm_explain.py --explanations mock/explanations.json --backend mock         # offline test of the pipeline

Conditions (each case is explained once per condition):
  full       feature mask + raw values, the wallet's own edges (GNNExplainer, PGExplainer agreement), neighbour assets,
             and per-case feature fidelity if --quality explain_quality.csv is given
  features   feature mask + raw values only (no graph part)
  shuffled   like `full`, but the mask VALUES are permuted across the 8 features (raw values stay with their feature).
             A faithful narrator must follow the shuffled ranking; one that narrates its own priors will not.
  no_mask    the same 8 features with raw values, alphabetical, NO attribution at all: what the LLM says from domain
             priors alone (the floor the explainer must beat)
Backends:
  hf         DEFAULT. Free open model run locally on the Colab GPU (no API, no cost). Default Qwen/Qwen2.5-3B-Instruct (fits a free T4)
  claude     optional paid Anthropic API (pip install anthropic; ANTHROPIC_API_KEY). Default model claude-opus-5-5.
  template   fixed sentence template filled from the facts: faithful by construction, the non-LLM baseline
  mock       fake LLM with planted errors (wrong order, invented feature, wrong number) to test faithfulness.py

Output: one JSON line per (case, condition): the facts shown, the ranking shown, the narrative, the features/assets the
model says it cited, backend/model, time.  Existing lines are kept, so an interrupted run resumes where it stopped.
"""
PHASE4_VERSION = "2026-12-12c"          # colab_cells.py checks this marker, so an old copy is never used
import argparse, json, os, re, time, numpy as np, pandas as pd

CONDITIONS = ("full", "features", "shuffled", "no_mask")

# label = the exact phrase the narrative must use for the feature (used again by faithfulness.py to detect mentions)
GLOSSARY = {
    "ltv_proxy": ("loan-to-value ratio", "debt / collateral value, rebuilt from events; Aave liquidates as it nears the liquidation threshold"),
    "ltv_chg_7d": ("7-day change in loan-to-value", "change of the loan-to-value ratio over the last 7 days"),
    "n_liq_prior": ("number of prior liquidations", "how many times this wallet was liquidated before the snapshot"),
    "days_since_last_liq": ("days since last liquidation", "days since this wallet was last liquidated"),
    "eth_dd_30d": ("ETH 30-day drawdown", "fall of ETH from its 30-day high"),
    "eth_ret_7d": ("ETH 7-day return", "ETH price return over 7 days"),
    "coll_ret_1d": ("collateral 1-day return", "1-day price return of the wallet's collateral basket"),
    "coll_ret_7d": ("collateral 7-day return", "7-day price return of the wallet's collateral basket"),
    "coll_vol_30d": ("collateral 30-day volatility", "volatility of the collateral basket over 30 days"),
    "n_borrow_30d": ("borrows in the last 30 days", "number of borrow transactions in the last 30 days"),
    "n_repay_30d": ("repayments in the last 30 days", "number of repay transactions in the last 30 days"),
    "debt_usd": ("total debt (USD)", "outstanding debt in USD"),
    "supply_usd": ("total collateral supplied (USD)", "supplied collateral in USD"),
    "days_since_last_repay": ("days since last repayment", "days since the wallet last repaid debt"),
    "n_debt_assets": ("number of debt assets", "how many different assets the wallet borrows"),
    "n_coll_assets": ("number of collateral assets", "how many different assets the wallet supplies as collateral"),
    "n_ev_30d": ("events in the last 30 days", "number of Aave transactions of the wallet in the last 30 days"),
    "top_collateral_share": ("share of the largest collateral asset", "share of collateral value held in the single largest asset"),
    "debt_ret_1d": ("debt 1-day return", "1-day price return of the wallet's debt basket"),
    "debt_ret_7d": ("debt 7-day return", "7-day price return of the wallet's debt basket"),
    "net_borrow_30d_usd": ("net borrowing in the last 30 days (USD)", "borrowed minus repaid in USD over 30 days"),
}

SEL = 0.5          # GNNExplainer masks end up near 0 or 1: a mask >= SEL means the explainer SELECTED the feature


def selected(feats):
    """features the explainer selected (mask >= SEL); falls back to the top 3 if none reaches SEL"""
    s = [t["feature"] for t in sorted(feats, key=lambda t: -t["mask"]) if t["mask"] >= SEL]
    return s or [t["feature"] for t in sorted(feats, key=lambda t: -t["mask"])[:3]]


def label(f): return GLOSSARY.get(f, (f.replace("_", " "), ""))[0]


def fmt(f, v):
    if v is None or (isinstance(v, float) and np.isnan(v)): return "n/a"
    if f.endswith("_usd"): return f"${v:,.0f}"
    if any(t in f for t in ("ret", "_dd_", "vol", "share")): return f"{100 * v:+.1f}%" if "ret" in f or "_dd_" in f else f"{100 * v:.1f}%"
    if "chg" in f: return f"{v:+.3f}"
    if float(v).is_integer(): return f"{int(v)}"
    return f"{v:.3f}"


# ------------------------------------------------------------------ fact sheets
def flatness(masks): return float(max(masks) - min(masks)) if len(masks) else 0.0


def build_facts(c, cond, rng, qrow=None):
    """returns (fact-sheet text, facts dict).  facts['ranking'] is the feature order SHOWN as importance (None for no_mask)."""
    feats = [dict(t) for t in c["top_features"]]
    if cond == "shuffled":
        ms = rng.permutation([t["mask"] for t in feats])
        for t, m in zip(feats, ms): t["mask"] = float(m)
    if cond != "no_mask": feats.sort(key=lambda t: -t["mask"])
    else: feats.sort(key=lambda t: t["feature"])
    L = [f"Snapshot date: {c['snapshot']}", f"Model risk score (probability of liquidation within 7 days): {c['model_risk']:.3f}", ""]
    if cond == "no_mask":
        L.append("Wallet features (no attribution available; listed alphabetically):")
        for t in feats: L.append(f"  - {label(t['feature'])} [{t['feature']}]: {fmt(t['feature'], t['raw_value'])}")
    else:
        fl = flatness([t["mask"] for t in feats]); sel = selected(feats); sm = [t["mask"] for t in feats if t["feature"] in sel]
        L.append("Feature attribution (GNNExplainer feature mask, 0-1; higher = the prediction depends more on this feature). Ranked:")
        for i, t in enumerate(feats, 1): L.append(f"  {i}. {label(t['feature'])} [{t['feature']}]: value {fmt(t['feature'], t['raw_value'])}, mask {t['mask']:.2f}"
                                                  + ("  SELECTED" if t["feature"] in sel else ""))
        L.append(f"  The explainer selected {len(sel)} feature(s) (mask >= {SEL}); the others are effectively unused by this prediction.")
        if len(sm) > 1 and flatness(sm) < 0.05: L.append(f"  The selected features are TIED (their masks differ by only {flatness(sm):.3f}): do not rank them against each other.")
        L.append(f"  Mask spread across these 8 features: {fl:.2f}" + ("  (NEARLY FLAT: the ranking is weak)" if fl < 0.10 else ""))
        if qrow is not None and cond == "full":
            L.append(f"  Check: setting the top-3 features to average changes the risk score by {qrow['feat_fid_plus']:+.3f} (feature fidelity+).")
    if cond in ("full", "shuffled"):
        ge, pg, nb = c.get("own_edges_gnnexplainer", []), c.get("own_edges_pgexplainer", []), c.get("neighbour_assets_gnnexplainer", [])
        L += ["", "The wallet's own positions (edges, last 90 days), ranked by GNNExplainer edge mask:"]
        L += [f"  - {e['type']} {e['asset']}: ${e['usd_90d']:,.0f}, mask {e['score']:.2f}" for e in ge] or ["  (none)"]
        if ge and pg:
            agree = ge[0]["asset"] == pg[0]["asset"] and ge[0]["type"] == pg[0]["type"]
            L.append(f"  PGExplainer's top own edge: {pg[0]['type']} {pg[0]['asset']} ({'agrees' if agree else 'DISAGREES'} with GNNExplainer)")
        L += ["", "Other wallets on the same assets (2-hop graph context), mean edge mask per asset:"]
        L += [f"  - {d['asset']}: mean mask {d['mean_mask']:.2f} over {d['n_edges']} edges" for d in nb] or ["  (none)"]
        if nb and flatness([d["mean_mask"] for d in nb]) < 0.10: L.append("  (near-uniform: graph context had little specific influence on this prediction)")
    facts = dict(features=feats, ranking=None if cond == "no_mask" else [t["feature"] for t in feats], model_risk=c["model_risk"],
                 selected=None if cond == "no_mask" else selected(feats),
                 own_edges=c.get("own_edges_gnnexplainer", []) if cond in ("full", "shuffled") else [],
                 neighbours=c.get("neighbour_assets_gnnexplainer", []) if cond in ("full", "shuffled") else [],
                 feat_fid_plus=None if qrow is None or cond != "full" else float(qrow["feat_fid_plus"]))
    return "\n".join(L), facts


SYSTEM = """You explain the predictions of a graph neural network that scores Aave V3 wallets for liquidation risk.
Your reader is a risk analyst. You receive a fact sheet for one wallet-week.

Rules:
- Use ONLY facts in the fact sheet. Do not invent features, values, assets or events, and do not bring in outside knowledge about this wallet.
- Refer to every feature by its label exactly as written in the fact sheet (the text before the [brackets]).
- If an attribution ranking is given, explain the features in that order, starting with the most important. The ranking describes what
  the MODEL relies on, not proven causes: say "the model relies on", not "X caused".
- When you give a number, copy it as it is written in the fact sheet.
- Discuss the SELECTED features as the drivers. Mention an unselected feature only to say the model does not rely on it.
- If the sheet says the selected features are tied, present them as jointly important, without ordering them.
- If the sheet says the mask is nearly flat, say the attribution does not single out strong drivers.
- If the sheet says graph context is near-uniform, say other wallets had little specific influence. Never overstate the graph's role.
- You do not know whether the wallet was actually liquidated. Do not guess the outcome.
- 90 to 160 words, plain prose, no lists, no headings.

Return JSON: "narrative" (the explanation), "cited_features" (the bracketed feature ids you discussed, most important first),
"cited_assets" (asset symbols you mentioned)."""

SCHEMA = {"type": "object", "properties": {"narrative": {"type": "string"}, "cited_features": {"type": "array", "items": {"type": "string"}},
                                           "cited_assets": {"type": "array", "items": {"type": "string"}}},
          "required": ["narrative", "cited_features", "cited_assets"], "additionalProperties": False}


# ------------------------------------------------------------------ backends: generate(sheet, facts) -> dict(narrative, cited_features, cited_assets)
def lenient_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    try: d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError: d = {}
    return dict(narrative=d.get("narrative", text.strip()), cited_features=d.get("cited_features", []), cited_assets=d.get("cited_assets", []))


class Claude:
    def __init__(s, model, effort):
        try: import anthropic
        except ImportError: raise SystemExit("--backend claude is the optional PAID backend and needs `pip install anthropic` + an API key. "
                                             "For the free run, drop --backend (default: hf = Qwen on the Colab GPU).")
        s.client, s.model, s.effort, s.anthropic = anthropic.Anthropic(), model, effort, anthropic

    def __call__(s, system, user, schema=SCHEMA, max_tokens=4000):
        kw = dict(model=s.model, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": user}],
                  output_config={"effort": s.effort, "format": {"type": "json_schema", "schema": schema}})
        if s.model in ("claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1"):   # refusal fallback (server-side)
            r = s.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)
        else: r = s.client.messages.create(**kw)
        if r.stop_reason == "refusal": raise RuntimeError(f"refused: {getattr(r.stop_details, 'category', None)}")
        if r.stop_reason == "max_tokens": raise RuntimeError("hit max_tokens")
        return json.loads(next(b.text for b in r.content if b.type == "text")), r.model


class HF:
    def __init__(s, model):
        import torch; from transformers import pipeline
        if not torch.cuda.is_available(): print("WARNING: no GPU. In Colab: Runtime > Change runtime type > T4 GPU (CPU works but is very slow)")
        dt = torch.float16 if torch.cuda.is_available() else torch.float32            # T4 has no fast bfloat16
        s.pipe, s.model = pipeline("text-generation", model=model, device_map="auto", torch_dtype=dt), model

    def __call__(s, system, user, schema=SCHEMA, max_tokens=700):
        msgs = [{"role": "system", "content": system + "\nAnswer with the JSON object only."}, {"role": "user", "content": user}]
        out = s.pipe(msgs, max_new_tokens=max_tokens, do_sample=False)[0]["generated_text"][-1]["content"]
        if "narrative" in schema["properties"]: return lenient_json(out), s.model
        m = re.search(r'"answer"\s*:\s*"([AB])"', out) or re.search(r"\b([AB])\b", out)          # reader test: tolerate loose output
        if not m: raise RuntimeError(f"no A/B in reader output: {out[:80]!r}")
        return dict(answer=m.group(1)), s.model


def template(facts, rng=None):
    """deterministic, faithful-by-construction narrative (the non-LLM baseline)"""
    F, R = facts["features"], facts["ranking"]
    s = [f"The model gives this wallet a risk score of {facts['model_risk']:.3f} for liquidation within 7 days."]
    if R is None:
        s.append("No attribution is available, so the drivers cannot be identified; the recorded values are " +
                 ", ".join(f"{label(t['feature'])} {fmt(t['feature'], t['raw_value'])}" for t in F[:3]) + ".")
        cited = [t["feature"] for t in F[:3]]
    else:
        sel = facts.get("selected") or [t["feature"] for t in F[:3]]; top = [t for t in F if t["feature"] in sel]; cited = sel
        tied = len(top) > 1 and flatness([t["mask"] for t in top]) < 0.05
        s.append(("The model relies jointly, with about equal weight, on " if tied else "The model relies most on ") +
                 (", " if tied else ", then ").join(f"the {label(t['feature'])} ({fmt(t['feature'], t['raw_value'])})" for t in top) +
                 "; the other features carry almost no weight.")
        if flatness([t["mask"] for t in F]) < 0.10: s.append("The attribution is nearly flat, so it does not single out strong drivers.")
    assets = []
    if facts["own_edges"]:
        e = facts["own_edges"][0]; assets.append(e["asset"]); s.append(f"Among its own positions, the {e['type']} of {e['asset']} (${e['usd_90d']:,.0f}) matters most.")
    if facts["neighbours"]: s.append("Other wallets holding the same assets had little specific influence on this prediction.")
    return dict(narrative=" ".join(s), cited_features=cited, cited_assets=assets)


def mock(facts, rng):
    """template + planted errors, so every faithfulness check has something to catch"""
    d = template(facts); F = facts["features"]; R = facts["ranking"]
    prior = ["ltv_proxy", "n_liq_prior", "eth_dd_30d"]                             # what an LLM 'believes' without attribution
    if R is None or rng.random() < .25:                                            # ignores the attribution -> narrates priors
        names = {t["feature"]: t for t in F}; cited = [f for f in prior if f in names] + [t["feature"] for t in F if t["feature"] not in prior]
        cited = cited[:3]; d["cited_features"] = cited
        d["narrative"] = f"The model gives this wallet a risk score of {facts['model_risk']:.3f}. It relies most on " + ", then ".join(
            f"the {label(f)} ({fmt(f, names[f]['raw_value'])})" for f in cited) + "."
    if rng.random() < .15: d["narrative"] += " Its days since last repayment (12) also pushes risk up."; d["cited_features"].append("days_since_last_repay")
    if rng.random() < .15: d["narrative"] = d["narrative"].replace(f"{facts['model_risk']:.3f}", f"{min(.999, facts['model_risk'] + .07):.3f}")
    if facts["neighbours"] and rng.random() < .2: d["narrative"] += " Exposure to other risky wallets in the same pools strongly drives the score."
    return d


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--explanations", default="explanations.json"); ap.add_argument("--quality", default=None, help="explain_quality.csv (optional)")
    ap.add_argument("--backend", default="hf", choices=["hf", "template", "mock", "claude"]); ap.add_argument("--model", default=None)
    ap.add_argument("--effort", default="medium"); ap.add_argument("--conditions", default=",".join(CONDITIONS)); ap.add_argument("--max-cases", type=int, default=None)
    ap.add_argument("--out", default="narratives.jsonl"); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    cases = json.load(open(a.explanations))[:a.max_cases]; conds = a.conditions.split(",")
    Q = None
    if a.quality and os.path.exists(a.quality):
        q = pd.read_csv(a.quality); Q = q[(q.seed == 0) & (q.explainer == "GNNExplainer")].groupby("case")[["feat_fid_plus", "feat_fid_minus"]].first()
    if a.backend == "claude": llm = Claude(a.model or "claude-opus-5-5", a.effort)
    elif a.backend == "hf": llm = HF(a.model or "Qwen/Qwen2.5-3B-Instruct")
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out): r = json.loads(line); done.add((r["case"], r["condition"]))
    print(f"{len(cases)} cases x {len(conds)} conditions, backend {a.backend}; {len(done)} already in {a.out}")
    t0 = time.time(); n = 0
    with open(a.out, "a") as fo:
        for ci, c in enumerate(cases):
            for cond in conds:
                if (ci, cond) in done: continue
                rng = np.random.default_rng(1000 * a.seed + 10 * ci + CONDITIONS.index(cond))      # same shuffle for every backend
                sheet, facts = build_facts(c, cond, rng, None if Q is None or ci not in Q.index else Q.loc[ci])
                if a.backend in ("template", "mock"): out, model = (template(facts) if a.backend == "template" else mock(facts, rng)), a.backend
                else:
                    try: out, model = llm(SYSTEM, "Fact sheet:\n" + sheet)
                    except Exception as e: print(f"  case {ci} {cond}: FAILED ({e}); rerun to retry"); continue
                rec = dict(case=ci, condition=cond, case_type=c["case_type"], wallet=c["wallet"], snapshot=c["snapshot"], backend=a.backend, model=model,
                           fact_sheet=sheet, facts=facts, original_ranking=[t["feature"] for t in sorted(c["top_features"], key=lambda t: -t["mask"])],
                           original_selected=selected(c["top_features"]), **out)
                fo.write(json.dumps(rec) + "\n"); fo.flush(); n += 1
            if a.backend in ("claude", "hf"): print(f"  case {ci + 1}/{len(cases)} done ({time.time() - t0:.0f}s)", flush=True)
    print(f"wrote {n} narratives to {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
