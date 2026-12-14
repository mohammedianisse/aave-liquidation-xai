"""
Phase 5: explainable liquidation-risk dashboard (static HTML prototype, free, no server).

Reads the phase 3/4 outputs and writes ONE self-contained dashboard.html that opens in any browser
(double-click it, or view it inside Colab). No internet, no API, no extra packages.

    python build_dashboard.py --dir /content/drive/MyDrive/thesis_aave/phase4 --out dashboard.html

Inputs (in --dir):  explanations.json, narr_template.jsonl, narr_qwen_v2.jsonl,
                    faithfulness_qwen_vs_template_cases.csv (optional: without it the flags panel is empty)
"""
PHASE5_VERSION = "2026-12-12a"
import argparse, csv, json, os, re, sys, html

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:                                                    # reuse the phase 4 labels when llm_explain.py is next to this script
    from llm_explain import label, fmt
except Exception:                                       # fallback: plain labels, so the dashboard still builds on its own
    print("note: llm_explain.py not found, using plain feature names")
    def label(f): return f.replace("_", " ")
    def fmt(f, v):
        if v is None: return "n/a"
        if f.endswith("_usd"): return f"${v:,.0f}"
        if "ret" in f or "_dd_" in f: return f"{100 * v:+.1f}%"
        if "chg" in f: return f"{v:+.3f}"
        return f"{int(v)}" if float(v).is_integer() else f"{v:.3f}"
try:                                                    # same feature matcher as the faithfulness scores
    from faithfulness import aliases
except Exception:
    print("note: faithfulness.py not found, highlighting matches feature labels only")
    def aliases(vocab): return sorted([(s.lower(), f) for f in vocab for s in {f, label(f)}], key=lambda x: -len(x[0]))

SEL = 0.5
CONDITIONS = {"full": "Full fact sheet (what a real user would see)",
              "features": "Features only (no edges / graph context)",
              "shuffled": "Stress test: feature masks shuffled before the narrator saw them",
              "no_mask": "Stress test: no attribution given (the narrator can only use priors)"}


def spans(text, al):
    """[start, end, feature] of every feature mention, longest alias first; matched text is blanked so it can't match twice"""
    t, out = text.lower(), []
    for s, f in al:
        for m in re.finditer(r"(?<![a-z0-9_])" + re.escape(s) + r"(?![a-z0-9_])", t):
            out.append([m.start(), m.end(), f]); t = t[:m.start()] + "#" * (m.end() - m.start()) + t[m.end():]
    return sorted(out)


def num(x):
    try: return float(x)
    except (TypeError, ValueError): return None


def flags(row, cond):
    """faithfulness checks from faithfulness.py turned into readable flags: (level, text). level: ok / warn / bad / info"""
    if row is None: return []
    out, r = [], {k: num(v) for k, v in row.items()}
    rec = r.get("recall_sel")
    if rec is not None:
        lvl = "info" if cond == "no_mask" else ("ok" if rec >= 0.999 else "warn" if rec >= 0.5 else "bad")
        out.append((lvl, f"Mentions {rec:.0%} of the features the explainer selected"))
    if r.get("tie_ordered") == 1: out.append(("warn", "Ranks features the explainer marks as tied"))
    if (r.get("halluc_feat") or 0) > 0: out.append(("bad", f"Credits a feature the explainer did not select: {row.get('halluc_feat_names', '')}"))
    if (r.get("halluc_asset") or 0) > 0: out.append(("bad", "Names an asset the wallet does not hold"))
    if (r.get("num_unsupported") or 0) > 0: out.append(("bad", f"Number not in the fact sheet: {row.get('unsupported_numbers', '')}"))
    if r.get("top_edge_mentioned") == 0: out.append(("warn", "Does not mention the top position (edge) GNNExplainer picked"))
    if r.get("low_edge_credited") == 1: out.append(("bad", "Credits a position (edge) with a low mask"))
    if r.get("invented_attribution") == 1: out.append(("bad", "Claims a feature is important although no attribution was given"))
    if r.get("invented_attribution") == 0: out.append(("ok", "Says that no attribution is available"))
    if r.get("graph_overclaim") == 1: out.append(("bad", "Claims other wallets drove the prediction (graph context was near-uniform)"))
    if r.get("outcome_claim") == 1: out.append(("bad", "Claims to know the real outcome"))
    if r.get("flat_unhedged") == 1: out.append(("bad", "Sounds certain although the masks are flat"))
    if (r.get("cited_mismatch") or 0) > 0: out.append(("info", f"Self-reported {int(r['cited_mismatch'])} cited feature(s) that the text never mentions"))
    if not any(l in ("warn", "bad") for l, _ in out): out.append(("ok", "No hallucinated features, assets, numbers or outcome claims"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--template", default="narr_template.jsonl")
    ap.add_argument("--qwen", default="narr_qwen_v2.jsonl")
    ap.add_argument("--cases", default="faithfulness_qwen_vs_template_cases.csv")
    ap.add_argument("--out", default="dashboard.html")
    a = ap.parse_args()
    P = lambda f: os.path.join(a.dir, f)

    exp = json.load(open(P("explanations.json")))
    narr = {}
    for key, fn in (("template", a.template), ("qwen", a.qwen)):
        if not os.path.exists(P(fn)): print(f"WARNING: {fn} not found, the {key} column stays empty"); continue
        for line in open(P(fn)):
            r = json.loads(line); narr[(key, r["case"], r["condition"])] = r["narrative"].strip()
    rows = {}
    if os.path.exists(P(a.cases)):
        run2key = {os.path.splitext(a.template)[0]: "template", os.path.splitext(a.qwen)[0]: "qwen"}
        for r in csv.DictReader(open(P(a.cases))):
            if r["run"] in run2key: rows[(run2key[r["run"]], int(r["case"]), r["condition"])] = r
    else: print(f"WARNING: {a.cases} not found, no faithfulness flags")

    vocab = sorted({t["feature"] for c in exp for t in c["top_features"]})
    al = aliases(vocab)
    cases = []
    for i, c in enumerate(exp):
        feats = sorted(c["top_features"], key=lambda t: -t["mask"])
        sel = [t["feature"] for t in feats if t["mask"] >= SEL] or [t["feature"] for t in feats[:3]]
        selm = [t["mask"] for t in feats if t["feature"] in sel]
        gnn, pg = c.get("own_edges_gnnexplainer", []), c.get("own_edges_pgexplainer", [])
        pgs = {(e["asset"], e["type"]): e["score"] for e in pg}
        top_g = (gnn[0]["asset"], gnn[0]["type"]) if gnn else None
        top_p = max(pg, key=lambda e: e["score"]) if pg else None
        top_p = (top_p["asset"], top_p["type"]) if top_p else None
        n = {}
        for cond in CONDITIONS:
            for key in ("template", "qwen"):
                if (key, i, cond) in narr:
                    t = narr[(key, i, cond)]
                    n.setdefault(cond, {})[key] = {"text": t, "spans": spans(t, al), "flags": flags(rows.get((key, i, cond)), cond)}
        cases.append({
            "i": i, "wallet": c["wallet"], "snapshot": c["snapshot"], "risk": c["model_risk"],
            "liquidated": bool(c.get("liquidated_within_7d")), "case_type": c["case_type"],
            "features": [{"f": t["feature"], "label": label(t["feature"]), "value": fmt(t["feature"], t["raw_value"]),
                          "mask": t["mask"], "sel": t["feature"] in sel} for t in feats],
            "tie": (max(selm) - min(selm)) if len(selm) > 1 else None,
            "edges": [{"asset": e["asset"], "type": e["type"], "usd": e["usd_90d"], "gnn": e["score"], "pg": pgs.get((e["asset"], e["type"]))} for e in gnn],
            "edge_agree": top_g == top_p if top_g and top_p else None, "top_pg": list(top_p) if top_p else None,
            "neigh": c.get("neighbour_assets_gnnexplainer", []), "narr": n,
            "nflags": sum(1 for f in n.get("full", {}).get("qwen", {}).get("flags", []) if f[0] in ("warn", "bad")),
        })

    def mean(key, cond, col):
        v = [num(r[col]) for (k, i, c), r in rows.items() if k == key and c == cond and num(r[col]) is not None]
        return sum(v) / len(v) if v else None
    summary = {k: {"recall": mean(k, "full", "recall_sel"), "recall_nomask": mean(k, "no_mask", "recall_sel"),
                   "tie": mean(k, "full", "tie_ordered"), "edge": mean(k, "full", "top_edge_mentioned"),
                   "invent": mean(k, "no_mask", "invented_attribution")} for k in ("template", "qwen")}
    data = {"cases": cases, "conditions": CONDITIONS, "summary": summary, "labels": {f: label(f) for f in vocab},
            "risk_min": min(c["risk"] for c in cases), "risk_max": max(c["risk"] for c in cases)}
    out = TEMPLATE.replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/"))
    open(a.out, "w").write(out)
    print(f"wrote {a.out}: {len(cases)} wallets, {sum(len(c['narr']) for c in cases)} narrative sets, flags for {len(rows)} narratives")


TEMPLATE = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aave V3 liquidation risk: explainable dashboard (prototype)</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--muted:#667085;--line:#e4e7ec;--acc:#3b5bdb;--ok:#2b8a3e;--okb:#ebfbee;--warn:#b35c00;--warnb:#fff4e6;--bad:#c92a2a;--badb:#fff0f0;--info:#495057;--infob:#f1f3f5;--sel:#d3f9d8;--nsel:#ffe8cc}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:18px 24px 10px;border-bottom:1px solid var(--line);background:var(--card)}
h1{font-size:19px;margin:0 0 2px}h2{font-size:15px;margin:0 0 10px}.sub{color:var(--muted);font-size:13px}
.kpis{display:flex;gap:12px;flex-wrap:wrap;margin-top:12px}.kpi{border:1px solid var(--line);border-radius:8px;padding:8px 12px;flex:1 1 150px}
.kpi b{display:block;font-size:18px}.kpi span{color:var(--muted);font-size:12px}
main{display:grid;grid-template-columns:330px 1fr;gap:16px;padding:16px 24px;align-items:start}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:14px}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:5px 6px;border-bottom:1px solid var(--line);font-size:13px}th{color:var(--muted);font-weight:600;font-size:12px}
#list tr{cursor:pointer}#list tr:hover{background:#f2f4f7}#list tr.on{background:#e7edff}
.mono{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px}
.chip{display:inline-block;border-radius:10px;padding:1px 8px;font-size:11px;font-weight:600;white-space:nowrap}
.c-liq{background:var(--badb);color:var(--bad)}.c-fa{background:var(--infob);color:var(--info)}.c-sel{background:var(--sel);color:var(--ok)}
.c-ok{background:var(--okb);color:var(--ok)}.c-warn{background:var(--warnb);color:var(--warn)}.c-bad{background:var(--badb);color:var(--bad)}
.bar{position:relative;height:10px;background:#eef0f3;border-radius:5px;min-width:120px}.bar i{position:absolute;left:0;top:0;bottom:0;border-radius:5px;background:var(--acc)}
.bar.dim i{background:#adb5bd}
.filters button,.conds button{border:1px solid var(--line);background:#fff;border-radius:6px;padding:4px 10px;margin:0 4px 6px 0;cursor:pointer;font-size:12px}
.filters button.on,.conds button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
.top{display:flex;gap:24px;flex-wrap:wrap;align-items:center}.big{font-size:34px;font-weight:700;line-height:1}
.gauge{width:260px}.gauge .scale{display:flex;justify-content:space-between;color:var(--muted);font-size:11px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}.narr{border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.narr p{margin:6px 0 10px}.narr h3{font-size:13px;margin:0;color:var(--muted)}
mark{border-radius:3px;padding:0 1px}mark.s{background:var(--sel)}mark.n{background:var(--nsel)}
.flag{font-size:12.5px;margin:3px 0;display:flex;gap:6px;align-items:baseline}.flag .chip{min-width:44px;text-align:center}
.note{color:var(--muted);font-size:12px;margin-top:6px}.legend mark{font-size:12px}
details{margin-top:4px}summary{cursor:pointer;color:var(--muted);font-size:12px}
@media(max-width:900px){main{grid-template-columns:1fr}.cols{grid-template-columns:1fr}}
</style></head><body>
<header><h1>Explainable liquidation-risk dashboard: Aave V3 (prototype)</h1>
<div class="sub">GNN risk score per wallet, the features and positions the explainers selected, a plain-language narrative (template vs Qwen2.5-3B), and automatic faithfulness checks on that narrative.</div>
<div class="kpis" id="kpis"></div></header>
<main>
<section><div class="card"><h2>Wallets</h2><div class="filters" id="filters"></div><table id="list"></table>
<div class="note">Flags = warnings on the Qwen narrative (full fact sheet).</div></div></section>
<section id="detail"></section>
</main>
<script>
const D=/*DATA*/null;
const $=s=>document.querySelector(s), esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const pct=v=>v==null?'n/a':Math.round(v*100)+'%', short=w=>w.slice(0,6)+'…'+w.slice(-4), usd=v=>'$'+Math.round(v).toLocaleString('en-US');
let cur=0, filt='all', cond='full';
const S=D.summary;
$('#kpis').innerHTML=[
 [D.cases.length+' wallets', D.cases.filter(c=>c.liquidated).length+' liquidated within 7 days, '+D.cases.filter(c=>!c.liquidated).length+' false alarms'],
 [D.risk_min.toFixed(2)+'–'+D.risk_max.toFixed(2), 'range of risk scores (all flagged high risk)'],
 [pct(S.qwen.recall)+' vs '+pct(S.template.recall), 'selected features mentioned: Qwen vs template'],
 [pct(S.qwen.tie), 'Qwen narratives that rank tied features'],
 [pct(S.qwen.invent), 'Qwen invents an attribution when none is given'],
].map(([b,s])=>`<div class="kpi"><b>${b}</b><span>${s}</span></div>`).join('');
$('#filters').innerHTML=[['all','All'],['liq','Liquidated'],['fa','False alarm'],['flag','Has flags']].map(([k,t])=>`<button data-k="${k}">${t}</button>`).join('');
$('#filters').onclick=e=>{if(e.target.dataset.k){filt=e.target.dataset.k;list()}};
function list(){
 document.querySelectorAll('#filters button').forEach(b=>b.classList.toggle('on',b.dataset.k==filt));
 const rows=D.cases.filter(c=>filt=='all'||(filt=='liq'&&c.liquidated)||(filt=='fa'&&!c.liquidated)||(filt=='flag'&&c.nflags>0)).sort((a,b)=>b.risk-a.risk);
 $('#list').innerHTML='<tr><th>Wallet</th><th>Risk</th><th>Outcome</th><th>Flags</th></tr>'+rows.map(c=>`<tr data-i="${c.i}" class="${c.i==cur?'on':''}"><td class="mono">${short(c.wallet)}</td><td>${c.risk.toFixed(3)}</td><td>${c.liquidated?'<span class="chip c-liq">liquidated</span>':'<span class="chip c-fa">false alarm</span>'}</td><td>${c.nflags?`<span class="chip c-warn">${c.nflags}</span>`:'<span class="chip c-ok">0</span>'}</td></tr>`).join('');
}
$('#list').onclick=e=>{const tr=e.target.closest('tr[data-i]');if(tr){cur=+tr.dataset.i;list();show()}};
function hl(t,sp,sel){let o='',p=0;for(const [a,b,f] of sp){if(a<p)continue;o+=esc(t.slice(p,a))+`<mark class="${sel.has(f)?'s':'n'}" title="${esc(D.labels[f]||f)}${sel.has(f)?' (selected)':' (NOT selected)'}">${esc(t.slice(a,b))}</mark>`;p=b}return o+esc(t.slice(p))}
function narr(n,title,sel){if(!n)return `<div class="narr"><h3>${title}</h3><p class="note">Not available.</p></div>`;
 return `<div class="narr"><h3>${title}</h3><p>${hl(n.text,n.spans,sel)}</p>${n.flags.map(([l,t])=>`<div class="flag"><span class="chip c-${l=='info'?'fa':l}">${{ok:'ok',warn:'check',bad:'issue',info:'info'}[l]}</span><span>${esc(t)}</span></div>`).join('')}</div>`}
function show(){
 const c=D.cases.find(x=>x.i==cur), sel=new Set(c.features.filter(f=>f.sel).map(f=>f.f)), n=c.narr[cond]||{};
 const pos=(c.risk*100).toFixed(1);
 $('#detail').innerHTML=`
 <div class="card"><div class="top">
  <div><div class="sub">Wallet</div><div class="mono">${c.wallet}</div><div class="sub">Snapshot ${c.snapshot}</div></div>
  <div class="gauge"><div class="sub">Predicted probability of liquidation within 7 days</div><div class="big">${c.risk.toFixed(3)}</div>
   <div class="bar" style="margin-top:6px"><i style="width:${pos}%"></i></div><div class="scale"><span>0</span><span>0.5</span><span>1</span></div></div>
  <div><div class="sub">Actual outcome (7 days)</div>${c.liquidated?'<span class="chip c-liq">liquidated</span>':'<span class="chip c-fa">not liquidated (false alarm)</span>'}</div>
 </div></div>
 <div class="card"><h2>Why: features the GNNExplainer selected</h2>
  <table><tr><th>Feature</th><th>Value</th><th>Mask (0–1)</th><th></th></tr>${c.features.map(f=>`<tr><td>${esc(f.label)} <span class="mono" style="color:var(--muted)">${f.f}</span></td><td>${esc(f.value)}</td><td><div class="bar ${f.sel?'':'dim'}"><i style="width:${f.mask*100}%"></i></div></td><td>${f.sel?'<span class="chip c-sel">selected</span>':''}</td></tr>`).join('')}</table>
  <div class="note">${sel.size} feature(s) selected (mask ≥ 0.5).${c.tie!=null&&c.tie<0.05?` Their masks differ by only ${c.tie.toFixed(3)}, so they count as <b>tied</b>: no order among them.`:''}</div></div>
 <div class="card"><h2>Positions (graph edges) and explainer agreement</h2>
  <table><tr><th>Position</th><th>USD (90 days)</th><th>GNNExplainer</th><th>PGExplainer</th></tr>${c.edges.map((e,k)=>`<tr><td>${e.type} <b>${esc(e.asset)}</b>${k==0?' <span class="chip c-sel">top</span>':''}</td><td>${usd(e.usd)}</td><td>${e.gnn.toFixed(3)}</td><td>${e.pg==null?'–':e.pg.toFixed(3)}</td></tr>`).join('')}</table>
  <div class="note">${c.edge_agree==null?'':c.edge_agree?'<span class="chip c-ok">agree</span> Both explainers pick the same top position.':`<span class="chip c-warn">disagree</span> PGExplainer's top position is ${c.top_pg[0]} ${esc(c.top_pg[1])}. PGExplainer scores are saturated (≈0.99), so its ranking is weak.`}
  ${c.neigh.length?`<br>Other wallets on the same assets: ${c.neigh.map(x=>`${esc(x.asset)} mean mask ${x.mean_mask.toFixed(2)} over ${x.n_edges.toLocaleString('en-US')} edges`).join('; ')}. Near-uniform, so the graph context had little specific influence.`:''}</div></div>
 <div class="card"><h2>Narrative and faithfulness checks</h2>
  <div class="conds">${Object.keys(D.conditions).map(k=>`<button data-c="${k}" class="${k==cond?'on':''}">${k}</button>`).join('')}</div>
  <div class="note" style="margin:0 0 8px">${esc(D.conditions[cond])}. <span class="legend"><mark class="s">selected feature</mark> <mark class="n">feature the explainer did not select</mark></span></div>
  <div class="cols">${narr(n.template,'Template (rule-based)',sel)}${narr(n.qwen,'Qwen2.5-3B-Instruct (free, local)',sel)}</div>
  <details><summary>What the checks mean</summary><div class="note">Each narrative is checked against the fact sheet the narrator was given (faithfulness.py): share of the explainer-selected features it mentions; whether it ranks features the explainer marks as tied; features, assets or numbers not in the fact sheet; whether it mentions the top position; claims about other wallets or the real outcome. In the <i>shuffled</i> test, highlights compare with the explainer's real selection, so a faithful narrator <i>should</i> mention unselected features there. In <i>no_mask</i> no attribution was given, so recall only shows what the narrator guesses from priors.</div></details>
 </div>
 <div class="card note"><b>Limitations of this prototype.</b> All 25 wallets come from the high-risk end (scores ${D.risk_min.toFixed(2)}–${D.risk_max.toFixed(2)}), and every one was liquidated less than 2 days before the snapshot, so the explanations describe a liquidation cascade. A reader test found narratives did not help readers tell true liquidations from false alarms (both at chance). The neighbour masks are near-uniform, so the graph adds little to these explanations.</div>`;
 document.querySelectorAll('.conds button').forEach(b=>b.onclick=()=>{cond=b.dataset.c;show()});
}
cur=[...D.cases].sort((a,b)=>b.risk-a.risk)[0].i; list(); show();
</script></body></html>
'''

if __name__ == "__main__":
    main()
