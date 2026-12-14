# Explainable liquidation-risk prediction on Aave V3

Code and results for the MSc project report *Explainable Risk Scoring for Decentralized Lending Protocols: A Graph Neural Network and LLM-Based Framework for Liquidation Risk Prediction on Aave V3* (UFCF9Y-60-M CSCT Masters Project, UWE Bristol, 2027).

![Dashboard prototype](dashboard/screenshot.png)

## Overview

The pipeline predicts whether an Aave V3 wallet is liquidated within the next 7 days and asks three research questions:

- **RQ1.** Do graph neural networks (GCN, GraphSAGE, GAT, an edge-aware wallet-asset GNN) beat tabular baselines (logistic regression, XGBoost, MLP)?
- **RQ2.** Which graph explainer (GNNExplainer, PGExplainer, gradient saliency) gives faithful, stable and robust explanations?
- **RQ3.** Can a free LLM (Qwen2.5-3B-Instruct) turn those explanations into faithful risk narratives, compared with a template baseline?

A static, offline dashboard shows the risk score, explanation, narratives and faithfulness flags for each explained case.

Everything runs on the free tiers of Google Colab and BigQuery. No paid API is needed.

## Repository structure

```
aave-liquidation-xai/
├── sql/
│   └── 01_extract_aave_events.sql   BigQuery: Aave V3 Pool event logs -> one clean events table
├── src/                       Python scripts, in run order
│   ├── fetch_prices.py        daily USD prices per asset (DefiLlama, free, no key)
│   ├── build_dataset.py       weekly wallet snapshots, 7-day label, time split, graph, leakage self-test
│   ├── train_lr.py            logistic regression baseline
│   ├── train_xgb.py           XGBoost baseline and feature-set ablations (--tuned for the regularised run)
│   ├── train_gnn.py           MLP, GNN-bip, GCN, GraphSAGE, GAT
│   ├── explain.py             global importance, GNNExplainer, PGExplainer, saliency
│   ├── explain_quality.py     fidelity (+/-) and cross-seed stability of explanations
│   ├── robustness.py          explanation robustness under input noise
│   ├── llm_explain.py         fact sheets, Qwen and template narratives
│   ├── faithfulness.py        faithfulness checks and simulated reader test
│   ├── make_mock.py           small mock inputs to test phase 4 without a GPU
│   ├── colab_cells.py         Colab cells for phase 4
│   └── build_dashboard.py     builds dashboard/dashboard.html from the results
├── data/
│   └── tokens.csv             asset address, symbol, decimals (66 tokens)
├── notebooks/
│   └── aave_pipeline2.ipynb   Colab notebook with the printed outputs of the runs in the report
├── results/
│   ├── phase2/                XGBoost results (plain and regularised), per feature set and seed
│   ├── phase3/                explanations.json, explain_robustness.csv
│   │   └── early_single_seed/ first single-seed explainer run (GNN permutation vs XGBoost SHAP ranking)
│   └── phase4/                narratives (Qwen, template), faithfulness and reader-test scores
└── dashboard/
    ├── dashboard.html         offline dashboard: open it in any browser
    └── screenshot.png
```

## Pipeline

| Phase | What | Scripts |
|---|---|---|
| 1. Data | Aave V3 events extracted from public Ethereum logs in BigQuery, daily USD prices, weekly wallet snapshots, 7-day label, time split with embargo, wallet-asset graph, no-leakage self-test | `sql/01_extract_aave_events.sql`, `fetch_prices.py`, `build_dataset.py` |
| 2. Models (RQ1) | LR, XGBoost (plain and regularised), MLP, GNN-bip, GCN, GraphSAGE, GAT, 3 seeds | `train_lr.py`, `train_xgb.py`, `train_gnn.py` |
| 3. Explanations (RQ2) | GNNExplainer, PGExplainer, saliency; fidelity, stability, robustness | `explain.py`, `explain_quality.py`, `robustness.py` |
| 4. LLM layer (RQ3) | Qwen2.5-3B and template narratives under four conditions; faithfulness checks; reader test | `llm_explain.py`, `faithfulness.py`, `colab_cells.py` |
| 5. Dashboard | Static HTML, no server | `build_dashboard.py` |

## How to run (Google Colab)

1. Upload the scripts to one Colab (or Google Drive) folder and open `notebooks/aave_pipeline2.ipynb`. Set `PROJECT` to your own GCP project in cell 0.
2. **Phase 1:**
   - Run `sql/01_extract_aave_events.sql` in the BigQuery console (replace `YOUR_PROJECT.YOUR_DATASET` first; it stays within the free 1 TB/month scan).
   - `python fetch_prices.py --tokens tokens.csv --start 2023-01-01 --end 2026-11-01 --out prices_daily.csv` (`data/tokens.csv` is included; the notebook can also rebuild it).
   - `python build_dataset.py --bq-project YOUR-GCP-PROJECT --bq-table YOUR_DATASET.aave_v3_eth_events --prices prices_daily.csv --out out --k 7 --selftest`
     (notebook cells 2 to 4; the self-test must print `PASS`).
3. **Phase 2:**
   ```
   python train_xgb.py --snapshots out/snapshots.parquet --seeds 3
   python train_xgb.py --snapshots out/snapshots.parquet --seeds 3 --tuned --out xgb_tuned.csv
   python train_lr.py  --snapshots out/snapshots.parquet
   python train_gnn.py --snapshots out/snapshots.parquet --events out/events_usd.parquet --seeds 3 --sets all --archs mlp,bip,gcn,sage,gat
   ```
4. **Phase 3:**
   ```
   python explain_quality.py --snapshots out/snapshots.parquet --events out/events_usd.parquet --tokens tokens.csv --seeds 3
   python robustness.py --explanations explanations.json
   ```
5. **Phase 4:** follow `src/colab_cells.py` on a T4 GPU runtime (Qwen is downloaded from Hugging Face). `make_mock.py` builds small inputs for a quick CPU test.
6. **Phase 5:** `python build_dashboard.py --dir . --out dashboard.html`

Main dependencies: `pandas`, `pyarrow`, `google-cloud-bigquery`, `scikit-learn`, `xgboost`, `torch`, `torch_geometric`, `transformers`, `accelerate`.

## Key results

Test period, all features (mean of 3 seeds; random PR-AUC = 0.004):

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| Rule (`ltv_proxy` only) | 0.009 | 0.619 |
| Logistic regression | 0.029 | 0.858 |
| GCN | 0.032 | 0.847 |
| XGBoost | 0.061 | 0.884 |
| GAT | 0.078 | 0.886 |
| MLP (no graph) | 0.086 | 0.884 |
| GNN-bip (edge-aware) | 0.086 | 0.889 |
| GraphSAGE | **0.089** | **0.889** |

- **RQ1:** GraphSAGE, GNN-bip and the graph-free MLP are statistically tied, so the graph adds no clear gain. Liquidation history carries most of the signal.
- **RQ2:** Saliency is the most faithful feature explainer (fid+ 0.56 vs 0.46 for GNNExplainer and 0.06 for random). No explainer finds a role for the edges, consistent with RQ1. Explanations are robust to small input noise.
- **RQ3:** With the attribution, Qwen2.5-3B mentions 75% of the selected features (36% without it), follows shuffled attributions only weakly, and invents an attribution in 60% of narratives that were given none, while almost never inventing facts. The template baseline is faithful by construction. The simulated reader test is at chance for both.

## Data

Public Aave V3 Ethereum Core market events (January 2023 to November 2026) from Google BigQuery's public Ethereum data: 4.77 million events, 285,029 wallets, 29,020 liquidations. Wallet addresses are pseudonymous public identifiers. Raw data and model files are not stored here (see `.gitignore`); the scripts rebuild them.
