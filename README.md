# Financial System Digital Twin for Cross-Market Stress Propagation

**Real-Time Network Simulation Using Graph Attention Networks**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![SSRN](https://img.shields.io/badge/SSRN-Working%20Paper-orange.svg)](https://ssrn.com)

> Bhatia, C., Vadalkar, H., & Bhatia, S. (2026). *A Financial System Digital Twin for Cross-Market Stress Propagation: Real-Time Network Simulation Using Graph Attention Networks.* Working Paper.

---

## Overview

This repository contains the complete, self-contained pipeline for the paper above. We formally define a **financial system digital twin** as a continuously-updating directed network simulation of cross-market stress, specifying four testable properties:

| Property | Definition |
|---|---|
| **State synchronisation** | Network updates daily on live market data |
| **Bidirectionality** | Directed stress transmission, not symmetric correlation |
| **Counterfactual tractability** | Supports what-if shock propagation queries |
| **Crisis fidelity** | Validated against three historical crises |

The implementation combines **DCC-GARCH(1,1)** conditional correlation estimation with **rolling Granger causality** tests to construct directed market networks, then trains a **two-layer Graph Attention Network (GAT)** to classify market-days as stressed or non-stressed across 17 global equity indices (2000–2024).

---

## Key Results

### Main Benchmark: GAT vs. Diebold-Yilmaz (2012)

| Model | F1 | AUROC | Precision | Recall |
|---|---|---|---|---|
| **GAT (this paper)** | **0.575** | **0.972** | 0.422 | 0.905 |
| Diebold-Yilmaz (2012) | 0.045 | 0.617 | 0.023 | 0.936 |

GAT achieves **12.9× higher F1** and **57.5 percentage-point higher AUROC** vs. the DY connectedness baseline.

### Crisis Backtests

| Crisis | Period | F1 | AUROC |
|---|---|---|---|
| Global Financial Crisis | Sep 2008 – Mar 2009 | 0.808 | 0.307 |
| European Debt Crisis | Jul 2011 – Dec 2011 | 0.934 | 0.287 |
| COVID-19 Shock | Feb 2020 – May 2020 | 0.908 | 0.987 |

### Ablation: Does Network Structure Matter?

| Variant | F1 | AUROC |
|---|---|---|
| Original (DCC-Granger graph) | 0.575 | 0.972 |
| Shuffled edges | 0.570 | 0.975 |

Node-level volatility features carry the dominant stress signal. Directed topology provides marginal additive information under the current label definition — motivating future work on richer edge specifications.

### Runtime
Full daily update (data acquisition → network construction → inference): **2.4ms median on CPU**.

---

## Data

All data sources are **publicly available**. No proprietary data or paid APIs required.

| Source | Data | Access |
|---|---|---|
| Yahoo Finance | Daily equity index prices, 17 markets | Free via `yfinance` |
| FRED | Macroeconomic variables (VIX, TED spread, yield curve) | Free API key at [fred.stlouisfed.org](https://fred.stlouisfed.org) |
| World Bank | GDP weights for market sizing | Free via `wbdata` |

Markets covered: S&P 500, FTSE 100, DAX, CAC 40, Nikkei 225, Hang Seng, Shanghai Composite, BSE Sensex, ASX 200, TSX, Bovespa, IPC Mexico, KOSPI, Straits Times, MSCI EM, Euro Stoxx 50, Russell 2000.

---

## Installation

```bash
git clone https://github.com/chandnibhatia/financial-system-digital-twin.git
cd financial-system-digital-twin
pip install -r requirements.txt
```

The pipeline also auto-installs missing dependencies on first run — it works in Google Colab with no setup.

**Optional (recommended):** Set a free FRED API key for real macro data:
```bash
export FRED_API_KEY="your_key_here"
```
Without it, the pipeline falls back to synthetic macro proxies and still runs end-to-end.

---

## Usage

```bash
python gnn_contagion.py
```

The pipeline runs all five stages sequentially:

1. **Data acquisition** — downloads prices, macro variables, GDP weights
2. **Network construction** — DCC-GARCH(1,1) + rolling Granger causality → directed daily graphs
3. **GAT training & evaluation** — chronological 80/20 split, walk-forward validation
4. **Diebold-Yilmaz baseline** — VAR(4), 10-day GFEVD, rolling recompute
5. **Crisis backtests + ablation** — outputs tables and results JSON

On first run, Granger causality matrices are cached to `data/granger_cache.pkl` (~15MB). Subsequent runs skip this stage and complete in seconds.

**Fast mode** (for development): set `FAST_MODE = True` at the top of `gnn_contagion.py` to run on a 3-year subsample with reduced epochs.

---

## Repository Structure

```
financial-system-digital-twin/
├── gnn_contagion.py          # Complete self-contained pipeline
├── requirements.txt          # Explicit package versions
├── CITATION.cff              # Machine-readable citation
├── LICENSE                   # MIT
├── results/
│   ├── comparison_GAT_vs_DY.csv
│   ├── table3_crisis_backtests.csv
│   ├── table4_warning_timeliness.csv
│   ├── table5_shuffled_edge_ablation.csv
│   ├── macro_data_summary.csv
│   └── results_summary.json
└── data/                     # Auto-created on first run (gitignored)
    ├── granger_cache.pkl
    └── macro_cache.pkl
```

---

## Reproducing Paper Results

All tables in the paper are generated directly by `gnn_contagion.py`. Set `FAST_MODE = False` (default) before running. Results are written to `results/` and match the values in `results/results_summary.json`.

Expected runtime on CPU (full mode): approximately 45–90 minutes, dominated by the Granger causality rolling window computation (cached after first run).

---

## Citation

If you use this code or the methodology, please cite:

```bibtex
@techreport{bhatia2026digitaltwin,
  title     = {A Financial System Digital Twin for Cross-Market Stress Propagation:
               Real-Time Network Simulation Using Graph Attention Networks},
  author    = {Bhatia, Chandni and Vadalkar, Harry and Bhatia, Sunil},
  year      = {2026},
  month     = {April},
  type      = {Working Paper},
  note      = {Available at SSRN: https://ssrn.com/abstract=XXXXXXX}
}
```

*(Update the SSRN abstract number once assigned.)*

---

## Authors

**Chandni Bhatia** — Independent Researcher, Jersey City, NJ
[LinkedIn](https://www.linkedin.com/in/chandni-bhatia-cqf-frm-b1bb4285/) · MFE, University of California Berkeley · CQF · FRM

**Harry Vadalkar** — Independent Researcher · CFA · PhD Candidate, Texas Tech University

**Sunil Bhatia** — Independent Researcher, Mumbai

---

## License

MIT License. See [LICENSE](LICENSE) for details. You are free to use, adapt, and build on this work with attribution.
