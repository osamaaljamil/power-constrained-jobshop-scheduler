# Power-Constrained Job-Shop Scheduler (OR-Tools CP-SAT)

![CI](https://img.shields.io/badge/CI-GitHub%20Actions%20pytest-brightgreen)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Solver](https://img.shields.io/badge/Solver-OR--Tools%20CP--SAT-orange)

A deterministic, zero-CapEx **power-constrained job-shop scheduler** for a 3-machine auto-parts cell (**Induction Heater `M1`**, **Heat-Treatment Furnace `M2`**, **CNC Machining Center `M3`**). Using Google OR-Tools CP-SAT, it enforces hard routing, machine capacity, release-time, and 15-minute plant kW-cap constraints (including idle load and operation start-up spikes), minimizes total weighted tardiness first, and then minimizes electricity cost—supporting both fixed Time-of-Use (TOU) tariffs and real public hourly/15-minute wholesale spot-price CSVs with optional measured peak-kW demand charges.

> **Simulation Notice:** All scheduling results below are **simulated** on synthetic auto-parts job sets with assumed machine power profiles. Schedules labeled `feasible` or `tardiness-feasible` hit the deterministic time limit and are **not** proven optimal.

---

## Key Results: 30-day study (simulated)

100 jobs per month, scheduled as ten consecutive 3-day blocks, 120 kW cap, three independent job months per row. Total bill = energy for 30 days plus one monthly demand charge. Germany uses real November 2026 day-ahead prices; Bangladesh uses the official BERC 11 kV industrial tariff.

| Market | Bottleneck load | Saving vs. price-blind: mean (min / max) | vs. start-early | Mean saving per month | Above proven lower bound: mean / max |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Germany (DE-LU) | 40% | **5.71%** (5.49 / 5.99) | 5.83% | EUR 542 | 0.83% / 1.45% |
| Germany (DE-LU) | 60% | **2.76%** (2.40 / 3.32) | 2.63% | EUR 334 | 2.18% / 4.16% |
| Bangladesh (MT-3) | 40% | **3.89%** (3.49 / 4.17) | 3.99% | BDT 16,338 | 0.00% / 0.00% |
| Bangladesh (MT-3) | 60% | **2.23%** (2.02 / 2.47) | 2.39% | BDT 12,555 | 0.56% / 0.64% |

- Price-aware scheduling finished no more jobs late than price-blind (mean 1.7 of 100 at 40% load, 9.7 at 60%).
- In Germany it also lowered the mean monthly peak from 119 to 108 kW at 40% load, and to 117 kW at 60%.
- Bangladesh MT-3 bills demand on the sanctioned load, so scheduling can only save energy cost there.
- At 60% load the earliest-due-date rule could not fit every job inside its block, so it has no result.
- **Lower bound:** a second time-indexed model (`src/bound.py`) limits how much any schedule with the same per-block tardiness could still save.

Raw results: [`docs/results/`](docs/results/). Reproduce with `python scripts/run_month.py` (about 40 minutes on 2 cores).

---

## Quick Start & Reproduction Commands

```bash
pip install -r requirements.txt
pytest -v
```

### 1. Single-Instance Comparison & Gantt Chart (Real Public DE-LU Spot CSV + Measured Peak)
```bash
python -m src.cli run   --tariff config/tariff_eu_delu.json   --cap 120 --load 40 --seed 1001 --det-time 3.0   --verify-determinism --bound --out-dir output/gantt_demo
cp output/gantt_demo/gantt_120kw.png docs/images/gantt_120kw.png
```

### 2. Demand-Charge & Tariff-Spread Sensitivity Sweep (EU DE-LU `measured_peak`)
```bash
python -m src.cli sweep   --tariff config/tariff_eu_delu.json   --cap 120 --load 40 --seed 1001 --det-time 15.0   --demand-charges 0 5 15 30 60   --spread-multipliers 0.0 0.5 1.0 1.5 2.0   --out-dir output/sensitivity_demo
cp output/sensitivity_demo/sensitivity_sweep_plot.png docs/images/sensitivity_eu_delu.png
```

### 3. Bangladesh 11 kV (MT-3)
```bash
python -m src.cli run --tariff config/tariff_bd_mt3_11kv.json --cap 95 --load 60 --seed 42 --det-time 3.0 --out-dir output/bd_mt3_demo
```

### 4. Plant kW-Cap Sweep & Fresh Public Price Fetch
```bash
python -m src.cli sweep --tariff config/tariff_bd_tou.json --caps 65 75 85 95 110 135 --out-dir output/sweep
python -m src.cli fetch-tariff --bzn DE-LU --start 2026-12-14 --end 2026-12-20 --hourly --out data/tariff_de_lu_hourly_custom.csv
```

---

## Key Results (simulated)

Real DE-LU hourly prices, assumed demand charge (15 EUR/kW-month), 120 kW cap, 10 job sets per load level. Total bill means 3 days of energy plus the demand charge prorated to the same 3 days.

| Bottleneck load | Total bill saving vs. price-blind: mean (min / max) | vs. start-early: mean (min / max) | Mean peak kW (price-blind → price-aware) | Distance from proven lower bound: mean / max |
| :---: | :---: | :---: | :---: | :---: |
| 40% | **5.75%** (2.74 / 7.95) | 6.61% (2.85 / 9.27) | 116.2 → 101.7 | 1.85% / 5.19% |
| 60% | **4.15%** (-0.22 / 6.24) | 4.75% (-0.92 / 7.84) | 117.4 → 108.7 | 3.66% / 10.91% |

Raw per-instance results: [`docs/results/`](docs/results/). Reproduce with `python scripts/run_stage2.py` (about 10 minutes on 2 cores).

**How to read this**
- **Price-blind** minimizes weighted tardiness only. Many schedules tie, so the one returned depends on the solver's starting point.
- **Start-early** is also price-blind, but breaks those ties by starting operations as early as possible.
- **Proven lower bound** comes from a second, time-indexed model (`src/bound.py`). No schedule with the same or lower weighted tardiness can cost less.
- A saving can be negative because the solver is time-limited and compares against a 5-seed average.

## Example Schedule (one 3-day block, December 2026 prices)

![Price-Blind vs. Price-Aware Gantt Chart](docs/images/gantt_120kw.png)

*One instance (`seed=1001`, 40% load). Energy cost 597.58 → 574.52 EUR (3.86%), total bill 771.58 → 730.52 EUR (5.32%), at most 3.67% above the lower bound. All 5 price-blind seeds gave the same result, so their average says nothing about robustness. Exact values for time-limited solves can differ slightly between machines.*

---

## Sensitivity Analysis (Demand Charge & Tariff Spread)

Because the Bangladesh tariff configs use a fixed sanctioned load (`120 kW`, `sanctioned_fixed`), changing the demand-charge rate there changes only the fixed monthly bill and does **not** affect the schedule. Schedule-affecting demand-charge sensitivity is therefore run on `config/tariff_eu_delu.json` (`measured_peak`) via `cli.py sweep`:

- **Tariff-spread multiplier $m \ge 0$ (fixed TOU):** $r_{\text{off-peak}}' = r_{\text{off-peak}}$, $r_{\text{peak}}' = \max\!\big(0,\; r_{\text{off-peak}} + m(r_{\text{peak}} - r_{\text{off-peak}})\big)$.
- **Tariff-spread multiplier $m \ge 0$ (hourly/15-min spot CSV):** mean-preserving scaling around the horizon mean $\bar{r}$, $r_t' = \max\!\big(0,\; \bar{r} + m(r_t - \bar{r})\big)$.
- **Total Bill definition:** In `config/tariff_eu_delu.json` (`prorate_demand_charge: true`), **Total Bill** equals `Energy Cost + Prorated Demand Charge` over the 3-day horizon (`288 / 2880 = 10%` of the monthly measured-peak demand charge). Full-month demand charges are also reported separately in the CSV.

![Demand Charge and Tariff Spread Sensitivity](docs/images/sensitivity_eu_delu.png)

*Simulated on `seed=1001`, 40% load, 120 kW cap, `det_time=15.0`. One job set and one week of prices, so read it as a trend, not a forecast.*

---

## Data Sources Table

Allowed labels: `official`, `measured`, `datasheet`, `public dataset`, `third-party`, `assumed`.

| Parameter / Asset | Value(s) | Label | Source & Verification Status |
| :--- | :--- | :---: | :--- |
| **Machine `M1` (Induction Heater)** | Idle `3.0` / Proc `45.0` / Startup `15.0` kW | `assumed` | Synthetic auto-parts cell placeholder (`data/machines.csv`) |
| **Machine `M2` (Heat-Treatment Furnace)** | Idle `8.0` / Proc `35.0` / Startup `12.0` kW | `assumed` | Synthetic auto-parts cell placeholder (`data/machines.csv`) |
| **Machine `M3` (CNC Machining Center)** | Idle `2.0` / Proc `18.0` / Startup `6.0` kW | `assumed` | Synthetic auto-parts cell placeholder (`data/machines.csv`) |
| **Synthetic Jobs & Operations** | 10 jobs, 30 ops, 15-min slots | `assumed` | Fixed-seed generator (`src/data.py`, `data/jobs.csv`, `data/operations.csv`) |
| **DE-LU Prices, November 2026** (30-day study) | 2,880 15-min prices, `78.45–653.38 EUR/MWh` | `public dataset` | Bundesnetzagentur \| SMARD.de via Energy-Charts API (`CC BY 4.0`, wholesale only) |
| **DE-LU Prices, Dec 14–20, 2026** (examples) | hourly and 15-min | `public dataset` | Same source |
| **EU Measured-Peak Demand Charge** | `15.0 EUR/kW-month` | `assumed` | Placeholder |
| **Bangladesh 11 kV (MT-3)** | Peak `16.06`, off-peak `11.56` BDT/kWh, demand `90` BDT/kW/month on sanctioned load, peak 17:00–23:00 | `official` | BERC retail tariff notice, 3 June 2026, effective from the June 2026 bill month |
| **Bangladesh 33 kV (HT-3)** | Peak `15.93`, off-peak `11.47` BDT/kWh | `official` | Same notice. Not applicable to a 120 kW plant; used only by earlier experiment scripts |
| **Sanctioned Load** | `120 kW` | `assumed` | Assumed plant contract |
| **External Machine Power References** *(comparison only, not substituted)* | CNC & 10-machine plant smart-meter logs | `public dataset` | HIPE v1.0.1 (`DOI: 10.5281/zenodo.14054902`, CC BY 4.0); Wuwer & Brillinger 2021 (`DOI: 10.17632/7cghj7fffp.1`, CC BY 4.0) |

---

## Limitations
- **No Waiting, Storage, Cooling, or WIP Cost:** Jobs can wait any length of time between machines with no storage, cooling, or work-in-progress (WIP) penalty (e.g., heated billets leaving the induction heater do not lose thermal energy or incur re-heating penalties while waiting for the furnace or CNC).
- **Feasible ≠ Proven Optimal:** Most price-aware schedules hit the solver time limit. Use `--bound` to see how far one can be from optimal.
- **Block structure:** The month is solved block by block. Jobs do not cross blocks, the running monthly peak is carried forward, and the factory works all 30 days.
- **Bills exclude** VAT, network fees and levies.
- **Simulated inputs:** Machine power, job orders, the German demand charge and the 120 kW sanctioned load are assumptions.

---

## Repository Layout
```text
power-constrained-jobshop-scheduler/
├── .github/workflows/ci.yml              # GitHub Actions pytest + CLI smoke test (Python 3.11 & 3.12)
├── config/
│   ├── tariff.json                       # Default Bangladesh 33 kV HT-3 config (official rates, not applicable at 120 kW)
│   ├── tariff_bd_tou.json                # Bangladesh 33 kV HT-3 config (official rates, not applicable at 120 kW)
│   ├── tariff_bd_mt3_11kv.json           # Bangladesh 11 kV MT-3 config (official rates)
│   ├── tariff_eu_delu_nov2026.json       # 30-day study: DE-LU November 2026
│   └── tariff_eu_delu.json               # EU DE-LU hourly spot CSV + measured peak demand config
├── data/
│   ├── machines.csv                      # 3 auto-parts machines (assumed kW + source labels)
│   ├── jobs.csv                          # Canonical 10-job synthetic dataset (seed 42)
│   ├── operations.csv                    # 30 operations with routings and 15-min slot durations
│   ├── tariff_de_lu_hourly_dec2026.csv   # Real DE-LU hourly spot prices (CC BY 4.0)
│   └── tariff_de_lu_15min_dec2026.csv    # Real DE-LU 15-min spot prices (CC BY 4.0)
├── docs/results/                         # Benchmark CSVs behind the Key Results table
├── docs/images/
│   ├── gantt_120kw.png                   # Price-Blind vs. Price-Aware Gantt + load chart
│   └── sensitivity_eu_delu.png           # Demand-charge & tariff-spread sensitivity chart
├── src/
│   ├── data.py                           # Models, provenance fields, CSV/JSON loaders, sensitivity overrides
│   ├── bound.py                          # Time-indexed model that proves a cost lower bound
│   ├── costing.py                        # Tariff expansion, spread scaling, PF demand charge, validator
│   ├── solver.py                         # EDD, price-aware, price-blind and start-early schedulers
│   ├── export.py                         # Excel workbook, Gantt, cap-sweep & sensitivity plots
│   └── cli.py                            # Unified CLI (run, sweep, fetch-tariff)
├── scripts/                              # 30-day study (run_month.py) and earlier 3-day experiments
├── tests/                                # Hand-solved cases, determinism, CLI, sensitivity & data-source tests
├── pyproject.toml
├── requirements.txt
└── LICENSE
```
