"""30-day study: ten consecutive 3-day blocks sharing one monthly peak demand charge."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bound import cost_lower_bound
from src.costing import validate_schedule_independently
from src.data import generate_controlled_dataset, load_tariff
from src.solver import solve_asap, solve_cpsat, solve_edd

CAP, BLOCK, BLOCKS = 120.0, 288, 10
TARIFFS = {"DE-LU": "tariff_eu_delu_nov2026.json", "BD-MT3": "tariff_bd_mt3_11kv.json"}
METHODS = ["EDD", "Start-early", "Price-blind", "Price-aware"]


def run_month(task):
    market, load, rep = task
    base = load_tariff(ROOT / "config" / TARIFFS[market])
    measured = base.demand_charge_mode == "measured_peak"
    energy = {m: 0.0 for m in METHODS}
    peak = {m: 0.0 for m in METHODS}
    late = {m: 0 for m in METHODS}
    energy_bounds, with_demand_extra, jobs_total = [], [], 0

    for k in range(BLOCKS):
        tariff = replace(base, price_offset_slots=k * BLOCK)
        seed = 10000 * rep + 100 * int(load * 100) + k
        machines, jobs, ops, _ = generate_controlled_dataset(seed=seed, target_bottleneck_util=load)
        edd = solve_edd(machines, jobs, ops, tariff, kw_cap=CAP, fixed_horizon_slots=BLOCK)
        warm = edd.scheduled_ops or None
        blind = solve_cpsat(machines, jobs, ops, tariff, CAP, BLOCK, use_price=False,
                            random_seed=101, max_deterministic_time=5.0, warm_start_ops=warm)
        assert blind.status != "infeasible", task
        aware = solve_cpsat(machines, jobs, ops, tariff, CAP, BLOCK, stage_a_result=blind,
                            max_deterministic_time=5.0, peak_floor_kw=peak["Price-aware"])
        early = solve_asap(machines, jobs, ops, tariff, CAP, BLOCK, blind.total_weighted_tardiness,
                           warm_start_ops=blind.scheduled_ops)
        results = {"EDD": edd, "Start-early": early, "Price-blind": blind, "Price-aware": aware}
        for name, r in results.items():
            if r.status == "infeasible":
                energy[name] = float("nan")
                continue
            assert validate_schedule_independently(machines, jobs, ops, r.scheduled_ops, CAP, BLOCK) == []
            energy[name] += r.energy_cost_bdt
            peak[name] = max(peak[name], r.peak_kw)
            late[name] += r.late_jobs
        jobs_total += len(jobs)

        # Month lower bound: all blocks' energy bounds, plus the largest extra that any single
        # block's demand charge forces (the monthly peak is at least every block's peak).
        limit = aware.total_weighted_tardiness
        only_energy = cost_lower_bound(machines, jobs, ops, replace(tariff, demand_charge_mode="sanctioned_fixed"),
                                       CAP, BLOCK, limit, hint=aware.scheduled_ops, max_deterministic_time=10.0)
        energy_bounds.append(only_energy.lower_bound)
        if measured:
            both = cost_lower_bound(machines, jobs, ops, tariff, CAP, BLOCK, limit,
                                    hint=aware.scheduled_ops, max_deterministic_time=10.0)
            with_demand_extra.append(both.lower_bound - only_energy.lower_bound)

    rows = []
    bound = sum(energy_bounds)
    bound += max(with_demand_extra) if measured else base.demand_charge_per_kw_month * base.sanctioned_load_kw
    for name in METHODS:
        billed = peak[name] if measured else base.sanctioned_load_kw
        demand = base.demand_charge_per_kw_month * billed
        rows.append({"Market": market, "Load_Pct": int(load * 100), "Month": rep, "Jobs": jobs_total,
                     "Method": name, "Currency": base.currency, "Energy_Cost": round(energy[name], 2),
                     "Peak_kW": round(peak[name], 2), "Demand_Charge": round(demand, 2),
                     "Total_Bill": round(energy[name] + demand, 2), "Late_Jobs": late[name],
                     "Lower_Bound": round(bound, 2) if name == "Price-aware" else None})
    print("done", task, flush=True)
    return rows


def summarise(raw):
    out = []
    for (market, load), group in raw.groupby(["Market", "Load_Pct"]):
        bill = group.pivot(index="Month", columns="Method", values="Total_Bill")
        aware = group[group.Method == "Price-aware"].set_index("Month")
        peaks = group.groupby("Method").Peak_kW.mean()
        row = {"Market": market, "Load_Pct": load, "Months": len(bill)}
        for base in ["Price-blind", "Start-early", "EDD"]:
            saving = (bill[base] - bill["Price-aware"]) / bill[base] * 100
            key = base.replace("-", "_")
            row.update({f"Saving_vs_{key}_Mean_Pct": round(saving.mean(), 2),
                        f"Saving_vs_{key}_Min_Pct": round(saving.min(), 2),
                        f"Saving_vs_{key}_Max_Pct": round(saving.max(), 2)})
        gap = (aware.Total_Bill - aware.Lower_Bound) / aware.Total_Bill * 100
        row.update({"Gap_Mean_Pct": round(gap.mean(), 2), "Gap_Max_Pct": round(gap.max(), 2),
                    "Peak_kW_Blind": round(peaks["Price-blind"], 1), "Peak_kW_Aware": round(peaks["Price-aware"], 1)})
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", type=int, default=3, help="Independent synthetic job months per setting")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    tasks = [(m, load, rep) for m in TARIFFS for load in (0.4, 0.6) for rep in range(1, args.months + 1)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        raw = pd.DataFrame([row for rows in pool.map(run_month, tasks) for row in rows])
    out = ROOT / "docs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out / "month_nov2026_runs.csv", index=False)
    summary = summarise(raw)
    summary.to_csv(out / "month_nov2026_summary.csv", index=False)
    print(summary.T.to_string())
