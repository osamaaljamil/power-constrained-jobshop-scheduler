"""Re-run 60% and 80% load levels with max_deterministic_time=10.0 (supports chunked execution)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import generate_controlled_dataset, load_tariff
from src.costing import validate_schedule_independently
from src.solver import solve_edd, solve_cpsat, solve_cpsat_price_blind_multiseed, DEFAULT_BLIND_SEEDS

LEVEL_CONFIG = {
    60: (0.60, list(range(2001, 2031))),
    80: (0.80, list(range(3001, 3031))),
}
KW_CAP = 95.0
DUE_DATE_SLACK_FACTOR = 2.0
DET_TIME_LIMIT = 10.0


def _run_one(args):
    pct, target_util, seed, tariff_path = args
    tariff = load_tariff(tariff_path)
    machines, jobs, ops, meta = generate_controlled_dataset(
        seed=seed,
        target_bottleneck_util=target_util,
        due_date_slack_factor=DUE_DATE_SLACK_FACTOR,
    )

    edd = solve_edd(machines, jobs, ops, tariff, kw_cap=KW_CAP)
    eval_horizon = edd.horizon_slots if edd.status != "infeasible" else 576
    warm = edd.scheduled_ops if edd.status != "infeasible" else None

    blind = solve_cpsat_price_blind_multiseed(
        machines, jobs, ops, tariff, kw_cap=KW_CAP, horizon_slots=eval_horizon,
        seeds=DEFAULT_BLIND_SEEDS, num_workers=1, max_deterministic_time=DET_TIME_LIMIT,
        warm_start_ops=warm,
    )

    pa = solve_cpsat(
        machines, jobs, ops, tariff, kw_cap=KW_CAP, horizon_slots=eval_horizon,
        use_price=True, random_seed=DEFAULT_BLIND_SEEDS[0], num_workers=1,
        max_deterministic_time=DET_TIME_LIMIT, warm_start_ops=warm,
        stage_a_result=blind.runs[0],
    )

    n_valid = 0
    if edd.status != "infeasible":
        assert validate_schedule_independently(machines, jobs, ops, edd.scheduled_ops, KW_CAP, eval_horizon) == []
        n_valid += 1
    for r in blind.runs:
        if r.status != "infeasible":
            assert validate_schedule_independently(machines, jobs, ops, r.scheduled_ops, KW_CAP, eval_horizon) == []
            n_valid += 1
    if pa.status != "infeasible":
        assert validate_schedule_independently(machines, jobs, ops, pa.scheduled_ops, KW_CAP, eval_horizon) == []
        n_valid += 1

    if pa.status != "infeasible" and blind.status != "infeasible":
        sav_blind_bdt = blind.mean_energy_cost_bdt - pa.energy_cost_bdt
        sav_blind_pct = (sav_blind_bdt / blind.mean_energy_cost_bdt) * 100.0
    else:
        sav_blind_bdt = float("nan")
        sav_blind_pct = float("nan")

    if pa.status != "infeasible" and edd.status != "infeasible":
        sav_edd_bdt = edd.energy_cost_bdt - pa.energy_cost_bdt
        sav_edd_pct = (sav_edd_bdt / edd.energy_cost_bdt) * 100.0
    else:
        sav_edd_bdt = float("nan")
        sav_edd_pct = float("nan")

    row = {
        "Load_Level_Pct": pct,
        "Det_Time_Limit": DET_TIME_LIMIT,
        "Seed": seed,
        "Actual_Bottleneck_Util_Pct": round(meta["actual_bottleneck_util"] * 100.0, 2),
        "Last_Due_Slot": meta["last_due_slot"],
        "Eval_Horizon_Slots": eval_horizon,
        "kW_Cap": KW_CAP,
        "EDD_Status": edd.status,
        "EDD_Cost_BDT": round(edd.energy_cost_bdt, 2) if edd.status != "infeasible" else np.nan,
        "EDD_Peak_Window_kWh": round(edd.peak_window_kwh, 2) if edd.status != "infeasible" else np.nan,
        "EDD_Late_Jobs": edd.late_jobs if edd.status != "infeasible" else np.nan,
        "EDD_Weighted_Tardiness": edd.total_weighted_tardiness if edd.status != "infeasible" else np.nan,
        "Blind_Status": blind.status,
        "Blind_All_Tardiness_Optimal": blind.all_tardiness_optimal,
        "Blind_Seeds_Not_Optimal": blind.n_not_proven_optimal,
        "Blind_Mean_Cost_BDT": round(blind.mean_energy_cost_bdt, 2) if blind.status != "infeasible" else np.nan,
        "Blind_Min_Cost_BDT": round(blind.min_energy_cost_bdt, 2) if blind.status != "infeasible" else np.nan,
        "Blind_Max_Cost_BDT": round(blind.max_energy_cost_bdt, 2) if blind.status != "infeasible" else np.nan,
        "Blind_Mean_Peak_Window_kWh": round(blind.mean_peak_window_kwh, 2) if blind.status != "infeasible" else np.nan,
        "Blind_Mean_Late_Jobs": round(blind.mean_late_jobs, 2) if blind.status != "infeasible" else np.nan,
        "Blind_Mean_Weighted_Tardiness": round(blind.mean_weighted_tardiness, 2) if blind.status != "infeasible" else np.nan,
        "PriceAware_Status": pa.status,
        "PriceAware_Proven_Optimal": pa.is_proven_optimal,
        "PriceAware_Cost_BDT": round(pa.energy_cost_bdt, 2) if pa.status != "infeasible" else np.nan,
        "PriceAware_Peak_Window_kWh": round(pa.peak_window_kwh, 2) if pa.status != "infeasible" else np.nan,
        "PriceAware_Peak_kW": round(pa.peak_kw, 2) if pa.status != "infeasible" else np.nan,
        "PriceAware_Late_Jobs": pa.late_jobs if pa.status != "infeasible" else np.nan,
        "PriceAware_Weighted_Tardiness": pa.total_weighted_tardiness if pa.status != "infeasible" else np.nan,
        "Savings_vs_Blind_BDT": round(sav_blind_bdt, 2) if not np.isnan(sav_blind_bdt) else np.nan,
        "Savings_vs_Blind_Pct": round(sav_blind_pct, 3) if not np.isnan(sav_blind_pct) else np.nan,
        "Savings_vs_EDD_BDT": round(sav_edd_bdt, 2) if not np.isnan(sav_edd_bdt) else np.nan,
        "Savings_vs_EDD_Pct": round(sav_edd_pct, 3) if not np.isnan(sav_edd_pct) else np.nan,
    }
    return row, n_valid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", type=int, choices=[60, 80], required=True)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--end-idx", type=int, default=30)
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    pct = args.level
    target_util, all_seeds = LEVEL_CONFIG[pct]
    seeds = all_seeds[args.start_idx : args.end_idx]
    tariff_path = str(ROOT / "config" / "tariff.json")
    out_dir = ROOT / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    tasks = [(pct, target_util, s, tariff_path) for s in seeds]
    print(f"Running {pct}% level [{args.start_idx}:{args.end_idx}] (seeds {seeds[0]}..{seeds[-1]}) det_time={DET_TIME_LIMIT}...")

    rows = []
    total_valid = 0
    with ProcessPoolExecutor(max_workers=2) as pool:
        for idx, (row, n_val) in enumerate(pool.map(_run_one, tasks), start=1):
            rows.append(row)
            total_valid += n_val
            if idx % 5 == 0 or idx == len(tasks):
                print(f"  Completed {idx}/{len(tasks)} ({time.perf_counter() - t0:.1f}s elapsed)")

    df = pd.DataFrame(rows)
    suffix = f"_{args.tag}" if args.tag else ""
    out_csv = out_dir / f"experiment_det10_{pct}pct{suffix}.csv"
    df.to_csv(out_csv, index=False)
    print(f"Validated {total_valid} schedules with 0 errors. Saved to {out_csv}")


if __name__ == "__main__":
    main()
