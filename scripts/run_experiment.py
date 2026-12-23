"""30-job-set experiment across 40%, 60%, and 80% bottleneck utilization levels at 95 kW cap."""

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
from src.export import plot_experiment_summary


# Pre-registered experimental design (fixed before inspecting savings):
LOAD_LEVELS = [
    (40, 0.40, list(range(1001, 1031))),
    (60, 0.60, list(range(2001, 2031))),
    (80, 0.80, list(range(3001, 3031))),
]
KW_CAP = 95.0
DUE_DATE_SLACK_FACTOR = 2.0
DET_TIME_LIMIT = 2.0  # deterministic time limit per single-worker CP-SAT solve


def _run_single_instance(args):
    pct, target_util, seed, tariff_path = args
    tariff = load_tariff(tariff_path)
    machines, jobs, ops, meta = generate_controlled_dataset(
        seed=seed,
        target_bottleneck_util=target_util,
        due_date_slack_factor=DUE_DATE_SLACK_FACTOR,
    )

    # 1. EDD baseline (establishes common evaluation horizon)
    edd = solve_edd(machines, jobs, ops, tariff, kw_cap=KW_CAP)
    eval_horizon = edd.horizon_slots if edd.status != "infeasible" else 576
    warm = edd.scheduled_ops if edd.status != "infeasible" else None

    # 2. Price-Blind CP-SAT averaged over 5 fixed solver seeds (each num_workers=1)
    blind = solve_cpsat_price_blind_multiseed(
        machines, jobs, ops, tariff, kw_cap=KW_CAP, horizon_slots=eval_horizon,
        seeds=DEFAULT_BLIND_SEEDS, num_workers=1, max_deterministic_time=DET_TIME_LIMIT,
        warm_start_ops=warm,
    )

    # 3. Price-Aware CP-SAT reusing Stage A from best tardiness seed (seed 101 -> deterministic)
    #    Note: pick seed 101 Stage A so Price-Aware is 100% deterministic with num_workers=1
    pa = solve_cpsat(
        machines, jobs, ops, tariff, kw_cap=KW_CAP, horizon_slots=eval_horizon,
        use_price=True, random_seed=DEFAULT_BLIND_SEEDS[0], num_workers=1,
        max_deterministic_time=DET_TIME_LIMIT, warm_start_ops=warm,
        stage_a_result=blind.runs[0],
    )

    # Independent validation of EVERY feasible schedule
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
    t_start = time.perf_counter()
    tariff_path = str(ROOT / "config" / "tariff.json")
    out_dir = ROOT / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for pct, target_util, seeds in LOAD_LEVELS:
        for seed in seeds:
            tasks.append((pct, target_util, seed, tariff_path))

    print(f"Running {len(tasks)} job sets (30 per level x 3 levels) at {KW_CAP} kW cap, "
          f"5-seed price-blind avg, num_workers=1 per solve, det_time={DET_TIME_LIMIT}...")

    raw_rows = []
    total_validated = 0
    with ProcessPoolExecutor(max_workers=2) as pool:
        for idx, (row, n_val) in enumerate(pool.map(_run_single_instance, tasks), start=1):
            raw_rows.append(row)
            total_validated += n_val
            if idx % 15 == 0 or idx == len(tasks):
                print(f"  Completed {idx}/{len(tasks)} job sets ({time.perf_counter() - t_start:.1f}s elapsed)")

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(out_dir / "experiment_raw_90runs.csv", index=False)

    summary_rows = []
    for pct, _, _ in LOAD_LEVELS:
        sub = raw_df[raw_df["Load_Level_Pct"] == pct]
        n_total = len(sub)
        n_infeas_pa = int((sub["PriceAware_Status"] == "infeasible").sum())
        n_infeas_blind = int((sub["Blind_Status"] == "infeasible").sum())
        n_infeas_edd = int((sub["EDD_Status"] == "infeasible").sum())

        feas = sub[sub["PriceAware_Status"] != "infeasible"]
        n_pa_not_opt = int((~feas["PriceAware_Proven_Optimal"]).sum())
        n_blind_not_opt = int((~sub[sub["Blind_Status"] != "infeasible"]["Blind_All_Tardiness_Optimal"]).sum())

        summary_rows.append(
            {
                "Load_Level_Pct": pct,
                "N_Runs": n_total,
                "Actual_BN_Util_Mean_Pct": round(float(sub["Actual_Bottleneck_Util_Pct"].mean()), 2),
                "N_Infeasible_PriceAware": n_infeas_pa,
                "N_Infeasible_Blind": n_infeas_blind,
                "N_Infeasible_EDD": n_infeas_edd,
                "N_PriceAware_Not_Proven_Optimal": n_pa_not_opt,
                "N_Blind_Not_All_Tardiness_Optimal": n_blind_not_opt,
                "Sav_vs_Blind_BDT_Mean": round(float(feas["Savings_vs_Blind_BDT"].mean()), 2),
                "Sav_vs_Blind_BDT_Min": round(float(feas["Savings_vs_Blind_BDT"].min()), 2),
                "Sav_vs_Blind_BDT_Max": round(float(feas["Savings_vs_Blind_BDT"].max()), 2),
                "Sav_vs_Blind_Pct_Mean": round(float(feas["Savings_vs_Blind_Pct"].mean()), 2),
                "Sav_vs_Blind_Pct_Min": round(float(feas["Savings_vs_Blind_Pct"].min()), 2),
                "Sav_vs_Blind_Pct_Max": round(float(feas["Savings_vs_Blind_Pct"].max()), 2),
                "Sav_vs_EDD_Pct_Mean": round(float(feas["Savings_vs_EDD_Pct"].mean()), 2),
                "PA_Late_Jobs_Mean": round(float(feas["PriceAware_Late_Jobs"].mean()), 2),
                "PA_Late_Jobs_Min": int(feas["PriceAware_Late_Jobs"].min()),
                "PA_Late_Jobs_Max": int(feas["PriceAware_Late_Jobs"].max()),
                "EDD_Late_Jobs_Mean": round(float(sub["EDD_Late_Jobs"].mean()), 2),
                "PA_Peak_Window_kWh_Mean": round(float(feas["PriceAware_Peak_Window_kWh"].mean()), 2),
                "PA_Peak_Window_kWh_Min": round(float(feas["PriceAware_Peak_Window_kWh"].min()), 2),
                "PA_Peak_Window_kWh_Max": round(float(feas["PriceAware_Peak_Window_kWh"].max()), 2),
                "Blind_Peak_Window_kWh_Mean": round(float(feas["Blind_Mean_Peak_Window_kWh"].mean()), 2),
                "EDD_Peak_Window_kWh_Mean": round(float(sub["EDD_Peak_Window_kWh"].mean()), 2),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "experiment_summary_by_level.csv", index=False)
    plot_experiment_summary(raw_df, out_dir / "experiment_summary_plot.png")

    print(f"\nAll {total_validated} feasible schedules independently validated with 0 errors.")
    print(f"Total experiment elapsed time: {time.perf_counter() - t_start:.1f}s\n")
    print("=== 30-Job-Set Experiment Summary (95 kW Cap) ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
