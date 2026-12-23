"""Stage 2 runner: real public DE-LU hourly spot CSV + optional measured peak-kW demand charge objective."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import generate_controlled_dataset, load_tariff
from src.costing import build_slot_tariff_arrays, compute_load_profile, validate_schedule_independently
from src.solver import solve_edd, solve_cpsat, solve_cpsat_price_blind_multiseed, DEFAULT_BLIND_SEEDS
from src.bound import cost_lower_bound
from src.solver import solve_asap
from src.export import slot_to_timestamp_label, _style_sheet


KW_CAP = 120.0
DET_TIME_LIMIT = 5.0


def _run_4way_instance(args):
    pct, util, seed, tariff_path, prorate = args
    tariff = load_tariff(tariff_path)
    tariff = replace(tariff, prorate_demand_charge=prorate)
    machines, jobs, ops, meta = generate_controlled_dataset(seed=seed, target_bottleneck_util=util)

    edd = solve_edd(machines, jobs, ops, tariff, kw_cap=KW_CAP)
    h = edd.horizon_slots
    warm = edd.scheduled_ops

    blind = solve_cpsat_price_blind_multiseed(
        machines, jobs, ops, tariff, kw_cap=KW_CAP, horizon_slots=h,
        seeds=DEFAULT_BLIND_SEEDS, num_workers=1, max_deterministic_time=DET_TIME_LIMIT,
        warm_start_ops=warm,
    )
    tou_only = solve_cpsat(
        machines, jobs, ops, tariff, kw_cap=KW_CAP, horizon_slots=h,
        use_price=True, optimize_peak_demand=False,
        random_seed=DEFAULT_BLIND_SEEDS[0], num_workers=1,
        max_deterministic_time=DET_TIME_LIMIT, stage_a_result=blind.runs[0],
    )
    tou_peak = solve_cpsat(
        machines, jobs, ops, tariff, kw_cap=KW_CAP, horizon_slots=h,
        use_price=True, optimize_peak_demand=True,
        random_seed=DEFAULT_BLIND_SEEDS[0], num_workers=1,
        max_deterministic_time=DET_TIME_LIMIT, stage_a_result=blind.runs[0],
    )

    asap = solve_asap(
        machines, jobs, ops, tariff, KW_CAP, h, blind.runs[0].total_weighted_tardiness,
        warm_start_ops=blind.runs[0].scheduled_ops, max_deterministic_time=DET_TIME_LIMIT,
    )
    bound = cost_lower_bound(
        machines, jobs, ops, tariff, KW_CAP, h, tou_peak.total_weighted_tardiness,
        hint=tou_peak.scheduled_ops,
    )
    assert bound.lower_bound <= tou_peak.total_bill_objective + 1e-6

    # Independent validation of every schedule
    n_val = 0
    for r in [edd, asap, tou_only, tou_peak] + blind.runs:
        assert validate_schedule_independently(machines, jobs, ops, r.scheduled_ops, KW_CAP, h) == []
        n_val += 1

    return {
        "Load_Level_Pct": pct,
        "Seed": seed,
        "Prorated_Demand": prorate,
        "Horizon_Slots": h,
        "EDD_Energy_EUR": round(edd.energy_cost_bdt, 2),
        "EDD_Peak_kW": round(edd.peak_kw, 2),
        "EDD_Bill_Obj_EUR": round(edd.total_bill_objective, 2),
        "EDD_Month_DC_EUR": round(edd.monthly_demand_charge_bdt, 2),
        "EDD_Late_Jobs": edd.late_jobs,
        "Blind_Status": blind.status,
        "Blind_Energy_EUR": round(blind.mean_energy_cost_bdt, 2),
        "Blind_Peak_kW": round(blind.mean_peak_kw, 2),
        "Blind_Bill_Obj_EUR": round(blind.mean_total_bill_objective, 2),
        "Blind_Month_DC_EUR": round(blind.mean_monthly_demand_charge, 2),
        "TOU_Only_Status": tou_only.status,
        "TOU_Only_Opt": tou_only.is_proven_optimal,
        "TOU_Only_Energy_EUR": round(tou_only.energy_cost_bdt, 2),
        "TOU_Only_Peak_kW": round(tou_only.peak_kw, 2),
        "TOU_Only_Bill_Obj_EUR": round(tou_only.total_bill_objective, 2),
        "TOU_Only_Month_DC_EUR": round(tou_only.monthly_demand_charge_bdt, 2),
        "TOU_Peak_Status": tou_peak.status,
        "TOU_Peak_Opt": tou_peak.is_proven_optimal,
        "TOU_Peak_Energy_EUR": round(tou_peak.energy_cost_bdt, 2),
        "TOU_Peak_Peak_kW": round(tou_peak.peak_kw, 2),
        "TOU_Peak_Bill_Obj_EUR": round(tou_peak.total_bill_objective, 2),
        "TOU_Peak_Month_DC_EUR": round(tou_peak.monthly_demand_charge_bdt, 2),
        "TOU_Peak_Late_Jobs": tou_peak.late_jobs,
        "Energy_Sav_TOU_vs_Blind_Pct": round((blind.mean_energy_cost_bdt - tou_only.energy_cost_bdt) / blind.mean_energy_cost_bdt * 100.0, 2),
        "Bill_Sav_TOUPeak_vs_Blind_Pct": round((blind.mean_total_bill_objective - tou_peak.total_bill_objective) / blind.mean_total_bill_objective * 100.0, 2),
        "Peak_kW_Cut_vs_Blind": round(blind.mean_peak_kw - tou_peak.peak_kw, 2),
        "Month_DC_Sav_EUR": round(blind.mean_monthly_demand_charge - tou_peak.monthly_demand_charge_bdt, 2),
        "ASAP_Bill_Obj_EUR": round(asap.total_bill_objective, 2),
        "ASAP_Peak_kW": round(asap.peak_kw, 2),
        "Bill_Sav_vs_ASAP_Pct": round((asap.total_bill_objective - tou_peak.total_bill_objective) / asap.total_bill_objective * 100.0, 2),
        "Lower_Bound_EUR": round(bound.lower_bound, 2),
        "Gap_Pct": round(bound.gap_pct(tou_peak.total_bill_objective), 2),
    }, n_val


def export_canonical_stage2_excel_and_plot(tariff_path: Path, out_dir: Path) -> pd.DataFrame:
    tariff_prorated = load_tariff(tariff_path)
    tariff_ratchet = replace(tariff_prorated, prorate_demand_charge=False)
    machines, jobs, ops, meta = generate_controlled_dataset(seed=42, target_bottleneck_util=0.60)

    edd = solve_edd(machines, jobs, ops, tariff_prorated, kw_cap=KW_CAP)
    h = edd.horizon_slots
    blind = solve_cpsat_price_blind_multiseed(
        machines, jobs, ops, tariff_prorated, kw_cap=KW_CAP, horizon_slots=h,
        seeds=DEFAULT_BLIND_SEEDS, num_workers=1, max_deterministic_time=DET_TIME_LIMIT,
        warm_start_ops=edd.scheduled_ops,
    )
    tou_only = solve_cpsat(
        machines, jobs, ops, tariff_prorated, kw_cap=KW_CAP, horizon_slots=h,
        use_price=True, optimize_peak_demand=False,
        random_seed=DEFAULT_BLIND_SEEDS[0], num_workers=1,
        max_deterministic_time=DET_TIME_LIMIT, stage_a_result=blind.runs[0],
    )
    tou_peak_pro = solve_cpsat(
        machines, jobs, ops, tariff_prorated, kw_cap=KW_CAP, horizon_slots=h,
        use_price=True, optimize_peak_demand=True,
        random_seed=DEFAULT_BLIND_SEEDS[0], num_workers=1,
        max_deterministic_time=DET_TIME_LIMIT, stage_a_result=blind.runs[0],
    )
    tou_peak_ratchet = solve_cpsat(
        machines, jobs, ops, tariff_ratchet, kw_cap=KW_CAP, horizon_slots=h,
        use_price=True, optimize_peak_demand=True,
        random_seed=DEFAULT_BLIND_SEEDS[0], num_workers=1,
        max_deterministic_time=DET_TIME_LIMIT, stage_a_result=blind.runs[0],
    )

    for r in [edd, tou_only, tou_peak_pro, tou_peak_ratchet] + blind.runs:
        assert validate_schedule_independently(machines, jobs, ops, r.scheduled_ops, KW_CAP, h) == []

    comp_rows = [
        {
            "Method": "EDD",
            "Status": edd.status,
            "Energy_Cost_EUR": round(edd.energy_cost_bdt, 2),
            "Peak_kW": round(edd.peak_kw, 2),
            "Demand_Charge_3d_Prorated_EUR": round(edd.prorated_demand_charge, 2),
            "Total_3d_Bill_EUR": round(edd.energy_cost_bdt + edd.prorated_demand_charge, 2),
            "Demand_Charge_Full_Month_EUR": round(edd.monthly_demand_charge_bdt, 2),
            "Late_Jobs": edd.late_jobs,
            "Weighted_Tardiness": edd.total_weighted_tardiness,
        },
        {
            "Method": "CP-SAT Price-Blind (5-seed avg)",
            "Status": blind.status,
            "Energy_Cost_EUR": round(blind.mean_energy_cost_bdt, 2),
            "Peak_kW": round(blind.mean_peak_kw, 2),
            "Demand_Charge_3d_Prorated_EUR": round(blind.mean_prorated_demand_charge, 2),
            "Total_3d_Bill_EUR": round(blind.mean_energy_cost_bdt + blind.mean_prorated_demand_charge, 2),
            "Demand_Charge_Full_Month_EUR": round(blind.mean_monthly_demand_charge, 2),
            "Late_Jobs": round(blind.mean_late_jobs, 2),
            "Weighted_Tardiness": round(blind.mean_weighted_tardiness, 2),
        },
        {
            "Method": "CP-SAT TOU-Only (Real DE-LU Hourly)",
            "Status": tou_only.status,
            "Energy_Cost_EUR": round(tou_only.energy_cost_bdt, 2),
            "Peak_kW": round(tou_only.peak_kw, 2),
            "Demand_Charge_3d_Prorated_EUR": round(tou_only.prorated_demand_charge, 2),
            "Total_3d_Bill_EUR": round(tou_only.energy_cost_bdt + tou_only.prorated_demand_charge, 2),
            "Demand_Charge_Full_Month_EUR": round(tou_only.monthly_demand_charge_bdt, 2),
            "Late_Jobs": tou_only.late_jobs,
            "Weighted_Tardiness": tou_only.total_weighted_tardiness,
        },
        {
            "Method": "CP-SAT TOU + Peak Demand (3d Prorated)",
            "Status": tou_peak_pro.status,
            "Energy_Cost_EUR": round(tou_peak_pro.energy_cost_bdt, 2),
            "Peak_kW": round(tou_peak_pro.peak_kw, 2),
            "Demand_Charge_3d_Prorated_EUR": round(tou_peak_pro.prorated_demand_charge, 2),
            "Total_3d_Bill_EUR": round(tou_peak_pro.energy_cost_bdt + tou_peak_pro.prorated_demand_charge, 2),
            "Demand_Charge_Full_Month_EUR": round(tou_peak_pro.monthly_demand_charge_bdt, 2),
            "Late_Jobs": tou_peak_pro.late_jobs,
            "Weighted_Tardiness": tou_peak_pro.total_weighted_tardiness,
        },
        {
            "Method": "CP-SAT TOU + Peak Demand (Full-Month Ratchet)",
            "Status": tou_peak_ratchet.status,
            "Energy_Cost_EUR": round(tou_peak_ratchet.energy_cost_bdt, 2),
            "Peak_kW": round(tou_peak_ratchet.peak_kw, 2),
            "Demand_Charge_3d_Prorated_EUR": round(tou_peak_ratchet.prorated_demand_charge, 2),
            "Total_3d_Bill_EUR": round(tou_peak_ratchet.energy_cost_bdt + tou_peak_ratchet.prorated_demand_charge, 2),
            "Demand_Charge_Full_Month_EUR": round(tou_peak_ratchet.monthly_demand_charge_bdt, 2),
            "Late_Jobs": tou_peak_ratchet.late_jobs,
            "Weighted_Tardiness": tou_peak_ratchet.total_weighted_tardiness,
        },
    ]
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "stage2_canonical_comparison.csv", index=False)

    # Load profile & Excel export
    rates, _ = build_slot_tariff_arrays(tariff_prorated, h)
    p_blind = compute_load_profile(machines, blind.representative.scheduled_ops, h)["total_kw"]
    p_tou = compute_load_profile(machines, tou_only.scheduled_ops, h)["total_kw"]
    p_peak = compute_load_profile(machines, tou_peak_ratchet.scheduled_ops, h)["total_kw"]

    load_df = pd.DataFrame({
        "Slot": np.arange(h),
        "Timestamp": [slot_to_timestamp_label(t, 15) for t in range(h)],
        "DE_LU_Spot_EUR_per_MWh": np.round(rates * 1000.0, 2),
        "DE_LU_Spot_EUR_per_kWh": np.round(rates, 6),
        "PriceBlind_Rep_kW": np.round(p_blind, 2),
        "TOU_Only_kW": np.round(p_tou, 2),
        "TOU_Plus_Peak_Ratchet_kW": np.round(p_peak, 2),
    })

    job_map = {j.job_id: j for j in jobs}
    m_map = {m.machine_id: m for m in machines}
    sched_rows = []
    for label, res in [
        ("CP-SAT TOU-Only", tou_only),
        ("CP-SAT TOU+Peak (3d Prorated)", tou_peak_pro),
        ("CP-SAT TOU+Peak (Full-Month Ratchet)", tou_peak_ratchet),
    ]:
        for op in sorted(res.scheduled_ops, key=lambda x: (x.start_slot, x.machine_id)):
            j = job_map[op.job_id]
            sched_rows.append({
                "Method": label,
                "Job_ID": op.job_id,
                "Part_Name": j.part_name,
                "Op_Index": op.op_index,
                "Machine": m_map[op.machine_id].name,
                "Start_Slot": op.start_slot,
                "End_Slot": op.end_slot,
                "Start_Time": slot_to_timestamp_label(op.start_slot, 15),
                "End_Time": slot_to_timestamp_label(op.end_slot, 15),
                "Due_Slot": j.due_slot,
            })
    sched_df = pd.DataFrame(sched_rows)

    xlsx_path = out_dir / "stage2_eu_delu_results.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        comp_df.to_excel(writer, sheet_name="Comparison", index=False)
        sched_df.to_excel(writer, sheet_name="Schedule", index=False)
        load_df.to_excel(writer, sheet_name="Load_Profile_15min", index=False)
        for name in writer.sheets:
            _style_sheet(writer.sheets[name])

    # Plot: Real DE-LU hourly price + 15-min load profiles (TOU-Only vs TOU+Peak Ratchet vs Blind)
    hours_x = np.arange(h) * 0.25
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.4), dpi=150, sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})

    ax1.step(hours_x, rates * 1000.0, where="post", color="#D95F02", linewidth=1.8, label="DE-LU Day-Ahead Spot (EUR/MWh)")
    ax1.fill_between(hours_x, rates * 1000.0, step="post", color="#D95F02", alpha=0.14)
    ax1.set_ylabel("Spot Price (EUR/MWh)")
    ax1.set_title("Real Public ENTSO-E / SMARD.de DE-LU Hourly Prices (Dec 14–16, 2026) vs. Cell Load Profile", fontsize=11, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.5)

    ax2.step(hours_x, p_blind, where="post", color="#7570B3", alpha=0.55, linewidth=1.2, label=f"Price-Blind Rep (Peak {np.max(p_blind):.0f} kW)")
    ax2.step(hours_x, p_tou, where="post", color="#1F78B4", alpha=0.75, linewidth=1.4, label=f"TOU-Only (Peak {np.max(p_tou):.0f} kW)")
    ax2.step(hours_x, p_peak, where="post", color="#1B9E77", linewidth=1.8, label=f"TOU + Peak Demand Ratchet (Peak {np.max(p_peak):.0f} kW)")
    ax2.axhline(KW_CAP, color="red", linestyle="--", linewidth=1.0, alpha=0.7, label=f"Hard Cap ({KW_CAP:.0f} kW)")
    ax2.set_xlabel("Time (Hours from Start of Day 1)")
    ax2.set_ylabel("Plant Power (kW)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5, ncol=2)

    plt.tight_layout()
    plt.savefig(out_dir / "stage2_load_and_price_plot.png", bbox_inches="tight")
    plt.close(fig)
    return comp_df


def main() -> None:
    t0 = time.perf_counter()
    tariff_path = ROOT / "config" / "tariff_eu_delu.json"
    out_dir = ROOT / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Stage 2 Canonical 60% Instance (Seed 42, 120 kW Cap, Real DE-LU Hourly CSV) ===")
    comp_df = export_canonical_stage2_excel_and_plot(tariff_path, out_dir)
    print(comp_df.to_string(index=False))

    # 10-job-set multi-instance benchmark across 40% & 60% load (prorated demand charge, 120 kW cap)
    tasks = []
    for pct, util, seeds in [(40, 0.40, list(range(1001, 1011))), (60, 0.60, list(range(2001, 2011)))]:
        for s in seeds:
            tasks.append((pct, util, s, str(tariff_path), True))  # prorated: same 3-day basis as energy

    print(f"\nRunning 20-set Stage 2 benchmark (10 sets x 40% & 60% load, 120 kW cap, prorated demand, det_time={DET_TIME_LIMIT})...")
    rows = []
    total_val = 0
    with ProcessPoolExecutor(max_workers=2) as pool:
        for idx, (row, n_val) in enumerate(pool.map(_run_4way_instance, tasks), start=1):
            rows.append(row)
            total_val += n_val
            if idx % 5 == 0 or idx == len(tasks):
                print(f"  Completed {idx}/{len(tasks)} ({time.perf_counter() - t0:.1f}s elapsed)")

    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(out_dir / "stage2_benchmark_20runs.csv", index=False)

    summary_rows = []
    for pct in [40, 60]:
        sub = raw_df[raw_df["Load_Level_Pct"] == pct]
        summary_rows.append({
            "Load_Level_Pct": pct,
            "N_Runs": len(sub),
            "TOU_Peak_Proven_Opt": int(sub["TOU_Peak_Opt"].sum()),
            "Energy_Sav_TOU_vs_Blind_Mean_Pct": round(float(sub["Energy_Sav_TOU_vs_Blind_Pct"].mean()), 2),
            "Energy_Sav_TOU_vs_Blind_Max_Pct": round(float(sub["Energy_Sav_TOU_vs_Blind_Pct"].max()), 2),
            "Peak_kW_Blind_Mean": round(float(sub["Blind_Peak_kW"].mean()), 2),
            "Peak_kW_TOU_Only_Mean": round(float(sub["TOU_Only_Peak_kW"].mean()), 2),
            "Peak_kW_TOUPeak_Mean": round(float(sub["TOU_Peak_Peak_kW"].mean()), 2),
            "Peak_kW_Shaved_Mean": round(float(sub["Peak_kW_Cut_vs_Blind"].mean()), 2),
            "Month_DC_Sav_Mean_EUR": round(float(sub["Month_DC_Sav_EUR"].mean()), 2),
            "Total_Bill_Sav_Mean_Pct": round(float(sub["Bill_Sav_TOUPeak_vs_Blind_Pct"].mean()), 2),
            "Total_Bill_Sav_Min_Pct": round(float(sub["Bill_Sav_TOUPeak_vs_Blind_Pct"].min()), 2),
            "Total_Bill_Sav_Max_Pct": round(float(sub["Bill_Sav_TOUPeak_vs_Blind_Pct"].max()), 2),
            "Bill_Sav_vs_ASAP_Mean_Pct": round(float(sub["Bill_Sav_vs_ASAP_Pct"].mean()), 2),
            "Bill_Sav_vs_ASAP_Min_Pct": round(float(sub["Bill_Sav_vs_ASAP_Pct"].min()), 2),
            "Bill_Sav_vs_ASAP_Max_Pct": round(float(sub["Bill_Sav_vs_ASAP_Pct"].max()), 2),
            "Gap_Mean_Pct": round(float(sub["Gap_Pct"].mean()), 2),
            "Gap_Max_Pct": round(float(sub["Gap_Pct"].max()), 2),
        })
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(out_dir / "stage2_benchmark_summary.csv", index=False)
    print(f"\nValidated all {total_val} Stage 2 schedules with 0 errors.")
    print("\n=== Stage 2 Multi-Instance Summary (DE-LU Hourly CSV + Prorated Peak Demand, 120 kW Cap) ===")
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    main()
