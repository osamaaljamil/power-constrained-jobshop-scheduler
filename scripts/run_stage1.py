"""Stage 1 single-instance runner (95 kW canonical case, determinism check, kW cap sweep, Excel & plot)."""

from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import generate_controlled_dataset, save_dataset_to_csv, load_dataset_from_csv, load_tariff
from src.costing import validate_schedule_independently
from src.solver import solve_edd, solve_cpsat, solve_cpsat_price_blind_multiseed, DEFAULT_BLIND_SEEDS
from src.export import build_comparison_dataframe, export_excel_workbook, plot_cap_sweep


def main() -> None:
    tariff = load_tariff(ROOT / "config" / "tariff.json")
    data_dir = ROOT / "data"
    out_dir = ROOT / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate and save canonical Stage 1 dataset (60% bottleneck util, fixed seed=42)
    machines, jobs, ops, meta = generate_controlled_dataset(seed=42, target_bottleneck_util=0.60)
    save_dataset_to_csv(data_dir, machines, jobs, ops)
    # Reload from CSV to guarantee CSV inputs are the single source of truth
    machines, jobs, ops = load_dataset_from_csv(data_dir)
    print(f"Canonical dataset saved to CSV. Bottleneck util = {meta['actual_bottleneck_util']*100:.2f}% "
          f"(M1={meta['M1_slots']}, M2={meta['M2_slots']}, M3={meta['M3_slots']}, last_due={meta['last_due_slot']})")

    # 2. Determinism check at 95 kW (run twice with fixed seed, num_workers=1, deterministic time limit)
    cap_primary = 95.0
    edd_95 = solve_edd(machines, jobs, ops, tariff, kw_cap=cap_primary)
    horizon_95 = edd_95.horizon_slots

    pa_run1 = solve_cpsat(
        machines, jobs, ops, tariff, kw_cap=cap_primary, horizon_slots=horizon_95,
        use_price=True, random_seed=42, num_workers=1, max_deterministic_time=5.0,
    )
    pa_run2 = solve_cpsat(
        machines, jobs, ops, tariff, kw_cap=cap_primary, horizon_slots=horizon_95,
        use_price=True, random_seed=42, num_workers=1, max_deterministic_time=5.0,
    )
    det_match = (
        pa_run1.status == pa_run2.status
        and pa_run1.energy_cost_bdt == pa_run2.energy_cost_bdt
        and pa_run1.total_weighted_tardiness == pa_run2.total_weighted_tardiness
        and pa_run1.peak_kw == pa_run2.peak_kw
        and pa_run1.scheduled_ops == pa_run2.scheduled_ops
    )
    assert det_match, "Determinism check FAILED at 95 kW!"
    print(f"[DETERMINISM CHECK PASSED at {cap_primary} kW] Run 1 == Run 2 identically: "
          f"status={pa_run1.status}, cost={pa_run1.energy_cost_bdt:.2f} BDT, "
          f"wt_tard={pa_run1.total_weighted_tardiness}, peak_kw={pa_run1.peak_kw:.2f}")

    # 3. 5-seed Price-Blind CP-SAT at 95 kW
    blind_95 = solve_cpsat_price_blind_multiseed(
        machines, jobs, ops, tariff, kw_cap=cap_primary, horizon_slots=horizon_95,
        seeds=DEFAULT_BLIND_SEEDS, num_workers=1, max_deterministic_time=5.0,
    )

    # Independent validation of every schedule
    for name, res in [("EDD", edd_95), ("Price-Aware", pa_run1)] + [
        (f"Price-Blind seed {s}", r) for s, r in zip(blind_95.seeds, blind_95.runs)
    ]:
        errs = validate_schedule_independently(machines, jobs, ops, res.scheduled_ops, cap_primary, horizon_95)
        assert not errs, f"Validation failed for {name}: {errs}"

    comp_df = build_comparison_dataframe(edd_95, blind_95, pa_run1)
    comp_csv = out_dir / "comparison_95kw.csv"
    comp_df.to_csv(comp_csv, index=False)
    print("\n=== 95 kW Single-Instance Comparison ===")
    print(comp_df.to_string(index=False))

    # 4. kW Cap Sweep (including an infeasible 65 kW test point)
    caps = [65.0, 75.0, 85.0, 95.0, 110.0, 135.0]
    sweep_rows = []
    for cap in caps:
        if cap == cap_primary:
            e_res, b_res, p_res = edd_95, blind_95, pa_run1
        else:
            e_res = solve_edd(machines, jobs, ops, tariff, kw_cap=cap)
            h_cap = e_res.horizon_slots if e_res.status != "infeasible" else 576
            b_res = solve_cpsat_price_blind_multiseed(
                machines, jobs, ops, tariff, kw_cap=cap, horizon_slots=h_cap,
                seeds=DEFAULT_BLIND_SEEDS, num_workers=1, max_deterministic_time=5.0,
            )
            p_res = solve_cpsat(
                machines, jobs, ops, tariff, kw_cap=cap, horizon_slots=h_cap,
                use_price=True, random_seed=42, num_workers=1, max_deterministic_time=5.0,
            )
            # Validate all feasible schedules
            if e_res.status != "infeasible":
                assert validate_schedule_independently(machines, jobs, ops, e_res.scheduled_ops, cap, h_cap) == []
            for r in b_res.runs:
                if r.status != "infeasible":
                    assert validate_schedule_independently(machines, jobs, ops, r.scheduled_ops, cap, h_cap) == []
            if p_res.status != "infeasible":
                assert validate_schedule_independently(machines, jobs, ops, p_res.scheduled_ops, cap, h_cap) == []

        sweep_rows.extend([
            {
                "kW_Cap": cap,
                "Method": "EDD",
                "Status": e_res.status,
                "Energy_Cost_BDT": round(e_res.energy_cost_bdt, 2) if e_res.status != "infeasible" else None,
                "Peak_Window_kWh": round(e_res.peak_window_kwh, 2) if e_res.status != "infeasible" else None,
                "Peak_kW": round(e_res.peak_kw, 2) if e_res.status != "infeasible" else None,
                "Late_Jobs": e_res.late_jobs if e_res.status != "infeasible" else None,
                "Weighted_Tardiness": e_res.total_weighted_tardiness if e_res.status != "infeasible" else None,
            },
            {
                "kW_Cap": cap,
                "Method": "CP-SAT Price-Blind (5-seed avg)",
                "Status": b_res.status,
                "Energy_Cost_BDT": round(b_res.mean_energy_cost_bdt, 2) if b_res.status != "infeasible" else None,
                "Peak_Window_kWh": round(b_res.mean_peak_window_kwh, 2) if b_res.status != "infeasible" else None,
                "Peak_kW": round(b_res.mean_peak_kw, 2) if b_res.status != "infeasible" else None,
                "Late_Jobs": round(b_res.mean_late_jobs, 2) if b_res.status != "infeasible" else None,
                "Weighted_Tardiness": round(b_res.mean_weighted_tardiness, 2) if b_res.status != "infeasible" else None,
            },
            {
                "kW_Cap": cap,
                "Method": "CP-SAT Price-Aware",
                "Status": p_res.status,
                "Energy_Cost_BDT": round(p_res.energy_cost_bdt, 2) if p_res.status != "infeasible" else None,
                "Peak_Window_kWh": round(p_res.peak_window_kwh, 2) if p_res.status != "infeasible" else None,
                "Peak_kW": round(p_res.peak_kw, 2) if p_res.status != "infeasible" else None,
                "Late_Jobs": p_res.late_jobs if p_res.status != "infeasible" else None,
                "Weighted_Tardiness": p_res.total_weighted_tardiness if p_res.status != "infeasible" else None,
            },
        ])

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(out_dir / "cap_sweep.csv", index=False)

    # 5. Export Excel workbook (using the exact same comp_df & sweep_df so CSV == Excel 100%)
    xlsx_path = out_dir / "stage1_schedule_95kw.xlsx"
    export_excel_workbook(
        output_path=xlsx_path,
        machines=machines,
        jobs=jobs,
        tariff=tariff,
        edd_res=edd_95,
        blind_multi=blind_95,
        price_res=pa_run1,
        comparison_df=comp_df,
        cap_sweep_df=sweep_df,
    )

    # Verify CSV and Excel Comparison sheet agree identically at 95 kW
    xl_comp = pd.read_excel(xlsx_path, sheet_name="Comparison")
    csv_comp = pd.read_csv(comp_csv)
    pd.testing.assert_frame_equal(xl_comp, csv_comp, check_dtype=False)
    print("\n[CSV == EXCEL VERIFICATION PASSED at 95 kW]")

    # 6. Plot cap sweep
    plot_cap_sweep(sweep_df, out_dir / "cap_sweep_plot.png")
    print(f"Saved Excel workbook to {xlsx_path} and plot to {out_dir / 'cap_sweep_plot.png'}")


if __name__ == "__main__":
    main()
