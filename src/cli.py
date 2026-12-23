"""Unified CLI for the Power-Constrained Job-Shop Scheduler (Stage 1 & Stage 2)."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import urllib.request
import pandas as pd

from .data import with_sensitivity_overrides, generate_controlled_dataset, load_dataset_from_csv, load_tariff, save_dataset_to_csv
from .bound import cost_lower_bound
from .costing import monthly_demand_charge_at_pf, validate_schedule_independently
from .solver import (
    DEFAULT_BLIND_SEEDS,
    solve_cpsat,
    solve_cpsat_price_blind_multiseed,
    solve_edd,
)
from .export import build_comparison_dataframe, export_excel_workbook, plot_cap_sweep, plot_gantt_comparison, plot_sensitivity_sweep


def cmd_run(args: argparse.Namespace) -> int:
    tariff = load_tariff(args.tariff)
    if args.full_month_ratchet:
        tariff = replace(tariff, demand_charge_mode="measured_peak", prorate_demand_charge=False)
    elif args.measured_peak:
        tariff = replace(tariff, demand_charge_mode="measured_peak")

    if args.data_dir:
        machines, jobs, ops = load_dataset_from_csv(args.data_dir)
        util_label = "custom CSV"
    else:
        machines, jobs, ops, meta = generate_controlled_dataset(
            seed=args.seed,
            target_bottleneck_util=args.load / 100.0,
        )
        util_label = f"{meta['actual_bottleneck_util'] * 100:.2f}% bottleneck util (seed={args.seed})"
        if args.save_inputs:
            save_dataset_to_csv(Path(args.out_dir) / "inputs", machines, jobs, ops)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    edd = solve_edd(machines, jobs, ops, tariff, kw_cap=args.cap)
    horizon = edd.horizon_slots if edd.status != "infeasible" else 576
    warm = edd.scheduled_ops if edd.status != "infeasible" else None

    blind = solve_cpsat_price_blind_multiseed(
        machines, jobs, ops, tariff, kw_cap=args.cap, horizon_slots=horizon,
        seeds=DEFAULT_BLIND_SEEDS, num_workers=1, max_deterministic_time=args.det_time,
        warm_start_ops=warm,
    )

    pa = solve_cpsat(
        machines, jobs, ops, tariff, kw_cap=args.cap, horizon_slots=horizon,
        use_price=True,
        optimize_peak_demand=(tariff.demand_charge_mode == "measured_peak"),
        random_seed=args.seed, num_workers=1, max_deterministic_time=args.det_time,
        warm_start_ops=warm,
    )

    if args.verify_determinism:
        pa2 = solve_cpsat(
            machines, jobs, ops, tariff, kw_cap=args.cap, horizon_slots=horizon,
            use_price=True,
            optimize_peak_demand=(tariff.demand_charge_mode == "measured_peak"),
            random_seed=args.seed, num_workers=1, max_deterministic_time=args.det_time,
            warm_start_ops=warm,
        )
        assert pa.status == pa2.status and pa.scheduled_ops == pa2.scheduled_ops and pa.energy_cost_bdt == pa2.energy_cost_bdt, (
            "Determinism verification failed!"
        )
        print(f"[OK] Determinism verified bit-for-bit at {args.cap} kW (num_workers=1, det_time={args.det_time})")

    # Independent constraint validation
    for label, res in [("EDD", edd), ("Price-Aware", pa)] + [
        (f"Blind-{s}", r) for s, r in zip(blind.seeds, blind.runs)
    ]:
        if res.status != "infeasible":
            errs = validate_schedule_independently(machines, jobs, ops, res.scheduled_ops, args.cap, horizon)
            assert not errs, f"Independent validation failed for {label}: {errs}"

    comp_df = build_comparison_dataframe(edd, blind, pa, tariff=tariff)
    comp_csv = out_dir / f"comparison_{int(args.cap)}kw.csv"
    comp_df.to_csv(comp_csv, index=False)

    if edd.status != "infeasible" and pa.status != "infeasible" and blind.status != "infeasible":
        xlsx_path = out_dir / f"schedule_{int(args.cap)}kw.xlsx"
        gantt_path = out_dir / f"gantt_{int(args.cap)}kw.png"
        export_excel_workbook(xlsx_path, machines, jobs, tariff, edd, blind, pa, comp_df)
        plot_gantt_comparison(machines, jobs, tariff, blind, pa, gantt_path)
        print(f"[OK] Saved {comp_csv}, {xlsx_path}, and {gantt_path}")
    else:
        print(f"[OK] Saved {comp_csv} (at least one method infeasible at {args.cap} kW)")

    print(f"\nDataset: {util_label} | Tariff: {tariff.currency} ({tariff.demand_charge_mode}, PF={tariff.power_factor:.2f}) | Cap: {args.cap} kW")
    if tariff.demand_charge_mode == "sanctioned_fixed":
        dc_cfg = monthly_demand_charge_at_pf(tariff, 0.0, tariff.power_factor)
        print(f"Monthly Sanctioned Demand Charge: {dc_cfg:,.2f} {tariff.currency}/mo")
    print(comp_df.to_string(index=False))
    print("\nPrice-Blind CP-SAT Per-Seed Breakdown:")
    for s, r in zip(blind.seeds, blind.runs):
        if r.status == "infeasible":
            print(f"  seed={s}: status=infeasible")
        else:
            print(
                f"  seed={s}: status={r.status}, energy_cost={r.energy_cost_bdt:.2f} {tariff.currency}, "
                f"peak_kw={r.peak_kw:.2f} kW, wt_tard={r.total_weighted_tardiness}"
            )
    if args.bound and pa.status != "infeasible":
        bound = cost_lower_bound(
            machines, jobs, ops, tariff, args.cap, horizon, pa.total_weighted_tardiness, hint=pa.scheduled_ops
        )
        print(
            f"\nPrice-Aware cost {pa.total_bill_objective:,.2f} {tariff.currency} | proven lower bound "
            f"{bound.lower_bound:,.2f} | at most {bound.gap_pct(pa.total_bill_objective):.2f}% above optimal "
            f"(for weighted tardiness <= {pa.total_weighted_tardiness})"
        )
    return 0


def _run_sensitivity_sweeps(args: argparse.Namespace, base_tariff, machines, jobs, ops, out_dir: Path) -> int:
    cap = float(args.cap)
    curr = base_tariff.currency
    dc_suffix = "Measured" if base_tariff.demand_charge_mode == "measured_peak" else "Fixed"
    energy_col = f"Energy_Cost_{curr}"
    eff_dc_col = f"Effective_Demand_Charge_{curr}_{dc_suffix}"
    monthly_dc_col = f"Monthly_Demand_Charge_{curr}_{dc_suffix}"
    bill_col = f"Total_Bill_{curr}"
    e_sav_col = f"Energy_Savings_vs_Blind_{curr}"
    b_sav_col = f"Total_Bill_Savings_vs_Blind_{curr}"

    sweep_plan = []
    if args.demand_charges:
        for dc in args.demand_charges:
            sweep_plan.append(("demand_charge", float(dc), with_sensitivity_overrides(base_tariff, demand_charge_per_kw_month=float(dc))))
    if args.spread_multipliers:
        for sp in args.spread_multipliers:
            sweep_plan.append(("tariff_spread", float(sp), with_sensitivity_overrides(base_tariff, spread_multiplier=float(sp))))

    rows = []
    for stype, pval, t_cfg in sweep_plan:
        edd = solve_edd(machines, jobs, ops, t_cfg, kw_cap=cap)
        h = edd.horizon_slots if edd.status != "infeasible" else 576
        warm = edd.scheduled_ops if edd.status != "infeasible" else None

        blind = solve_cpsat_price_blind_multiseed(
            machines, jobs, ops, t_cfg, kw_cap=cap, horizon_slots=h,
            seeds=DEFAULT_BLIND_SEEDS, num_workers=1, max_deterministic_time=args.det_time,
            warm_start_ops=warm,
        )
        pa = solve_cpsat(
            machines, jobs, ops, t_cfg, kw_cap=cap, horizon_slots=h,
            use_price=True, random_seed=args.seed, num_workers=1, max_deterministic_time=args.det_time,
            warm_start_ops=warm,
        )

        for r in [edd, pa] + blind.runs:
            if r.status != "infeasible":
                errs = validate_schedule_independently(machines, jobs, ops, r.scheduled_ops, cap, h)
                assert not errs, f"Independent validation failed during {stype}={pval}: {errs}"

        blind_ok = blind.status != "infeasible"
        blind_e = blind.mean_energy_cost_bdt if blind_ok else None
        blind_b = blind.mean_total_bill_objective if blind_ok else None

        def _make_row(method_name, status, infeas_cnt, e_cost, eff_dc, mon_dc, tot_bill, peak_kw, late_jobs, wt):
            if status == "infeasible" or not blind_ok or method_name == "CP-SAT Price-Blind (5-seed avg)":
                e_sav = None
                e_sav_pct = None
                b_sav = None
                b_sav_pct = None
            else:
                e_sav = round(blind_e - e_cost, 2)
                e_sav_pct = round((blind_e - e_cost) / blind_e * 100.0, 2) if blind_e > 0 else 0.0
                b_sav = round(blind_b - tot_bill, 2)
                b_sav_pct = round((blind_b - tot_bill) / blind_b * 100.0, 2) if blind_b > 0 else 0.0
            return {
                "Sweep_Type": stype,
                "Param_Value": pval,
                "kW_Cap": cap,
                "Demand_Charge_Rate": t_cfg.demand_charge_per_kw_month,
                "Spread_Multiplier": t_cfg.spread_multiplier,
                "Demand_Charge_Mode": t_cfg.demand_charge_mode,
                "Method": method_name,
                "Status": status,
                "Infeasible_Count": infeas_cnt,
                energy_col: round(e_cost, 2) if e_cost is not None else None,
                eff_dc_col: round(eff_dc, 2) if eff_dc is not None else None,
                monthly_dc_col: round(mon_dc, 2) if mon_dc is not None else None,
                bill_col: round(tot_bill, 2) if tot_bill is not None else None,
                e_sav_col: e_sav,
                "Energy_Savings_vs_Blind_Pct": e_sav_pct,
                b_sav_col: b_sav,
                "Total_Bill_Savings_vs_Blind_Pct": b_sav_pct,
                "Peak_kW": round(peak_kw, 2) if peak_kw is not None else None,
                "Late_Jobs": round(late_jobs, 2) if late_jobs is not None else None,
                "Weighted_Tardiness": round(wt, 2) if wt is not None else None,
            }

        rows.append(_make_row(
            "EDD",
            edd.status,
            1 if edd.status == "infeasible" else 0,
            edd.energy_cost_bdt if edd.status != "infeasible" else None,
            edd.prorated_demand_charge if edd.status != "infeasible" else None,
            edd.monthly_demand_charge_bdt if edd.status != "infeasible" else None,
            edd.total_bill_objective if edd.status != "infeasible" else None,
            edd.peak_kw if edd.status != "infeasible" else None,
            edd.late_jobs if edd.status != "infeasible" else None,
            edd.total_weighted_tardiness if edd.status != "infeasible" else None,
        ))
        rows.append(_make_row(
            "CP-SAT Price-Blind (5-seed avg)",
            blind.status,
            blind.n_infeasible,
            blind.mean_energy_cost_bdt if blind_ok else None,
            blind.mean_prorated_demand_charge if blind_ok else None,
            blind.mean_monthly_demand_charge if blind_ok else None,
            blind.mean_total_bill_objective if blind_ok else None,
            blind.mean_peak_kw if blind_ok else None,
            blind.mean_late_jobs if blind_ok else None,
            blind.mean_weighted_tardiness if blind_ok else None,
        ))
        rows.append(_make_row(
            "CP-SAT Price-Aware",
            pa.status,
            1 if pa.status == "infeasible" else 0,
            pa.energy_cost_bdt if pa.status != "infeasible" else None,
            pa.prorated_demand_charge if pa.status != "infeasible" else None,
            pa.monthly_demand_charge_bdt if pa.status != "infeasible" else None,
            pa.total_bill_objective if pa.status != "infeasible" else None,
            pa.peak_kw if pa.status != "infeasible" else None,
            pa.late_jobs if pa.status != "infeasible" else None,
            pa.total_weighted_tardiness if pa.status != "infeasible" else None,
        ))

    df = pd.DataFrame(rows)
    csv_path = out_dir / "sensitivity_sweep.csv"
    plot_path = out_dir / "sensitivity_sweep_plot.png"
    df.to_csv(csv_path, index=False)
    plot_sensitivity_sweep(df, plot_path, currency=curr)
    print(f"[OK] Saved {csv_path} and {plot_path}")
    print(f"Total infeasible runs recorded: {int(df['Infeasible_Count'].sum())}")
    print(df.to_string(index=False))
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    tariff = load_tariff(args.tariff)
    machines, jobs, ops, _ = generate_controlled_dataset(seed=args.seed, target_bottleneck_util=args.load / 100.0)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if getattr(args, "demand_charges", None) or getattr(args, "spread_multipliers", None):
        return _run_sensitivity_sweeps(args, tariff, machines, jobs, ops, out_dir)

    energy_col = f"Energy_Cost_{tariff.currency}"
    rows = []
    for cap in args.caps:
        edd = solve_edd(machines, jobs, ops, tariff, kw_cap=cap)
        h = edd.horizon_slots if edd.status != "infeasible" else 576
        warm = edd.scheduled_ops if edd.status != "infeasible" else None
        blind = solve_cpsat_price_blind_multiseed(
            machines, jobs, ops, tariff, kw_cap=cap, horizon_slots=h,
            seeds=DEFAULT_BLIND_SEEDS, num_workers=1, max_deterministic_time=args.det_time,
            warm_start_ops=warm,
        )
        pa = solve_cpsat(
            machines, jobs, ops, tariff, kw_cap=cap, horizon_slots=h,
            use_price=True, random_seed=args.seed, num_workers=1, max_deterministic_time=args.det_time,
            warm_start_ops=warm,
        )
        for r in [edd, pa] + blind.runs:
            if r.status != "infeasible":
                assert validate_schedule_independently(machines, jobs, ops, r.scheduled_ops, cap, h) == []

        rows.extend([
            {
                "kW_Cap": cap,
                "Method": "EDD",
                "Status": edd.status,
                energy_col: round(edd.energy_cost_bdt, 2) if edd.status != "infeasible" else None,
                "Peak_kW": round(edd.peak_kw, 2) if edd.status != "infeasible" else None,
                "Late_Jobs": edd.late_jobs if edd.status != "infeasible" else None,
                "Weighted_Tardiness": edd.total_weighted_tardiness if edd.status != "infeasible" else None,
            },
            {
                "kW_Cap": cap,
                "Method": "CP-SAT Price-Blind (5-seed avg)",
                "Status": blind.status,
                energy_col: round(blind.mean_energy_cost_bdt, 2) if blind.status != "infeasible" else None,
                "Peak_kW": round(blind.mean_peak_kw, 2) if blind.status != "infeasible" else None,
                "Late_Jobs": round(blind.mean_late_jobs, 2) if blind.status != "infeasible" else None,
                "Weighted_Tardiness": round(blind.mean_weighted_tardiness, 2) if blind.status != "infeasible" else None,
            },
            {
                "kW_Cap": cap,
                "Method": "CP-SAT Price-Aware",
                "Status": pa.status,
                energy_col: round(pa.energy_cost_bdt, 2) if pa.status != "infeasible" else None,
                "Peak_kW": round(pa.peak_kw, 2) if pa.status != "infeasible" else None,
                "Late_Jobs": pa.late_jobs if pa.status != "infeasible" else None,
                "Weighted_Tardiness": pa.total_weighted_tardiness if pa.status != "infeasible" else None,
            },
        ])

    df = pd.DataFrame(rows)
    csv_path = out_dir / "cap_sweep.csv"
    plot_path = out_dir / "cap_sweep_plot.png"
    df.to_csv(csv_path, index=False)
    plot_cap_sweep(df, plot_path, currency=tariff.currency)
    print(f"[OK] Saved {csv_path} and {plot_path}")
    print(df.to_string(index=False))
    return 0


def cmd_fetch_tariff(args: argparse.Namespace) -> int:
    url = f"https://api.energy-charts.info/price?bzn={args.bzn}&start={args.start}&end={args.end}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "power-constrained-jobshop-scheduler/0.2"
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    ts = data["unix_seconds"]
    pr = data["price"]
    df = pd.DataFrame({
        "timestamp_utc": [datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") for t in ts],
        "price_eur_per_mwh": pr,
        "price_eur_per_kwh": [round(p / 1000.0, 6) for p in pr],
    })

    if args.hourly:
        df["hour_utc"] = df["timestamp_utc"].str.slice(0, 13) + ":00:00Z"
        df = df.groupby("hour_utc", as_index=False).agg(
            price_eur_per_mwh=("price_eur_per_mwh", "mean"),
            price_eur_per_kwh=("price_eur_per_kwh", "mean"),
        )
        df.rename(columns={"hour_utc": "timestamp_utc"}, inplace=True)
        df["price_eur_per_mwh"] = df["price_eur_per_mwh"].round(2)
        df["price_eur_per_kwh"] = df["price_eur_per_kwh"].round(6)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[OK] Fetched {len(df)} rows for {args.bzn} ({args.start} to {args.end}) -> {out_path}")
    print(f"License: {data.get('license_info', 'see api.energy-charts.info')}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pcs-schedule",
        description="Power-Constrained Job-Shop Scheduler (OR-Tools CP-SAT, TOU/Spot CSV & Peak Demand)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run single-instance 3-way comparison and export CSV + Excel")
    p_run.add_argument("--tariff", default="config/tariff_eu_delu.json", help="Path to tariff JSON config")
    p_run.add_argument("--data-dir", default=None, help="Optional CSV input directory (machines/jobs/operations)")
    p_run.add_argument("--cap", type=float, default=120.0, help="Hard plant kW cap")
    p_run.add_argument("--load", type=float, default=60.0, help="Target bottleneck utilization pct (if generating)")
    p_run.add_argument("--seed", type=int, default=42, help="Fixed random seed")
    p_run.add_argument("--det-time", type=float, default=5.0, help="Deterministic time limit per CP-SAT solve")
    p_run.add_argument("--measured-peak", action="store_true", help="Enable measured peak-kW demand charge objective")
    p_run.add_argument("--full-month-ratchet", action="store_true", help="Price full-month peak-kW ratchet in Stage B")
    p_run.add_argument("--verify-determinism", action="store_true", help="Run twice and assert bit-for-bit equality")
    p_run.add_argument("--save-inputs", action="store_true", help="Save generated synthetic CSVs to out-dir/inputs")
    p_run.add_argument("--out-dir", default="output", help="Output directory")
    p_run.add_argument("--bound", action="store_true", help="Prove a lower bound and report the optimality gap")
    p_run.set_defaults(func=cmd_run)

    p_sw = sub.add_parser("sweep", help="Sweep plant kW caps, demand charges, or tariff spreads")
    p_sw.add_argument("--tariff", default="config/tariff_bd_tou.json", help="Path to tariff JSON config")
    p_sw.add_argument("--caps", type=float, nargs="+", default=[65.0, 75.0, 85.0, 95.0, 110.0, 135.0])
    p_sw.add_argument("--cap", type=float, default=120.0, help="Fixed plant kW cap for sensitivity sweeps")
    p_sw.add_argument("--demand-charges", type=float, nargs="+", default=None, help="Sweep demand charge rates (currency/kW-month)")
    p_sw.add_argument("--spread-multipliers", type=float, nargs="+", default=None, help="Sweep tariff spread multipliers (m >= 0)")
    p_sw.add_argument("--load", type=float, default=60.0)
    p_sw.add_argument("--seed", type=int, default=42)
    p_sw.add_argument("--det-time", type=float, default=3.0)
    p_sw.add_argument("--out-dir", default="output")
    p_sw.set_defaults(func=cmd_sweep)

    p_ft = sub.add_parser("fetch-tariff", help="Fetch real public day-ahead prices from Energy-Charts API")
    p_ft.add_argument("--bzn", default="DE-LU", help="ENTSO-E bidding zone (e.g., DE-LU, FR, ES, NL)")
    p_ft.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    p_ft.add_argument("--end", required=True, help="End date YYYY-MM-DD")
    p_ft.add_argument("--hourly", action="store_true", help="Aggregate 15-min series to hourly CSV")
    p_ft.add_argument("--out", required=True, help="Output CSV path")
    p_ft.set_defaults(func=cmd_fetch_tariff)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
