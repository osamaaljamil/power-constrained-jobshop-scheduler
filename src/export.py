"""Excel workbook exporter (schedule, 15-minute load profile, comparison table) and matplotlib plots."""

from pathlib import Path
from typing import Dict, List, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

from .data import Machine, Job, TariffConfig
from .costing import ScheduleResult, build_slot_tariff_arrays, compute_load_profile
from .solver import MultiSeedBlindResult


def slot_to_timestamp_label(slot: int, slot_minutes: int = 15) -> str:
    total_min = slot * slot_minutes
    day = total_min // (24 * 60) + 1
    rem = total_min % (24 * 60)
    hour = rem // 60
    minute = rem % 60
    return f"Day {day} {hour:02d}:{minute:02d}"


def build_comparison_dataframe(
    edd_res: ScheduleResult,
    blind_multi: MultiSeedBlindResult,
    price_res: ScheduleResult,
    tariff: Optional[TariffConfig] = None,
) -> pd.DataFrame:
    """
    Build the canonical comparison table shared identically by both CSV and Excel exports.
    Uses the 5-seed average for Price-Blind CP-SAT so CSV and Excel never disagree.
    """
    curr = tariff.currency if tariff is not None else "BDT"
    dc_mode_label = (
        "Measured"
        if (tariff is not None and tariff.demand_charge_mode == "measured_peak")
        else "Fixed"
    )
    energy_col = f"Energy_Cost_{curr}"
    dc_col = f"Monthly_Demand_Charge_{curr}_{dc_mode_label}"
    rows = [
        {
            "Method": "EDD (Earliest-Due-Date)",
            "Status": edd_res.status,
            "Proven_Optimal": edd_res.is_proven_optimal,
            "kW_Cap": edd_res.kw_cap,
            "Horizon_Slots": edd_res.horizon_slots,
            energy_col: round(edd_res.energy_cost_bdt, 2),
            "Total_kWh": round(edd_res.total_kwh, 2),
            "Peak_Window_kWh": round(edd_res.peak_window_kwh, 2),
            "Peak_kW": round(edd_res.peak_kw, 2),
            "Late_Jobs": edd_res.late_jobs,
            "Total_Tardiness_Slots": edd_res.total_tardiness_slots,
            "Weighted_Tardiness": edd_res.total_weighted_tardiness,
            dc_col: round(edd_res.monthly_demand_charge_bdt, 2),
            "Notes": "Deterministic serial heuristic",
        },
        {
            "Method": f"CP-SAT Price-Blind ({len(blind_multi.seeds)}-seed avg)",
            "Status": blind_multi.status,
            "Proven_Optimal": blind_multi.all_tardiness_optimal,
            "kW_Cap": blind_multi.representative.kw_cap,
            "Horizon_Slots": blind_multi.representative.horizon_slots,
            energy_col: round(blind_multi.mean_energy_cost_bdt, 2),
            "Total_kWh": round(float(np.mean([r.total_kwh for r in blind_multi.runs if r.status != "infeasible"])), 2),
            "Peak_Window_kWh": round(blind_multi.mean_peak_window_kwh, 2),
            "Peak_kW": round(blind_multi.mean_peak_kw, 2),
            "Late_Jobs": round(blind_multi.mean_late_jobs, 2),
            "Total_Tardiness_Slots": round(blind_multi.mean_total_tardiness_slots, 2),
            "Weighted_Tardiness": round(blind_multi.mean_weighted_tardiness, 2),
            dc_col: round(blind_multi.representative.monthly_demand_charge_bdt, 2),
            "Notes": (
                f"Cost range across seeds {list(blind_multi.seeds)}: "
                f"{blind_multi.min_energy_cost_bdt:.2f}–{blind_multi.max_energy_cost_bdt:.2f} {curr}; "
                "cost not optimized"
            ),
        },
        {
            "Method": "CP-SAT Price-Aware",
            "Status": price_res.status,
            "Proven_Optimal": price_res.is_proven_optimal,
            "kW_Cap": price_res.kw_cap,
            "Horizon_Slots": price_res.horizon_slots,
            energy_col: round(price_res.energy_cost_bdt, 2),
            "Total_kWh": round(price_res.total_kwh, 2),
            "Peak_Window_kWh": round(price_res.peak_window_kwh, 2),
            "Peak_kW": round(price_res.peak_kw, 2),
            "Late_Jobs": price_res.late_jobs,
            "Total_Tardiness_Slots": price_res.total_tardiness_slots,
            "Weighted_Tardiness": price_res.total_weighted_tardiness,
            dc_col: round(price_res.monthly_demand_charge_bdt, 2),
            "Notes": "Lexicographic: weighted tardiness first, then TOU energy cost",
        },
    ]
    return pd.DataFrame(rows)


def _style_sheet(ws) -> None:
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10)
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    ws.freeze_panes = "A2"
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            val = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, len(val))
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 42)


def export_excel_workbook(
    output_path: str | Path,
    machines: List[Machine],
    jobs: List[Job],
    tariff: TariffConfig,
    edd_res: ScheduleResult,
    blind_multi: MultiSeedBlindResult,
    price_res: ScheduleResult,
    comparison_df: pd.DataFrame,
    cap_sweep_df: Optional[pd.DataFrame] = None,
) -> None:
    """Write one Excel workbook containing Comparison, Schedule, 15-Min Load Profile, and optional Cap Sweep."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    job_map = {j.job_id: j for j in jobs}
    m_map = {m.machine_id: m for m in machines}

    # Schedule table (all 3 methods stacked; Price-Blind uses representative seed 101)
    sched_rows = []
    for label, res in [
        ("EDD", edd_res),
        (f"CP-SAT Price-Blind (seed {blind_multi.seeds[0]})", blind_multi.representative),
        ("CP-SAT Price-Aware", price_res),
    ]:
        for op in sorted(res.scheduled_ops, key=lambda x: (x.start_slot, x.machine_id, x.job_id)):
            j = job_map[op.job_id]
            sched_rows.append(
                {
                    "Method": label,
                    "Job_ID": op.job_id,
                    "Part_Name": j.part_name,
                    "Weight": j.weight,
                    "Op_Index": op.op_index,
                    "Machine_ID": op.machine_id,
                    "Machine_Name": m_map[op.machine_id].name,
                    "Start_Slot": op.start_slot,
                    "End_Slot": op.end_slot,
                    "Duration_Slots": op.end_slot - op.start_slot,
                    "Start_Time": slot_to_timestamp_label(op.start_slot, tariff.slot_minutes),
                    "End_Time": slot_to_timestamp_label(op.end_slot, tariff.slot_minutes),
                    "Release_Slot": j.release_slot,
                    "Due_Slot": j.due_slot,
                }
            )
    sched_df = pd.DataFrame(sched_rows)

    # 15-minute load profile (for Price-Aware vs EDD vs Price-Blind rep)
    horizon = price_res.horizon_slots
    rates, is_peak = build_slot_tariff_arrays(tariff, horizon)
    prof_edd = compute_load_profile(machines, edd_res.scheduled_ops, horizon)
    prof_blind = compute_load_profile(machines, blind_multi.representative.scheduled_ops, horizon)
    prof_price = compute_load_profile(machines, price_res.scheduled_ops, horizon)

    load_rows = []
    for t in range(horizon):
        load_rows.append(
            {
                "Slot": t,
                "Timestamp": slot_to_timestamp_label(t, tariff.slot_minutes),
                "Tariff_Window": "Peak" if is_peak[t] else "Off-Peak",
                f"Rate_{tariff.currency}_per_kWh": rates[t],
                "kW_Cap": price_res.kw_cap,
                "PriceAware_M1_kW": round(float(prof_price["M1"][t]), 2),
                "PriceAware_M2_kW": round(float(prof_price["M2"][t]), 2),
                "PriceAware_M3_kW": round(float(prof_price["M3"][t]), 2),
                "PriceAware_Total_kW": round(float(prof_price["total_kw"][t]), 2),
                "PriceBlind_Rep_Total_kW": round(float(prof_blind["total_kw"][t]), 2),
                "EDD_Total_kW": round(float(prof_edd["total_kw"][t]), 2),
            }
        )
    load_df = pd.DataFrame(load_rows)

    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        comparison_df.to_excel(writer, sheet_name="Comparison", index=False)
        sched_df.to_excel(writer, sheet_name="Schedule", index=False)
        load_df.to_excel(writer, sheet_name="Load_Profile_15min", index=False)
        if cap_sweep_df is not None:
            cap_sweep_df.to_excel(writer, sheet_name="kW_Cap_Sweep", index=False)

        for name in writer.sheets:
            _style_sheet(writer.sheets[name])


def plot_cap_sweep(
    sweep_df: pd.DataFrame,
    output_path: str | Path,
    currency: Optional[str] = None,
) -> None:
    """Plot kW cap vs energy cost and weighted tardiness across all 3 methods."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    energy_col = next((c for c in sweep_df.columns if c.startswith("Energy_Cost_")), "Energy_Cost_BDT")
    curr = currency or energy_col.removeprefix("Energy_Cost_")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    styles = {
        "EDD": ("#D95F02", "o--"),
        "CP-SAT Price-Blind (5-seed avg)": ("#7570B3", "s-."),
        "CP-SAT Price-Aware": ("#1B9E77", "D-"),
    }

    for method, (color, fmt) in styles.items():
        sub = sweep_df[(sweep_df["Method"] == method) & (sweep_df["Status"] != "infeasible")].sort_values("kW_Cap")
        if sub.empty:
            continue
        ax1.plot(sub["kW_Cap"], sub[energy_col], fmt, color=color, linewidth=2, markersize=6, label=method)
        ax2.plot(sub["kW_Cap"], sub["Weighted_Tardiness"], fmt, color=color, linewidth=2, markersize=6, label=method)

    ax1.set_title("Energy Cost vs. Plant kW Cap", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Plant Power Cap (kW)")
    ax1.set_ylabel(f"Energy Cost ({curr})")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2.set_title("Total Weighted Tardiness vs. Plant kW Cap", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Plant Power Cap (kW)")
    ax2.set_ylabel("Total Weighted Tardiness (weighted 15-min slots)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.suptitle("Auto-Parts Cell: Power Cap Trade-off (Cost vs. Tardiness)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_experiment_summary(raw_df: pd.DataFrame, output_path: str | Path) -> None:
    """Plot 30-job-set savings % and peak-window kWh across 40%, 60%, and 80% load levels."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    feas = raw_df[raw_df["PriceAware_Status"] != "infeasible"].copy()
    levels = sorted(feas["Load_Level_Pct"].unique())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    sav_data = [feas[feas["Load_Level_Pct"] == lv]["Savings_vs_Blind_Pct"].dropna().values for lv in levels]
    bp1 = ax1.boxplot(sav_data, tick_labels=[f"{int(lv)}%" for lv in levels], patch_artist=True)
    for patch in bp1["boxes"]:
        patch.set_facecolor("#1B9E77")
        patch.set_alpha(0.65)
    ax1.set_title("Energy Cost Savings vs. 5-Seed Price-Blind CP-SAT", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Bottleneck Utilization Level (until last due date)")
    ax1.set_ylabel("Energy Cost Savings (%)")
    ax1.grid(True, axis="y", alpha=0.3)

    x = np.arange(len(levels))
    w = 0.26
    edd_pk = [feas[feas["Load_Level_Pct"] == lv]["EDD_Peak_Window_kWh"].mean() for lv in levels]
    bl_pk = [feas[feas["Load_Level_Pct"] == lv]["Blind_Mean_Peak_Window_kWh"].mean() for lv in levels]
    pa_pk = [feas[feas["Load_Level_Pct"] == lv]["PriceAware_Peak_Window_kWh"].mean() for lv in levels]

    ax2.bar(x - w, edd_pk, width=w, color="#D95F02", label="EDD")
    ax2.bar(x, bl_pk, width=w, color="#7570B3", label="Price-Blind (5-seed avg)")
    ax2.bar(x + w, pa_pk, width=w, color="#1B9E77", label="Price-Aware CP-SAT")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{int(lv)}%" for lv in levels])
    ax2.set_title("Mean Peak-Window Energy (17:00–23:00)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Bottleneck Utilization Level (until last due date)")
    ax2.set_ylabel("Peak-Window Energy (kWh)")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.suptitle("30-Job-Set Experiment (95 kW Cap): Savings & Peak-Window Shift", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_gantt_comparison(
    machines: List[Machine],
    jobs: List[Job],
    tariff: TariffConfig,
    blind_multi: MultiSeedBlindResult,
    price_res: ScheduleResult,
    output_path: str | Path,
) -> None:
    """
    Plot Price-Blind (representative seed) vs. Price-Aware Gantt charts on one shared
    time axis, paired with plant kW load profiles, the hard kW cap, and the tariff curve.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    blind_rep = blind_multi.representative
    horizon = price_res.horizon_slots
    hours_per_slot = tariff.slot_minutes / 60.0
    hours_x = np.arange(horizon) * hours_per_slot
    total_hours = horizon * hours_per_slot

    rates, is_peak = build_slot_tariff_arrays(tariff, horizon)
    prof_blind = compute_load_profile(machines, blind_rep.scheduled_ops, horizon)["total_kw"]
    prof_price = compute_load_profile(machines, price_res.scheduled_ops, horizon)["total_kw"]

    # Consistent color per Job ID
    job_ids = sorted(j.job_id for j in jobs)
    cmap = plt.get_cmap("tab10")
    job_colors = {jid: cmap(i % 10) for i, jid in enumerate(job_ids)}

    machine_ids = [m.machine_id for m in machines]
    machine_labels = [f"{m.machine_id}\n{m.name}" for m in machines]
    y_pos = {m_id: idx for idx, m_id in enumerate(machine_ids)}

    # Identify contiguous peak / top-quartile windows for background shading
    peak_spans = []
    i = 0
    while i < horizon:
        if is_peak[i]:
            s = i
            while i < horizon and is_peak[i]:
                i += 1
            peak_spans.append((s * hours_per_slot, i * hours_per_slot))
        else:
            i += 1

    fig, (ax_b, ax_p, ax_l) = plt.subplots(
        3, 1, figsize=(13.5, 8.8), dpi=150, sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.0, 1.15]},
    )

    def _draw_gantt(ax, ops, title_text):
        for span_s, span_e in peak_spans:
            ax.axvspan(span_s, span_e, color="#FDEBD0", alpha=0.55, zorder=0)
        for op in ops:
            y = y_pos[op.machine_id]
            start_h = op.start_slot * hours_per_slot
            dur_h = (op.end_slot - op.start_slot) * hours_per_slot
            ax.barh(
                y, dur_h, left=start_h, height=0.62,
                color=job_colors[op.job_id], edgecolor="#222222", linewidth=0.6, alpha=0.90, zorder=2,
            )
            if dur_h >= 1.25:
                ax.text(
                    start_h + dur_h / 2.0, y, op.job_id,
                    ha="center", va="center", fontsize=7.5, color="white", fontweight="bold", zorder=3,
                )
        ax.set_yticks(range(len(machine_ids)))
        ax.set_yticklabels(machine_labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_title(title_text, fontsize=10.5, fontweight="bold", loc="left")
        ax.grid(True, axis="x", alpha=0.3, zorder=1)
        ax.set_xlim(0, total_hours)

    rep_seed = blind_multi.seeds[0]
    _draw_gantt(
        ax_b,
        blind_rep.scheduled_ops,
        (
            f"Price-Blind CP-SAT (Representative Seed {rep_seed}; status: {blind_rep.status}) — "
            f"Seed {rep_seed} Cost: {blind_rep.energy_cost_bdt:,.2f} {tariff.currency} | "
            f"5-Seed Avg: {blind_multi.mean_energy_cost_bdt:,.2f} {tariff.currency} | "
            f"Peak: {blind_rep.peak_kw:.1f} kW | WT: {blind_rep.total_weighted_tardiness}"
        ),
    )
    _draw_gantt(
        ax_p,
        price_res.scheduled_ops,
        (
            f"Price-Aware CP-SAT (status: {price_res.status}) — "
            f"Cost: {price_res.energy_cost_bdt:,.2f} {tariff.currency} | "
            f"Peak: {price_res.peak_kw:.1f} kW | WT: {price_res.total_weighted_tardiness}"
        ),
    )

    # Bottom panel: plant load profiles + kW cap + tariff on secondary y-axis
    for span_s, span_e in peak_spans:
        ax_l.axvspan(span_s, span_e, color="#FDEBD0", alpha=0.45, zorder=0)

    l1, = ax_l.step(
        hours_x, prof_blind, where="post", color="#7570B3", alpha=0.70, linewidth=1.3,
        label=f"Price-Blind Rep (Seed {rep_seed}) Load (kW)", zorder=2,
    )
    l2, = ax_l.step(
        hours_x, prof_price, where="post", color="#1B9E77", linewidth=1.7,
        label="Price-Aware Load (kW)", zorder=3,
    )
    l3 = ax_l.axhline(
        price_res.kw_cap, color="#D62728", linestyle="--", linewidth=1.2,
        label=f"Plant kW Cap ({price_res.kw_cap:.0f} kW)", zorder=4,
    )
    ax_l.set_ylabel("Plant Power (kW)", fontsize=9.5)
    ax_l.set_xlabel("Time (Hours from Day 1 00:00)", fontsize=9.5)
    ax_l.grid(True, alpha=0.3, zorder=1)

    ax_r = ax_l.twinx()
    l4, = ax_r.step(
        hours_x, rates, where="post", color="#D95F02", linestyle=":", linewidth=1.5,
        label=f"Tariff ({tariff.currency}/kWh)", zorder=2,
    )
    ax_r.set_ylabel(f"Tariff ({tariff.currency}/kWh)", color="#D95F02", fontsize=9.5)
    ax_r.tick_params(axis="y", labelcolor="#D95F02")

    lines = [l1, l2, l3, l4]
    ax_l.legend(
        lines, [ln.get_label() for ln in lines],
        loc="upper center", bbox_to_anchor=(0.5, -0.22),
        ncol=4, frameon=True, fontsize=8.0,
    )
    ax_l.set_title("Plant 15-Minute Load Profile, Hard kW Cap & Electricity Tariff", fontsize=10.5, fontweight="bold", loc="left")

    sav_bdt = blind_multi.mean_energy_cost_bdt - price_res.energy_cost_bdt
    sav_pct = (sav_bdt / blind_multi.mean_energy_cost_bdt * 100.0) if blind_multi.mean_energy_cost_bdt > 0 else 0.0
    peak_label = "Top-quartile price windows shaded" if tariff.price_csv else f"Peak window {tariff.peak_start_hour:02d}:00–{tariff.peak_end_hour:02d}:00 shaded"

    fig.suptitle(
        f"Price-Blind vs. Price-Aware Schedule Comparison ({price_res.kw_cap:.0f} kW Cap, {horizon} Slots) — "
        f"Energy Savings vs. 5-Seed Avg: {sav_bdt:+,.2f} {tariff.currency} ({sav_pct:+.2f}%)",
        fontsize=11.5, fontweight="bold", y=0.995,
    )
    fig.text(
        0.5, 0.004,
        (
            f"Same job set, kW cap, horizon, and tariff ({tariff.currency}). "
            f"Price-Blind Gantt & load curve show representative seed {rep_seed}; "
            f"reported savings use the 5-seed Price-Blind average (seeds {list(blind_multi.seeds)}). {peak_label}."
        ),
        ha="center", fontsize=8.5, style="italic", color="#444444",
    )

    plt.tight_layout(rect=[0, 0.055, 1, 0.97])
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity_sweep(
    sens_df: pd.DataFrame,
    output_path: str | Path,
    currency: Optional[str] = None,
) -> None:
    """
    Plot demand-charge and/or tariff-spread sensitivity across EDD, 5-seed Price-Blind,
    and Price-Aware CP-SAT, placing legends outside the data area.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    energy_col = next((c for c in sens_df.columns if c.startswith("Energy_Cost_")), "Energy_Cost_EUR")
    bill_col = next((c for c in sens_df.columns if c.startswith("Total_Bill_")), "Total_Bill_EUR")
    curr = currency or energy_col.removeprefix("Energy_Cost_")

    sweep_types = [s for s in ["demand_charge", "tariff_spread"] if s in set(sens_df["Sweep_Type"])]
    if not sweep_types:
        raise ValueError("sens_df contains no recognized Sweep_Type ('demand_charge' or 'tariff_spread')")

    n_cols = len(sweep_types)
    fig, axes = plt.subplots(2, n_cols, figsize=(6.8 * n_cols, 7.8), dpi=150, squeeze=False)

    styles = {
        "EDD": ("#D95F02", "o--"),
        "CP-SAT Price-Blind (5-seed avg)": ("#7570B3", "s-."),
        "CP-SAT Price-Aware": ("#1B9E77", "D-"),
    }

    for col_idx, stype in enumerate(sweep_types):
        sub_all = sens_df[sens_df["Sweep_Type"] == stype].copy()
        ax_top = axes[0, col_idx]
        ax_bot = axes[1, col_idx]

        if stype == "demand_charge":
            xlabel = f"Demand Charge Rate ({curr}/kW-month)"
            y_top_col = bill_col
            y_top_label = f"Total Bill (Energy + Prorated Demand, {curr})"
            top_title = "Total Bill (Prorated Demand) vs. Demand Charge Rate"
            bot_title = "Peak Power (kW) & Price-Aware Total Bill Savings (Prorated Demand, %)"
            sav_col = "Total_Bill_Savings_vs_Blind_Pct"
        else:
            xlabel = "Tariff Spread Multiplier (x)"
            y_top_col = energy_col
            y_top_label = f"Energy Cost ({curr})"
            top_title = "Energy Cost vs. Tariff Spread Multiplier"
            bot_title = "Price-Aware Energy Savings (%) & Weighted Tardiness"
            sav_col = "Energy_Savings_vs_Blind_Pct"

        for method, (color, fmt) in styles.items():
            sub = sub_all[(sub_all["Method"] == method) & (sub_all["Status"] != "infeasible")].sort_values("Param_Value")
            if sub.empty:
                continue
            ax_top.plot(sub["Param_Value"], sub[y_top_col], fmt, color=color, linewidth=2.0, markersize=6, label=method)
            if stype == "demand_charge":
                ax_bot.plot(sub["Param_Value"], sub["Peak_kW"], fmt, color=color, linewidth=1.8, markersize=5.5, label=f"{method} Peak kW")

        ax_top.set_title(top_title, fontsize=10.5, fontweight="bold")
        ax_top.set_xlabel(xlabel, fontsize=9.5)
        ax_top.set_ylabel(y_top_label, fontsize=9.5)
        ax_top.grid(True, alpha=0.3)

        pa_sub = sub_all[(sub_all["Method"] == "CP-SAT Price-Aware") & (sub_all["Status"] != "infeasible")].sort_values("Param_Value")
        if stype == "demand_charge":
            ax_bot.set_ylabel("Measured Peak Power (kW)", fontsize=9.5)
            ax_bot.set_xlabel(xlabel, fontsize=9.5)
            ax_bot.grid(True, alpha=0.3)
            ax_bot_r = ax_bot.twinx()
            if not pa_sub.empty:
                l_sav, = ax_bot_r.plot(
                    pa_sub["Param_Value"], pa_sub[sav_col], "^-", color="#E7298A", linewidth=2.0, markersize=6.5,
                    label="Price-Aware Total Bill Savings (Prorated Demand, %)",
                )
                ax_bot_r.set_ylabel("Price-Aware Savings vs. Blind (%)", color="#E7298A", fontsize=9.5)
                ax_bot_r.tick_params(axis="y", labelcolor="#E7298A")
                h1, lb1 = ax_bot.get_legend_handles_labels()
                ax_bot.legend(
                    h1 + [l_sav], lb1 + [l_sav.get_label()],
                    loc="upper center", bbox_to_anchor=(0.5, -0.22),
                    ncol=2, frameon=True, fontsize=7.8,
                )
        else:
            if not pa_sub.empty:
                l_sav, = ax_bot.plot(
                    pa_sub["Param_Value"], pa_sub[sav_col], "^-", color="#E7298A", linewidth=2.0, markersize=6.5,
                    label="Price-Aware Energy Savings vs. Blind (%)",
                )
            ax_bot.set_ylabel("Price-Aware Energy Savings (%)", color="#E7298A", fontsize=9.5)
            ax_bot.tick_params(axis="y", labelcolor="#E7298A")
            ax_bot.set_xlabel(xlabel, fontsize=9.5)
            ax_bot.grid(True, alpha=0.3)

            ax_bot_r = ax_bot.twinx()
            wt_handles = []
            for method, (color, fmt) in styles.items():
                sub = sub_all[(sub_all["Method"] == method) & (sub_all["Status"] != "infeasible")].sort_values("Param_Value")
                if sub.empty:
                    continue
                ln, = ax_bot_r.plot(sub["Param_Value"], sub["Weighted_Tardiness"], fmt, color=color, linewidth=1.6, markersize=5.0, alpha=0.85, label=f"{method} WT")
                wt_handles.append(ln)
            ax_bot_r.set_ylabel("Weighted Tardiness (weighted slots)", fontsize=9.5)
            h1, lb1 = ax_bot.get_legend_handles_labels()
            h2, lb2 = ax_bot_r.get_legend_handles_labels()
            ax_bot.legend(
                h1 + h2, lb1 + lb2,
                loc="upper center", bbox_to_anchor=(0.5, -0.22),
                ncol=2, frameon=True, fontsize=7.8,
            )

        ax_bot.set_title(bot_title, fontsize=10.5, fontweight="bold")

    # Shared top-row legend placed cleanly above subplots
    h_top, lb_top = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        h_top, lb_top,
        loc="upper center", bbox_to_anchor=(0.5, 0.945),
        ncol=3, frameon=True, fontsize=8.8,
    )

    cap_val = sens_df["kW_Cap"].iloc[0]
    mode_val = sens_df["Demand_Charge_Mode"].iloc[0]
    infeas_total = int(sens_df["Infeasible_Count"].sum())
    fig.suptitle(
        f"Sensitivity Analysis ({curr}, {mode_val}, {cap_val:.0f} kW Cap) — Total Infeasible Runs: {infeas_total}",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.90])
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
