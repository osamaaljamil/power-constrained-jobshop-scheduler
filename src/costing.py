"""Tariff expansion (TOU or public hourly/15-min CSV), load profile, costing, and independent validation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from .data import Machine, Job, Operation, TariffConfig


@dataclass(frozen=True)
class ScheduledOp:
    job_id: str
    op_index: int
    machine_id: str
    start_slot: int
    end_slot: int  # exclusive


@dataclass
class ScheduleResult:
    method: str
    status: str  # "optimal", "tardiness-optimal", "feasible", "tardiness-feasible", "infeasible"
    is_proven_optimal: bool
    solve_time_s: float
    kw_cap: float
    horizon_slots: int
    scheduled_ops: List[ScheduledOp]
    energy_cost_bdt: float  # energy cost in tariff.currency (kept name for Stage 1 compatibility)
    total_kwh: float
    peak_window_kwh: float
    off_peak_window_kwh: float
    peak_kw: float
    late_jobs: int
    total_tardiness_slots: int
    total_weighted_tardiness: int
    makespan_slots: int
    monthly_demand_charge_bdt: float  # full-month demand charge in tariff.currency
    # Stage 2 additions
    currency: str = "BDT"
    demand_charge_mode: str = "sanctioned_fixed"
    prorated_demand_charge: float = 0.0
    total_bill_objective: float = 0.0


def monthly_demand_charge_at_pf(
    tariff: TariffConfig,
    peak_kw: float,
    power_factor: float,
) -> float:
    """Compute monthly demand charge (in tariff.currency) at a given power factor (kVA = kW / PF)."""
    if not (0.0 < power_factor <= 1.0):
        raise ValueError(f"power_factor must be in (0, 1], got {power_factor}")
    billed_kw = tariff.sanctioned_load_kw if tariff.demand_charge_mode == "sanctioned_fixed" else peak_kw
    return float(tariff.demand_charge_per_kw_month * (billed_kw / power_factor))


def effective_demand_rate_per_kw(tariff: TariffConfig, horizon_slots: int) -> float:
    """
    Return the effective demand charge rate per kW applied to measured peak kW
    in the solver objective (0.0 in sanctioned_fixed mode).
    """
    if tariff.demand_charge_mode != "measured_peak":
        return 0.0
    rate_per_kw_month = tariff.demand_charge_per_kw_month / tariff.power_factor
    if tariff.prorate_demand_charge:
        slots_per_month = 30.0 * (24.0 * 60.0 / tariff.slot_minutes)
        return rate_per_kw_month * (horizon_slots / slots_per_month)
    return rate_per_kw_month


def _resolve_price_csv_path(tariff: TariffConfig) -> Path:
    assert tariff.price_csv is not None
    p = Path(tariff.price_csv)
    if p.is_absolute() or p.exists():
        return p
    if tariff.config_base_dir:
        cand = Path(tariff.config_base_dir) / p
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Tariff price CSV not found: {tariff.price_csv}")


def build_slot_tariff_arrays(
    tariff: TariffConfig,
    horizon_slots: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Expand tariff into per-slot arrays of length horizon_slots:
    - rate_per_kwh[t]: currency/kWh at slot t
    - is_peak[t]: boolean mask (fixed peak window for TOU, or top quartile >= 75th pct for CSV spot prices)
    """
    if tariff.spread_multiplier < 0:
        raise ValueError(f"spread_multiplier must be >= 0, got {tariff.spread_multiplier}")

    if tariff.price_csv:
        csv_path = _resolve_price_csv_path(tariff)
        df = pd.read_csv(csv_path)
        if tariff.price_column not in df.columns:
            raise ValueError(f"Column '{tariff.price_column}' not found in {csv_path}; available: {list(df.columns)}")
        raw_prices = df[tariff.price_column].astype(float).to_numpy()
        if tariff.price_unit.lower() == "per_mwh":
            raw_prices = raw_prices / 1000.0
        elif tariff.price_unit.lower() != "per_kwh":
            raise ValueError(f"Unsupported price_unit: {tariff.price_unit}")

        if tariff.price_csv_granularity_minutes % tariff.slot_minutes != 0:
            raise ValueError(
                f"CSV granularity ({tariff.price_csv_granularity_minutes} min) must be a multiple of "
                f"slot_minutes ({tariff.slot_minutes} min)"
            )
        repeat_factor = tariff.price_csv_granularity_minutes // tariff.slot_minutes
        expanded = np.repeat(raw_prices, repeat_factor)

        expanded = expanded[tariff.price_offset_slots :]
        if len(expanded) >= horizon_slots:
            rate_per_kwh = expanded[:horizon_slots].copy()
        else:
            # Tile cleanly if horizon exceeds CSV length
            reps = int(np.ceil(horizon_slots / len(expanded)))
            rate_per_kwh = np.tile(expanded, reps)[:horizon_slots].copy()

        q75 = float(np.percentile(rate_per_kwh, 75))
        is_peak = rate_per_kwh >= q75
        if tariff.spread_multiplier != 1.0:
            mean_r = float(np.mean(rate_per_kwh))
            rate_per_kwh = np.maximum(0.0, mean_r + tariff.spread_multiplier * (rate_per_kwh - mean_r))
        return rate_per_kwh, is_peak

    # Stage 1 fixed TOU rule
    slots_per_hour = 60 // tariff.slot_minutes
    slots_per_day = 24 * slots_per_hour
    rate_per_kwh = np.empty(horizon_slots, dtype=float)
    is_peak = np.empty(horizon_slots, dtype=bool)

    off_rate = tariff.off_peak_rate_per_kwh
    if tariff.spread_multiplier != 1.0:
        peak_rate = max(0.0, off_rate + tariff.spread_multiplier * (tariff.peak_rate_per_kwh - off_rate))
    else:
        peak_rate = tariff.peak_rate_per_kwh

    for t in range(horizon_slots):
        slot_in_day = t % slots_per_day
        hour = slot_in_day // slots_per_hour
        peak = tariff.peak_start_hour <= hour < tariff.peak_end_hour
        is_peak[t] = peak
        rate_per_kwh[t] = peak_rate if peak else off_rate

    return rate_per_kwh, is_peak


def compute_load_profile(
    machines: List[Machine],
    scheduled_ops: List[ScheduledOp],
    horizon_slots: int,
) -> Dict[str, np.ndarray]:
    """Compute exact 15-minute kW load profile per machine and plant total."""
    m_map = {m.machine_id: m for m in machines}
    per_machine: Dict[str, np.ndarray] = {
        m.machine_id: np.full(horizon_slots, m.idle_kw, dtype=float)
        for m in machines
    }
    startup_kw = np.zeros(horizon_slots, dtype=float)

    for op in scheduled_ops:
        m = m_map[op.machine_id]
        per_machine[op.machine_id][op.start_slot : op.end_slot] = m.processing_kw
        per_machine[op.machine_id][op.start_slot] += m.startup_spike_kw
        startup_kw[op.start_slot] += m.startup_spike_kw

    total_kw = np.zeros(horizon_slots, dtype=float)
    for arr in per_machine.values():
        total_kw += arr

    result = dict(per_machine)
    result["startup_spike_kw"] = startup_kw
    result["total_kw"] = total_kw
    return result


def evaluate_schedule(
    method: str,
    status: str,
    is_proven_optimal: bool,
    solve_time_s: float,
    kw_cap: float,
    horizon_slots: int,
    machines: List[Machine],
    jobs: List[Job],
    scheduled_ops: List[ScheduledOp],
    tariff: TariffConfig,
) -> ScheduleResult:
    """Cost and evaluate any schedule identically across all methods and tariff modes."""
    fixed_monthly_dc = tariff.demand_charge_per_kw_month * (tariff.sanctioned_load_kw / tariff.power_factor)

    if not scheduled_ops or status == "infeasible":
        return ScheduleResult(
            method=method,
            status=status,
            is_proven_optimal=False,
            solve_time_s=solve_time_s,
            kw_cap=kw_cap,
            horizon_slots=horizon_slots,
            scheduled_ops=[],
            energy_cost_bdt=float("nan"),
            total_kwh=float("nan"),
            peak_window_kwh=float("nan"),
            off_peak_window_kwh=float("nan"),
            peak_kw=float("nan"),
            late_jobs=-1,
            total_tardiness_slots=-1,
            total_weighted_tardiness=-1,
            makespan_slots=-1,
            monthly_demand_charge_bdt=fixed_monthly_dc if tariff.demand_charge_mode == "sanctioned_fixed" else float("nan"),
            currency=tariff.currency,
            demand_charge_mode=tariff.demand_charge_mode,
            prorated_demand_charge=float("nan"),
            total_bill_objective=float("nan"),
        )

    profile = compute_load_profile(machines, scheduled_ops, horizon_slots)
    total_kw = profile["total_kw"]
    rate_per_kwh, is_peak = build_slot_tariff_arrays(tariff, horizon_slots)
    hours_per_slot = tariff.slot_minutes / 60.0

    slot_kwh = total_kw * hours_per_slot
    slot_cost = slot_kwh * rate_per_kwh

    total_kwh = float(np.sum(slot_kwh))
    peak_window_kwh = float(np.sum(slot_kwh[is_peak]))
    off_peak_window_kwh = float(np.sum(slot_kwh[~is_peak]))
    energy_cost = float(np.sum(slot_cost))
    peak_kw = float(np.max(total_kw))

    slots_per_month = 30.0 * (24.0 * 60.0 / tariff.slot_minutes)
    if tariff.demand_charge_mode == "measured_peak":
        full_month_dc = (peak_kw / tariff.power_factor) * tariff.demand_charge_per_kw_month
        prorated_dc = full_month_dc * (horizon_slots / slots_per_month)
        obj_dc = prorated_dc if tariff.prorate_demand_charge else full_month_dc
        total_bill_obj = energy_cost + obj_dc
    else:
        full_month_dc = fixed_monthly_dc
        prorated_dc = fixed_monthly_dc * (horizon_slots / slots_per_month)
        total_bill_obj = energy_cost

    job_completion: Dict[str, int] = {}
    for op in scheduled_ops:
        job_completion[op.job_id] = max(job_completion.get(op.job_id, 0), op.end_slot)

    late_jobs = 0
    total_tardiness = 0
    total_weighted_tardiness = 0
    for j in jobs:
        comp = job_completion[j.job_id]
        tard = max(0, comp - j.due_slot)
        if tard > 0:
            late_jobs += 1
        total_tardiness += tard
        total_weighted_tardiness += j.weight * tard

    makespan = max(op.end_slot for op in scheduled_ops)

    return ScheduleResult(
        method=method,
        status=status,
        is_proven_optimal=is_proven_optimal,
        solve_time_s=solve_time_s,
        kw_cap=kw_cap,
        horizon_slots=horizon_slots,
        scheduled_ops=scheduled_ops,
        energy_cost_bdt=energy_cost,
        total_kwh=total_kwh,
        peak_window_kwh=peak_window_kwh,
        off_peak_window_kwh=off_peak_window_kwh,
        peak_kw=peak_kw,
        late_jobs=late_jobs,
        total_tardiness_slots=total_tardiness,
        total_weighted_tardiness=total_weighted_tardiness,
        makespan_slots=makespan,
        monthly_demand_charge_bdt=full_month_dc,
        currency=tariff.currency,
        demand_charge_mode=tariff.demand_charge_mode,
        prorated_demand_charge=prorated_dc,
        total_bill_objective=total_bill_obj,
    )


def validate_schedule_independently(
    machines: List[Machine],
    jobs: List[Job],
    operations: List[Operation],
    scheduled_ops: List[ScheduledOp],
    kw_cap: float,
    horizon_slots: int,
    tol: float = 1e-6,
) -> List[str]:
    """Independent verifier checking every hard constraint from scratch."""
    errors: List[str] = []
    job_map = {j.job_id: j for j in jobs}
    op_map = {(o.job_id, o.op_index): o for o in operations}
    sched_map: Dict[Tuple[str, int], ScheduledOp] = {}

    if len(scheduled_ops) != len(operations):
        errors.append(f"Operation count mismatch: expected {len(operations)}, got {len(scheduled_ops)}")

    for sop in scheduled_ops:
        key = (sop.job_id, sop.op_index)
        if key in sched_map:
            errors.append(f"Duplicate scheduled operation {key}")
            continue
        sched_map[key] = sop
        if key not in op_map:
            errors.append(f"Unknown operation {key}")
            continue
        orig = op_map[key]
        if sop.machine_id != orig.machine_id:
            errors.append(f"Machine mismatch for {key}: expected {orig.machine_id}, got {sop.machine_id}")
        if sop.end_slot - sop.start_slot != orig.duration_slots:
            errors.append(
                f"Duration mismatch for {key}: expected {orig.duration_slots}, got {sop.end_slot - sop.start_slot}"
            )
        if sop.start_slot < 0 or sop.end_slot > horizon_slots:
            errors.append(f"Out of horizon bounds for {key}: [{sop.start_slot}, {sop.end_slot}) vs {horizon_slots}")

    ops_by_job: Dict[str, List[Operation]] = {}
    for o in operations:
        ops_by_job.setdefault(o.job_id, []).append(o)

    for j_id, j_ops in ops_by_job.items():
        j_ops_sorted = sorted(j_ops, key=lambda x: x.op_index)
        rel = job_map[j_id].release_slot
        prev_end = rel
        for idx, o in enumerate(j_ops_sorted):
            sop = sched_map.get((j_id, o.op_index))
            if sop is None:
                errors.append(f"Missing scheduled operation ({j_id}, {o.op_index})")
                continue
            if idx == 0 and sop.start_slot < rel:
                errors.append(f"Release time violation for {j_id}: start {sop.start_slot} < release {rel}")
            if idx > 0 and sop.start_slot < prev_end:
                errors.append(
                    f"Sequence violation for {j_id} op {o.op_index}: start {sop.start_slot} < prev end {prev_end}"
                )
            prev_end = sop.end_slot

    by_machine: Dict[str, List[ScheduledOp]] = {}
    for sop in scheduled_ops:
        by_machine.setdefault(sop.machine_id, []).append(sop)

    for m_id, m_ops in by_machine.items():
        m_ops_sorted = sorted(m_ops, key=lambda x: (x.start_slot, x.end_slot))
        for a, b in zip(m_ops_sorted, m_ops_sorted[1:]):
            if a.end_slot > b.start_slot:
                errors.append(
                    f"Machine overlap on {m_id}: {a.job_id}(op {a.op_index}) [{a.start_slot},{a.end_slot}) "
                    f"overlaps {b.job_id}(op {b.op_index}) [{b.start_slot},{b.end_slot})"
                )

    profile = compute_load_profile(machines, scheduled_ops, horizon_slots)
    total_kw = profile["total_kw"]
    breaches = np.where(total_kw > kw_cap + tol)[0]
    if len(breaches) > 0:
        first_t = int(breaches[0])
        errors.append(
            f"kW cap breach at {len(breaches)} slots; first at slot {first_t}: "
            f"{total_kw[first_t]:.3f} kW > {kw_cap:.3f} kW"
        )

    return errors
