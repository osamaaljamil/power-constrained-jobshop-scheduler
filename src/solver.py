"""Schedulers: EDD heuristic and OR-Tools CP-SAT with TOU/CSV pricing and optional peak-kW demand charge."""

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from ortools.sat.python import cp_model

from .data import Machine, Job, Operation, TariffConfig
from .costing import (
    ScheduledOp,
    ScheduleResult,
    build_slot_tariff_arrays,
    compute_load_profile,
    effective_demand_rate_per_kw,
    evaluate_schedule,
)

DEFAULT_BLIND_SEEDS: Tuple[int, ...] = (101, 202, 303, 404, 505)


@dataclass
class MultiSeedBlindResult:
    seeds: Tuple[int, ...]
    runs: List[ScheduleResult]
    representative: ScheduleResult
    status: str  # "tardiness-optimal", "tardiness-feasible", "infeasible"
    all_tardiness_optimal: bool
    n_not_proven_optimal: int
    n_infeasible: int
    mean_energy_cost_bdt: float
    min_energy_cost_bdt: float
    max_energy_cost_bdt: float
    mean_peak_window_kwh: float
    mean_peak_kw: float
    mean_late_jobs: float
    mean_total_tardiness_slots: float
    mean_weighted_tardiness: float
    mean_prorated_demand_charge: float = 0.0
    mean_monthly_demand_charge: float = 0.0
    mean_total_bill_objective: float = 0.0


def min_feasible_kw_cap(machines: List[Machine]) -> float:
    """Minimum kW cap required to run the single highest-power machine with others idle."""
    total_idle = sum(m.idle_kw for m in machines)
    max_inc = max((m.processing_kw - m.idle_kw) + m.startup_spike_kw for m in machines)
    return total_idle + max_inc


def solve_edd(
    machines: List[Machine],
    jobs: List[Job],
    operations: List[Operation],
    tariff: TariffConfig,
    kw_cap: float,
    base_horizon_slots: int = 288,
    max_horizon_slots: int = 960,
    fixed_horizon_slots: Optional[int] = None,
) -> ScheduleResult:
    t0 = time.perf_counter()
    horizon_cap = fixed_horizon_slots if fixed_horizon_slots is not None else max_horizon_slots

    if kw_cap + 1e-6 < min_feasible_kw_cap(machines):
        return evaluate_schedule(
            method="EDD",
            status="infeasible",
            is_proven_optimal=False,
            solve_time_s=time.perf_counter() - t0,
            kw_cap=kw_cap,
            horizon_slots=fixed_horizon_slots or base_horizon_slots,
            machines=machines,
            jobs=jobs,
            scheduled_ops=[],
            tariff=tariff,
        )

    m_map = {m.machine_id: m for m in machines}
    total_idle = sum(m.idle_kw for m in machines)
    plant_kw = np.full(horizon_cap, total_idle, dtype=float)
    machine_busy = {m.machine_id: np.zeros(horizon_cap, dtype=bool) for m in machines}

    ops_by_job: Dict[str, List[Operation]] = {}
    for o in operations:
        ops_by_job.setdefault(o.job_id, []).append(o)
    for j_id in ops_by_job:
        ops_by_job[j_id].sort(key=lambda x: x.op_index)

    ordered_jobs = sorted(jobs, key=lambda j: (j.due_slot, -j.weight, j.release_slot, j.job_id))
    scheduled: List[ScheduledOp] = []

    for job in ordered_jobs:
        earliest = job.release_slot
        for op in ops_by_job[job.job_id]:
            m = m_map[op.machine_id]
            dur = op.duration_slots
            inc_proc = m.processing_kw - m.idle_kw
            spike = m.startup_spike_kw
            placed = False

            for s in range(earliest, horizon_cap - dur + 1):
                if np.any(machine_busy[op.machine_id][s : s + dur]):
                    continue
                if plant_kw[s] + inc_proc + spike > kw_cap + 1e-6:
                    continue
                if dur > 1 and np.any(plant_kw[s + 1 : s + dur] + inc_proc > kw_cap + 1e-6):
                    continue

                machine_busy[op.machine_id][s : s + dur] = True
                plant_kw[s : s + dur] += inc_proc
                plant_kw[s] += spike
                scheduled.append(
                    ScheduledOp(
                        job_id=job.job_id,
                        op_index=op.op_index,
                        machine_id=op.machine_id,
                        start_slot=s,
                        end_slot=s + dur,
                    )
                )
                earliest = s + dur
                placed = True
                break

            if not placed:
                return evaluate_schedule(
                    method="EDD",
                    status="infeasible",
                    is_proven_optimal=False,
                    solve_time_s=time.perf_counter() - t0,
                    kw_cap=kw_cap,
                    horizon_slots=fixed_horizon_slots or base_horizon_slots,
                    machines=machines,
                    jobs=jobs,
                    scheduled_ops=[],
                    tariff=tariff,
                )

    makespan = max(op.end_slot for op in scheduled)
    eval_horizon = fixed_horizon_slots if fixed_horizon_slots is not None else max(base_horizon_slots, makespan)
    return evaluate_schedule(
        method="EDD",
        status="heuristic",
        is_proven_optimal=False,
        solve_time_s=time.perf_counter() - t0,
        kw_cap=kw_cap,
        horizon_slots=eval_horizon,
        machines=machines,
        jobs=jobs,
        scheduled_ops=scheduled,
        tariff=tariff,
    )


def _build_base_cpsat_model(
    machines: List[Machine],
    jobs: List[Job],
    operations: List[Operation],
    kw_cap: float,
    horizon_slots: int,
    power_scale: int = 10,
    variable_peak_cap: bool = False,
):
    """
    Build the shared CP-SAT model with all hard constraints and tardiness expression.
    When variable_peak_cap=True, uses an IntVar avail_peak_var <= avail_cap_scaled
    as the AddCumulative capacity so Stage B can directly price measured peak kW.
    """
    model = cp_model.CpModel()
    m_map = {m.machine_id: m for m in machines}

    total_idle_scaled = int(round(sum(m.idle_kw for m in machines) * power_scale))
    cap_scaled = int(round(kw_cap * power_scale))
    avail_cap_scaled = cap_scaled - total_idle_scaled
    if avail_cap_scaled < 0:
        return None

    ops_by_job: Dict[str, List[Operation]] = {}
    for o in operations:
        ops_by_job.setdefault(o.job_id, []).append(o)
    for j_id in ops_by_job:
        ops_by_job[j_id].sort(key=lambda x: x.op_index)

    starts: Dict[Tuple[str, int], cp_model.IntVar] = {}
    ends: Dict[Tuple[str, int], cp_model.IntVar] = {}
    machine_intervals: Dict[str, List[cp_model.IntervalVar]] = {m.machine_id: [] for m in machines}
    cum_intervals: List[cp_model.IntervalVar] = []
    cum_demands: List[int] = []

    for job in jobs:
        j_ops = ops_by_job[job.job_id]
        rem_after = [0] * len(j_ops)
        for i in range(len(j_ops) - 2, -1, -1):
            rem_after[i] = rem_after[i + 1] + j_ops[i + 1].duration_slots

        prev_end = None
        min_start = job.release_slot
        for i, op in enumerate(j_ops):
            dur = op.duration_slots
            max_start = horizon_slots - dur - rem_after[i]
            if max_start < min_start:
                return None

            s_var = model.NewIntVar(min_start, max_start, f"s_{op.job_id}_{op.op_index}")
            e_var = model.NewIntVar(min_start + dur, horizon_slots - rem_after[i], f"e_{op.job_id}_{op.op_index}")
            iv = model.NewIntervalVar(s_var, dur, e_var, f"iv_{op.job_id}_{op.op_index}")

            starts[(op.job_id, op.op_index)] = s_var
            ends[(op.job_id, op.op_index)] = e_var
            machine_intervals[op.machine_id].append(iv)

            if prev_end is not None:
                model.Add(s_var >= prev_end)
            prev_end = e_var
            min_start += dur

            m = m_map[op.machine_id]
            inc_proc_scaled = int(round((m.processing_kw - m.idle_kw) * power_scale))
            spike_scaled = int(round(m.startup_spike_kw * power_scale))

            if inc_proc_scaled > 0:
                cum_intervals.append(iv)
                cum_demands.append(inc_proc_scaled)
            if spike_scaled > 0:
                spike_end = model.NewIntVar(min_start - dur + 1, max_start + 1, f"se_{op.job_id}_{op.op_index}")
                spike_iv = model.NewIntervalVar(s_var, 1, spike_end, f"siv_{op.job_id}_{op.op_index}")
                cum_intervals.append(spike_iv)
                cum_demands.append(spike_scaled)

    for m_id, ivs in machine_intervals.items():
        if len(ivs) > 1:
            model.AddNoOverlap(ivs)

    avail_peak_var = None
    if variable_peak_cap:
        min_req_scaled = int(round((min_feasible_kw_cap(machines) - sum(m.idle_kw for m in machines)) * power_scale))
        avail_peak_var = model.NewIntVar(min(min_req_scaled, avail_cap_scaled), avail_cap_scaled, "avail_peak_scaled")
        model.AddCumulative(cum_intervals, cum_demands, avail_peak_var)
    else:
        model.AddCumulative(cum_intervals, cum_demands, avail_cap_scaled)

    weighted_tard_terms = []
    for job in jobs:
        last_op = ops_by_job[job.job_id][-1]
        last_end = ends[(job.job_id, last_op.op_index)]
        tard = model.NewIntVar(0, max(0, horizon_slots - job.due_slot), f"tard_{job.job_id}")
        model.Add(tard >= last_end - job.due_slot)
        weighted_tard_terms.append(job.weight * tard)

    total_weighted_tard = sum(weighted_tard_terms)
    return model, starts, ends, total_weighted_tard, ops_by_job, avail_peak_var


def _configure_solver(
    random_seed: int,
    num_workers: int,
    max_deterministic_time: float,
) -> cp_model.CpSolver:
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = int(num_workers)
    solver.parameters.random_seed = int(random_seed)
    solver.parameters.max_deterministic_time = float(max_deterministic_time)
    return solver


def solve_cpsat(
    machines: List[Machine],
    jobs: List[Job],
    operations: List[Operation],
    tariff: TariffConfig,
    kw_cap: float,
    horizon_slots: int = 288,
    use_price: bool = True,
    optimize_peak_demand: Optional[bool] = None,
    random_seed: int = 42,
    num_workers: int = 1,
    max_deterministic_time: float = 5.0,
    warm_start_ops: Optional[List[ScheduledOp]] = None,
    stage_a_result: Optional[ScheduleResult] = None,
    peak_floor_kw: float = 0.0,
) -> ScheduleResult:
    """
    Solve with OR-Tools CP-SAT.
    - use_price=False: minimize weighted tardiness only; status is "tardiness-optimal" if proven.
    - use_price=True: lexicographic — Stage A minimizes weighted tardiness, Stage B fixes
      weighted tardiness <= best_tardiness and minimizes exact TOU/spot energy cost plus
      (when optimize_peak_demand is enabled and demand_charge_mode == "measured_peak")
      the measured 15-minute peak-kW demand charge via variable AddCumulative capacity.
    """
    t0 = time.perf_counter()
    use_peak_obj = (
        optimize_peak_demand
        if optimize_peak_demand is not None
        else (use_price and tariff.demand_charge_mode == "measured_peak")
    )
    if not use_price:
        method_name = "CP-SAT (Price-Blind)"
    elif use_peak_obj:
        method_name = "CP-SAT (TOU + Peak Demand)"
    else:
        method_name = "CP-SAT (TOU-Only)"

    if kw_cap + 1e-6 < min_feasible_kw_cap(machines):
        return evaluate_schedule(
            method=method_name,
            status="infeasible",
            is_proven_optimal=False,
            solve_time_s=time.perf_counter() - t0,
            kw_cap=kw_cap,
            horizon_slots=horizon_slots,
            machines=machines,
            jobs=jobs,
            scheduled_ops=[],
            tariff=tariff,
        )

    if use_price and stage_a_result is not None:
        if stage_a_result.status == "infeasible":
            return evaluate_schedule(
                method=method_name,
                status="infeasible",
                is_proven_optimal=False,
                solve_time_s=time.perf_counter() - t0,
                kw_cap=kw_cap,
                horizon_slots=horizon_slots,
                machines=machines,
                jobs=jobs,
                scheduled_ops=[],
                tariff=tariff,
            )
        best_wt = stage_a_result.total_weighted_tardiness
        stage_a_optimal = stage_a_result.status == "tardiness-optimal"
        stage_a_starts = {(op.job_id, op.op_index): op.start_slot for op in stage_a_result.scheduled_ops}
    else:
        built = _build_base_cpsat_model(machines, jobs, operations, kw_cap, horizon_slots, variable_peak_cap=False)
        if built is None:
            return evaluate_schedule(
                method=method_name,
                status="infeasible",
                is_proven_optimal=False,
                solve_time_s=time.perf_counter() - t0,
                kw_cap=kw_cap,
                horizon_slots=horizon_slots,
                machines=machines,
                jobs=jobs,
                scheduled_ops=[],
                tariff=tariff,
            )

        model_a, starts_a, ends_a, total_wt_a, _, _ = built
        if warm_start_ops:
            for sop in warm_start_ops:
                key = (sop.job_id, sop.op_index)
                if key in starts_a:
                    model_a.AddHint(starts_a[key], sop.start_slot)

        model_a.Minimize(total_wt_a)
        solver_a = _configure_solver(random_seed, num_workers, max_deterministic_time)
        status_a = solver_a.Solve(model_a)

        if status_a not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return evaluate_schedule(
                method=method_name,
                status="infeasible",
                is_proven_optimal=False,
                solve_time_s=time.perf_counter() - t0,
                kw_cap=kw_cap,
                horizon_slots=horizon_slots,
                machines=machines,
                jobs=jobs,
                scheduled_ops=[],
                tariff=tariff,
            )

        best_wt = int(round(solver_a.ObjectiveValue()))
        stage_a_optimal = status_a == cp_model.OPTIMAL
        stage_a_starts = {k: int(solver_a.Value(v)) for k, v in starts_a.items()}

    if not use_price:
        scheduled = [
            ScheduledOp(
                job_id=o.job_id,
                op_index=o.op_index,
                machine_id=o.machine_id,
                start_slot=stage_a_starts[(o.job_id, o.op_index)],
                end_slot=stage_a_starts[(o.job_id, o.op_index)] + o.duration_slots,
            )
            for o in operations
        ]
        label = "tardiness-optimal" if stage_a_optimal else "tardiness-feasible"
        return evaluate_schedule(
            method=method_name,
            status=label,
            is_proven_optimal=stage_a_optimal,
            solve_time_s=time.perf_counter() - t0,
            kw_cap=kw_cap,
            horizon_slots=horizon_slots,
            machines=machines,
            jobs=jobs,
            scheduled_ops=scheduled,
            tariff=tariff,
        )

    # Stage B: exact incremental energy cost (+ optional measured peak-kW demand charge)
    power_scale = 10
    demand_rate = effective_demand_rate_per_kw(tariff, horizon_slots) if use_peak_obj else 0.0
    need_var_peak = use_peak_obj and demand_rate > 0.0

    built_b = _build_base_cpsat_model(
        machines, jobs, operations, kw_cap, horizon_slots,
        power_scale=power_scale, variable_peak_cap=need_var_peak,
    )
    assert built_b is not None
    model_b, starts_b, ends_b, total_wt_b, _, avail_peak_var = built_b
    model_b.Add(total_wt_b <= best_wt)

    rate_per_kwh, _ = build_slot_tariff_arrays(tariff, horizon_slots)
    hours_per_slot = tariff.slot_minutes / 60.0
    slot_price_per_kw = rate_per_kwh * hours_per_slot
    prefix_price = np.concatenate([[0.0], np.cumsum(slot_price_per_kw)])

    m_map = {m.machine_id: m for m in machines}
    cost_scale = 10000  # 0.0001 currency units (exact for EUR/kWh with 4-6 decimals)
    op_cost_vars = []

    for o in operations:
        m = m_map[o.machine_id]
        dur = o.duration_slots
        inc_proc = m.processing_kw - m.idle_kw
        spike = m.startup_spike_kw
        s_var = starts_b[(o.job_id, o.op_index)]

        max_s = horizon_slots - dur
        table = [
            int(
                round(
                    (inc_proc * (prefix_price[s + dur] - prefix_price[s]) + spike * slot_price_per_kw[s])
                    * cost_scale
                )
            )
            for s in range(max_s + 1)
        ]
        c_var = model_b.NewIntVar(min(table), max(table), f"cost_{o.job_id}_{o.op_index}")
        model_b.AddElement(s_var, table, c_var)
        op_cost_vars.append(c_var)
        model_b.AddHint(s_var, stage_a_starts[(o.job_id, o.op_index)])

    objective_terms = list(op_cost_vars)
    if need_var_peak and avail_peak_var is not None:
        # avail_peak_var is in (1/power_scale) kW units -> weight per unit = demand_rate / power_scale * cost_scale
        peak_coeff = int(round((demand_rate / power_scale) * cost_scale))
        billed = avail_peak_var
        if peak_floor_kw > 0:
            # Peak already incurred earlier in the billing month costs nothing extra to reach again
            idle_scaled = int(round(sum(m.idle_kw for m in machines) * power_scale))
            floor = int(round(peak_floor_kw * power_scale)) - idle_scaled
            top = int(round(kw_cap * power_scale)) - idle_scaled
            billed = model_b.NewIntVar(0, max(top, floor), "billed_peak")
            model_b.AddMaxEquality(billed, [avail_peak_var, model_b.NewConstant(floor)])
        objective_terms.append(peak_coeff * billed)

        # Warm-start avail_peak_var from Stage A's schedule
        stage_a_ops = [
            ScheduledOp(o.job_id, o.op_index, o.machine_id, stage_a_starts[(o.job_id, o.op_index)], stage_a_starts[(o.job_id, o.op_index)] + o.duration_slots)
            for o in operations
        ]
        stage_a_peak_kw = float(np.max(compute_load_profile(machines, stage_a_ops, horizon_slots)["total_kw"]))
        total_idle_kw = sum(m.idle_kw for m in machines)
        model_b.AddHint(avail_peak_var, int(round((stage_a_peak_kw - total_idle_kw) * power_scale)))

    model_b.Minimize(sum(objective_terms))
    solver_b = _configure_solver(random_seed, num_workers, max_deterministic_time)
    status_b = solver_b.Solve(model_b)

    if status_b not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        scheduled = [
            ScheduledOp(
                job_id=o.job_id,
                op_index=o.op_index,
                machine_id=o.machine_id,
                start_slot=stage_a_starts[(o.job_id, o.op_index)],
                end_slot=stage_a_starts[(o.job_id, o.op_index)] + o.duration_slots,
            )
            for o in operations
        ]
        return evaluate_schedule(
            method=method_name,
            status="feasible",
            is_proven_optimal=False,
            solve_time_s=time.perf_counter() - t0,
            kw_cap=kw_cap,
            horizon_slots=horizon_slots,
            machines=machines,
            jobs=jobs,
            scheduled_ops=scheduled,
            tariff=tariff,
        )

    stage_b_optimal = status_b == cp_model.OPTIMAL
    both_optimal = stage_a_optimal and stage_b_optimal
    scheduled = [
        ScheduledOp(
            job_id=o.job_id,
            op_index=o.op_index,
            machine_id=o.machine_id,
            start_slot=int(solver_b.Value(starts_b[(o.job_id, o.op_index)])),
            end_slot=int(solver_b.Value(ends_b[(o.job_id, o.op_index)])),
        )
        for o in operations
    ]
    return evaluate_schedule(
        method=method_name,
        status="optimal" if both_optimal else "feasible",
        is_proven_optimal=both_optimal,
        solve_time_s=time.perf_counter() - t0,
        kw_cap=kw_cap,
        horizon_slots=horizon_slots,
        machines=machines,
        jobs=jobs,
        scheduled_ops=scheduled,
        tariff=tariff,
    )


def solve_cpsat_price_blind_multiseed(
    machines: List[Machine],
    jobs: List[Job],
    operations: List[Operation],
    tariff: TariffConfig,
    kw_cap: float,
    horizon_slots: int = 288,
    seeds: Sequence[int] = DEFAULT_BLIND_SEEDS,
    num_workers: int = 1,
    max_deterministic_time: float = 5.0,
    warm_start_ops: Optional[List[ScheduledOp]] = None,
) -> MultiSeedBlindResult:
    runs = [
        solve_cpsat(
            machines=machines,
            jobs=jobs,
            operations=operations,
            tariff=tariff,
            kw_cap=kw_cap,
            horizon_slots=horizon_slots,
            use_price=False,
            random_seed=s,
            num_workers=num_workers,
            max_deterministic_time=max_deterministic_time,
            warm_start_ops=warm_start_ops,
        )
        for s in seeds
    ]
    feasible_runs = [r for r in runs if r.status != "infeasible"]
    n_infeasible = len(runs) - len(feasible_runs)
    n_not_opt = sum(1 for r in feasible_runs if r.status != "tardiness-optimal")

    if not feasible_runs:
        return MultiSeedBlindResult(
            seeds=tuple(seeds),
            runs=runs,
            representative=runs[0],
            status="infeasible",
            all_tardiness_optimal=False,
            n_not_proven_optimal=0,
            n_infeasible=n_infeasible,
            mean_energy_cost_bdt=float("nan"),
            min_energy_cost_bdt=float("nan"),
            max_energy_cost_bdt=float("nan"),
            mean_peak_window_kwh=float("nan"),
            mean_peak_kw=float("nan"),
            mean_late_jobs=-1.0,
            mean_total_tardiness_slots=-1.0,
            mean_weighted_tardiness=-1.0,
            mean_prorated_demand_charge=float("nan"),
            mean_monthly_demand_charge=float("nan"),
            mean_total_bill_objective=float("nan"),
        )

    costs = [r.energy_cost_bdt for r in feasible_runs]
    all_opt = (n_infeasible == 0) and (n_not_opt == 0)
    status = "tardiness-optimal" if all_opt else "tardiness-feasible"

    return MultiSeedBlindResult(
        seeds=tuple(seeds),
        runs=runs,
        representative=feasible_runs[0],
        status=status,
        all_tardiness_optimal=all_opt,
        n_not_proven_optimal=n_not_opt,
        n_infeasible=n_infeasible,
        mean_energy_cost_bdt=float(np.mean(costs)),
        min_energy_cost_bdt=float(np.min(costs)),
        max_energy_cost_bdt=float(np.max(costs)),
        mean_peak_window_kwh=float(np.mean([r.peak_window_kwh for r in feasible_runs])),
        mean_peak_kw=float(np.mean([r.peak_kw for r in feasible_runs])),
        mean_late_jobs=float(np.mean([r.late_jobs for r in feasible_runs])),
        mean_total_tardiness_slots=float(np.mean([r.total_tardiness_slots for r in feasible_runs])),
        mean_weighted_tardiness=float(np.mean([r.total_weighted_tardiness for r in feasible_runs])),
        mean_prorated_demand_charge=float(np.mean([r.prorated_demand_charge for r in feasible_runs])),
        mean_monthly_demand_charge=float(np.mean([r.monthly_demand_charge_bdt for r in feasible_runs])),
        mean_total_bill_objective=float(np.mean([r.total_bill_objective for r in feasible_runs])),
    )


def solve_asap(
    machines: List[Machine],
    jobs: List[Job],
    operations: List[Operation],
    tariff: TariffConfig,
    kw_cap: float,
    horizon_slots: int,
    max_weighted_tardiness: int,
    warm_start_ops: Optional[List[ScheduledOp]] = None,
    random_seed: int = 42,
    max_deterministic_time: float = 5.0,
) -> ScheduleResult:
    """
    Price-blind "start as early as possible" baseline: among schedules within the tardiness limit,
    minimize the sum of operation start slots. Unlike a tardiness-only solve, which may return any
    of many equally good schedules, this states how the shop behaves when it ignores prices.
    """
    t0 = time.perf_counter()
    built = _build_base_cpsat_model(machines, jobs, operations, kw_cap, horizon_slots)
    status = cp_model.INFEASIBLE
    if built is not None:
        model, starts, _, total_wt, _, _ = built
        model.Add(total_wt <= max_weighted_tardiness)
        for sop in warm_start_ops or []:
            model.AddHint(starts[(sop.job_id, sop.op_index)], sop.start_slot)
        model.Minimize(sum(starts.values()))
        solver = _configure_solver(random_seed, 1, max_deterministic_time)
        status = solver.Solve(model)

    scheduled: List[ScheduledOp] = []
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for o in operations:
            s = int(solver.Value(starts[(o.job_id, o.op_index)]))
            scheduled.append(ScheduledOp(o.job_id, o.op_index, o.machine_id, s, s + o.duration_slots))
    label = {cp_model.OPTIMAL: "optimal", cp_model.FEASIBLE: "feasible"}.get(status, "infeasible")
    return evaluate_schedule(
        method="Start-Early (price-blind)",
        status=label,
        is_proven_optimal=label == "optimal",
        solve_time_s=time.perf_counter() - t0,
        kw_cap=kw_cap,
        horizon_slots=horizon_slots,
        machines=machines,
        jobs=jobs,
        scheduled_ops=scheduled,
        tariff=tariff,
    )
