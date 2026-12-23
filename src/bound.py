"""Time-indexed CP-SAT model used to certify how far a price-aware schedule can be from optimal.

One boolean per (operation, start slot). Its linear relaxation is much tighter for time-varying
prices than the interval model in solver.py, so it proves a useful lower bound on the cost.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

from ortools.sat.python import cp_model

from .costing import ScheduledOp, build_slot_tariff_arrays, effective_demand_rate_per_kw
from .data import Job, Machine, Operation, TariffConfig
from .solver import min_feasible_kw_cap

_COST_SCALE = 10000
_POWER_SCALE = 10


@dataclass(frozen=True)
class BoundResult:
    lower_bound: float  # same basis as ScheduleResult.total_bill_objective
    deterministic_time: float

    def gap_pct(self, objective: float) -> float:
        """Largest possible saving still left, as a percentage of the given schedule's cost."""
        return max(0.0, (objective - self.lower_bound) / objective * 100.0)


def cost_lower_bound(
    machines: List[Machine],
    jobs: List[Job],
    operations: List[Operation],
    tariff: TariffConfig,
    kw_cap: float,
    horizon_slots: int,
    max_weighted_tardiness: int,
    hint: Optional[List[ScheduledOp]] = None,
    max_deterministic_time: float = 30.0,
    num_workers: int = 4,
    random_seed: int = 42,
) -> BoundResult:
    """
    Proven lower bound on the cost of ANY feasible schedule whose weighted tardiness is at most
    max_weighted_tardiness. The cost is energy plus, in measured_peak mode, the demand charge
    exactly as evaluate_schedule reports it in total_bill_objective.
    """
    model = cp_model.CpModel()
    m_map = {m.machine_id: m for m in machines}
    job_map = {j.job_id: j for j in jobs}
    rate, _ = build_slot_tariff_arrays(tariff, horizon_slots)
    price = rate * tariff.slot_minutes / 60.0

    ops_by_job: Dict[str, List[Operation]] = {}
    for op in operations:
        ops_by_job.setdefault(op.job_id, []).append(op)

    starts: Dict[tuple, Dict[int, cp_model.IntVar]] = {}
    cost_terms = []
    busy: Dict[tuple, list] = {}
    load: List[list] = [[] for _ in range(horizon_slots)]
    tardiness = []

    for job_id, job_ops in ops_by_job.items():
        job_ops.sort(key=lambda o: o.op_index)
        job = job_map[job_id]
        earliest = job.release_slot
        remaining = sum(o.duration_slots for o in job_ops)
        previous_end = None
        for op in job_ops:
            m = m_map[op.machine_id]
            dur = op.duration_slots
            extra = m.processing_kw - m.idle_kw
            spike = m.startup_spike_kw
            choices = {
                s: model.NewBoolVar(f"x_{job_id}_{op.op_index}_{s}")
                for s in range(earliest, horizon_slots - remaining + 1)
            }
            model.AddExactlyOne(choices.values())
            starts[(job_id, op.op_index)] = choices
            for s, chosen in choices.items():
                cost = extra * price[s : s + dur].sum() + spike * price[s]
                cost_terms.append(int(round(cost * _COST_SCALE)) * chosen)
                for u in range(s, s + dur):
                    busy.setdefault((op.machine_id, u), []).append(chosen)
                    kw = extra + (spike if u == s else 0.0)
                    load[u].append(int(round(kw * _POWER_SCALE)) * chosen)
            start = sum(s * chosen for s, chosen in choices.items())
            if previous_end is not None:
                model.Add(start >= previous_end)
            previous_end = start + dur
            earliest += dur
            remaining -= dur
        late = model.NewIntVar(0, horizon_slots, f"tard_{job_id}")
        model.Add(late >= previous_end - job.due_slot)
        tardiness.append(job.weight * late)

    for slot_choices in busy.values():
        model.AddAtMostOne(slot_choices)

    idle_kw = sum(m.idle_kw for m in machines)
    peak = model.NewIntVar(
        int(round((min_feasible_kw_cap(machines) - idle_kw) * _POWER_SCALE)),
        int(round((kw_cap - idle_kw) * _POWER_SCALE)),
        "peak_above_idle",
    )
    for terms in load:
        if terms:
            model.Add(sum(terms) <= peak)
    model.Add(sum(tardiness) <= max_weighted_tardiness)

    demand_rate = effective_demand_rate_per_kw(tariff, horizon_slots)
    peak_coeff = int(round(demand_rate / _POWER_SCALE * _COST_SCALE))
    model.Minimize(sum(cost_terms) + peak_coeff * peak)

    if hint:
        for sop in hint:
            for s, chosen in starts[(sop.job_id, sop.op_index)].items():
                model.AddHint(chosen, s == sop.start_slot)

    solver = cp_model.CpSolver()
    params = solver.parameters
    params.num_workers = num_workers
    params.interleave_search = True  # keeps multi-worker search reproducible
    params.random_seed = random_seed
    params.max_deterministic_time = max_deterministic_time
    status = solver.Solve(model)
    if status == cp_model.INFEASIBLE:
        raise ValueError("No schedule satisfies the cap, horizon and tardiness limit")

    constant = idle_kw * price.sum() + demand_rate * idle_kw
    # Each rounded coefficient can be off by half a unit, so subtract that margin to stay valid.
    rounding_margin = 0.5 * (len(operations) + int(round((kw_cap - idle_kw) * _POWER_SCALE))) / _COST_SCALE
    bound = solver.BestObjectiveBound() / _COST_SCALE + float(constant) - rounding_margin
    return BoundResult(lower_bound=float(bound), deterministic_time=solver.ResponseProto().deterministic_time)
