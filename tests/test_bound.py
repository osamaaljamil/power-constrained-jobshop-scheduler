"""The lower bound must never exceed a real schedule, and the start-early baseline must be valid."""

from pathlib import Path

from src.bound import cost_lower_bound
from src.costing import validate_schedule_independently
from src.data import Job, Machine, Operation, generate_controlled_dataset, load_tariff
from src.solver import solve_asap, solve_cpsat, solve_edd

ROOT = Path(__file__).resolve().parents[1]


def test_bound_matches_hand_computed_optimum():
    tariff = load_tariff(ROOT / "config" / "tariff_bd_tou.json")
    machines = [Machine("M1", "Press", 0.0, 10.0, 0.0, "test")]
    jobs = [Job("J1", "Part", 1, 0, 96)]
    ops = [Operation("J1", 0, "M1", 4)]
    # One hour at 10 kW, placed off-peak: 10 kWh * 11.47
    bound = cost_lower_bound(machines, jobs, ops, tariff, 10.0, 96, 0, max_deterministic_time=5.0)
    assert abs(bound.lower_bound - 114.7) < 0.01


def test_bound_and_start_early_baseline_on_generated_instance():
    tariff = load_tariff(ROOT / "config" / "tariff_eu_delu.json")
    machines, jobs, ops, _ = generate_controlled_dataset(seed=1001, target_bottleneck_util=0.4)
    edd = solve_edd(machines, jobs, ops, tariff, kw_cap=120.0)
    h = edd.horizon_slots
    aware = solve_cpsat(machines, jobs, ops, tariff, kw_cap=120.0, horizon_slots=h,
                        max_deterministic_time=2.0, warm_start_ops=edd.scheduled_ops)
    bound = cost_lower_bound(machines, jobs, ops, tariff, 120.0, h, aware.total_weighted_tardiness,
                             hint=aware.scheduled_ops, max_deterministic_time=5.0)
    assert 0 < bound.lower_bound <= aware.total_bill_objective
    asap = solve_asap(machines, jobs, ops, tariff, 120.0, h, aware.total_weighted_tardiness,
                      warm_start_ops=aware.scheduled_ops, max_deterministic_time=2.0)
    assert asap.total_weighted_tardiness <= aware.total_weighted_tardiness
    assert validate_schedule_independently(machines, jobs, ops, asap.scheduled_ops, 120.0, h) == []


def test_peak_floor_and_price_offset():
    tariff = load_tariff(ROOT / "config" / "tariff_eu_delu_nov2026.json")
    from dataclasses import replace
    from src.costing import build_slot_tariff_arrays
    two_days, _ = build_slot_tariff_arrays(tariff, 192)
    second_day, _ = build_slot_tariff_arrays(replace(tariff, price_offset_slots=96), 96)
    assert (two_days[96:] == second_day).all()
    machines, jobs, ops, _ = generate_controlled_dataset(seed=1001, target_bottleneck_util=0.4)
    aware = solve_cpsat(machines, jobs, ops, tariff, 120.0, 288, max_deterministic_time=2.0, peak_floor_kw=119.0)
    assert aware.status != "infeasible"
    assert validate_schedule_independently(machines, jobs, ops, aware.scheduled_ops, 120.0, 288) == []
