"""Independent verification tests, hand-solved tiny case, determinism check, and status label checks."""

from pathlib import Path
import pytest

from src.data import Machine, Job, Operation, TariffConfig, generate_controlled_dataset, load_tariff
from src.costing import ScheduledOp, evaluate_schedule, validate_schedule_independently
from src.solver import solve_edd, solve_cpsat, solve_cpsat_price_blind_multiseed


def _tiny_tariff() -> TariffConfig:
    # Slot 0..1 = hour 0 (off-peak, 10 BDT/kWh), Slot 2..3 = hour 1 (peak, 20 BDT/kWh)
    # Using 30-min slots so 2 slots/hour: hour 0 (slots 0,1) off-peak, hour 1 (slots 2,3) peak, hour 2 (slots 4,5) off-peak
    return TariffConfig(
        currency="BDT",
        verified=False,
        slot_minutes=30,
        peak_start_hour=1,
        peak_end_hour=2,
        peak_rate_per_kwh=20.0,
        off_peak_rate_per_kwh=10.0,
        demand_charge_per_kw_month=90.0,
        sanctioned_load_kw=50.0,
    )


def test_hand_solved_tiny_case():
    """
    Hand-solved 2-machine, 2-job, 6-slot (30-min) case.
    Machines:
      M1: idle=2 kW, proc=12 kW (inc=10), spike=4 kW
      M2: idle=2 kW, proc=10 kW (inc=8),  spike=2 kW
    Total idle = 4 kW.
    Cap = 20 kW (available incremental = 16 kW).
      - M1 alone at start: 4 + 10 + 4 = 18 <= 20 (OK)
      - M2 alone at start: 4 + 8 + 2 = 14 <= 20 (OK)
      - M1 start + M2 running: 4 + 10 + 4 + 8 = 26 > 20 (BLOCKED)
      - M1 running + M2 running (no spikes): 4 + 10 + 8 = 22 > 20 (BLOCKED)
      => At most ONE machine can run at a time!

    Jobs:
      J1 (w=2, release=0, due=4): op0 on M1 (dur=1), op1 on M2 (dur=1)
      J2 (w=1, release=0, due=6): op0 on M1 (dur=1)
    Tariff (30-min slots = 0.5 h/slot):
      Slots 0, 1: 10 BDT/kWh (5 BDT/kW-slot)
      Slots 2, 3: 20 BDT/kWh (10 BDT/kW-slot) -- PEAK
      Slots 4, 5: 10 BDT/kWh (5 BDT/kW-slot)

    Hand-derived optimum:
      1. Zero tardiness is achievable:
         - J1 op0 (M1) at slot 0, J1 op1 (M2) at slot 1 -> J1 finishes at 2 <= due 4 (tard=0).
         - J2 op0 (M1) must avoid peak slots 2, 3 -> place at slot 4 (off-peak) -> finishes at 5 <= due 6 (tard=0).
         (Note: J2 op0 at slot 0, J1 op0 at slot 1, J1 op1 at slot 4 would make J1 finish at 5 > due 4 -> tard=1, worse!)
      2. Exact energy cost over 6 slots:
         - Base idle energy cost (4 kW across 6 slots):
           4 off-peak slots * 4 kW * 0.5h * 10 = 80 BDT
           2 peak slots     * 4 kW * 0.5h * 20 = 80 BDT
           Total idle cost = 160 BDT
         - J1 op0 (M1, slot 0, off-peak): (10 + 4) kW * 0.5h * 10 = 70 BDT
         - J1 op1 (M2, slot 1, off-peak): (8 + 2) kW * 0.5h * 10  = 50 BDT
         - J2 op0 (M1, slot 4, off-peak): (10 + 4) kW * 0.5h * 10 = 70 BDT
         - Exact total optimal energy cost = 160 + 70 + 50 + 70 = 350.00 BDT.
         (If J2 op0 ran in peak slot 2 instead, it would cost 14 * 0.5 * 20 = 140 -> total 420.00 BDT.)
    """
    machines = [
        Machine("M1", "Heater", idle_kw=2.0, processing_kw=12.0, startup_spike_kw=4.0),
        Machine("M2", "CNC", idle_kw=2.0, processing_kw=10.0, startup_spike_kw=2.0),
    ]
    jobs = [
        Job("J1", "Part A", weight=2, release_slot=0, due_slot=4),
        Job("J2", "Part B", weight=1, release_slot=0, due_slot=6),
    ]
    ops = [
        Operation("J1", 0, "M1", 1),
        Operation("J1", 1, "M2", 1),
        Operation("J2", 0, "M1", 1),
    ]
    tariff = _tiny_tariff()

    res = solve_cpsat(
        machines=machines,
        jobs=jobs,
        operations=ops,
        tariff=tariff,
        kw_cap=20.0,
        horizon_slots=6,
        use_price=True,
        random_seed=42,
        num_workers=1,
        max_deterministic_time=5.0,
    )
    assert res.status == "optimal"
    assert res.is_proven_optimal is True
    assert res.total_weighted_tardiness == 0
    assert res.late_jobs == 0
    assert abs(res.energy_cost_bdt - 350.0) < 1e-6
    assert validate_schedule_independently(machines, jobs, ops, res.scheduled_ops, 20.0, 6) == []


def test_independent_validator_catches_all_violations():
    machines = [
        Machine("M1", "Heater", idle_kw=3.0, processing_kw=45.0, startup_spike_kw=15.0),
        Machine("M2", "Furnace", idle_kw=8.0, processing_kw=35.0, startup_spike_kw=12.0),
    ]
    jobs = [Job("J1", "Shaft", weight=1, release_slot=2, due_slot=10)]
    ops = [
        Operation("J1", 0, "M1", 2),
        Operation("J1", 1, "M2", 2),
    ]

    # 1. Release violation (start=0 < release=2)
    bad_rel = [ScheduledOp("J1", 0, "M1", 0, 2), ScheduledOp("J1", 1, "M2", 2, 4)]
    errs = validate_schedule_independently(machines, jobs, ops, bad_rel, 100.0, 12)
    assert any("Release time violation" in e for e in errs)

    # 2. Sequence violation (op1 starts before op0 ends)
    bad_seq = [ScheduledOp("J1", 0, "M1", 2, 4), ScheduledOp("J1", 1, "M2", 3, 5)]
    errs = validate_schedule_independently(machines, jobs, ops, bad_seq, 120.0, 12)
    assert any("Sequence violation" in e for e in errs)

    # 3. kW cap breach (M1 start = 45+15+8 = 68 > 65)
    valid_seq = [ScheduledOp("J1", 0, "M1", 2, 4), ScheduledOp("J1", 1, "M2", 4, 6)]
    errs = validate_schedule_independently(machines, jobs, ops, valid_seq, 65.0, 12)
    assert any("kW cap breach" in e for e in errs)

    # 4. Machine overlap
    jobs2 = [
        Job("J1", "A", weight=1, release_slot=0, due_slot=10),
        Job("J2", "B", weight=1, release_slot=0, due_slot=10),
    ]
    ops2 = [Operation("J1", 0, "M1", 3), Operation("J2", 0, "M1", 3)]
    bad_ov = [ScheduledOp("J1", 0, "M1", 0, 3), ScheduledOp("J2", 0, "M1", 2, 5)]
    errs = validate_schedule_independently(machines, jobs2, ops2, bad_ov, 200.0, 12)
    assert any("Machine overlap" in e for e in errs)


def test_price_blind_status_label_and_determinism():
    tariff = load_tariff(Path(__file__).resolve().parents[1] / "config" / "tariff.json")
    machines, jobs, ops, _ = generate_controlled_dataset(seed=42, target_bottleneck_util=0.60)
    edd = solve_edd(machines, jobs, ops, tariff, kw_cap=95.0)
    horizon = edd.horizon_slots

    # Run price-aware twice at 95 kW with fixed seed & num_workers=1
    r1 = solve_cpsat(machines, jobs, ops, tariff, kw_cap=95.0, horizon_slots=horizon, use_price=True, random_seed=42, num_workers=1, max_deterministic_time=5.0)
    r2 = solve_cpsat(machines, jobs, ops, tariff, kw_cap=95.0, horizon_slots=horizon, use_price=True, random_seed=42, num_workers=1, max_deterministic_time=5.0)
    assert r1.status == r2.status
    assert r1.energy_cost_bdt == r2.energy_cost_bdt
    assert r1.total_weighted_tardiness == r2.total_weighted_tardiness
    assert r1.scheduled_ops == r2.scheduled_ops
    assert validate_schedule_independently(machines, jobs, ops, r1.scheduled_ops, 95.0, horizon) == []

    # Price-blind status must be "tardiness-optimal" (not "optimal")
    blind = solve_cpsat_price_blind_multiseed(machines, jobs, ops, tariff, kw_cap=95.0, horizon_slots=horizon, num_workers=1, max_deterministic_time=5.0)
    assert blind.status in ("tardiness-optimal", "tardiness-feasible")
    for run in blind.runs:
        assert run.status != "optimal"
        assert validate_schedule_independently(machines, jobs, ops, run.scheduled_ops, 95.0, horizon) == []
