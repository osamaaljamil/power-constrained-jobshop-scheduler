"""Stage 2 tests: real hourly CSV expansion, hand-solved peak-demand optimum, and determinism."""

from pathlib import Path
import tempfile
import pandas as pd

from src.data import Machine, Job, Operation, TariffConfig, generate_controlled_dataset, load_tariff
from src.costing import build_slot_tariff_arrays, validate_schedule_independently
from src.solver import solve_edd, solve_cpsat


def test_real_delu_hourly_csv_expansion():
    root = Path(__file__).resolve().parents[1]
    tariff = load_tariff(root / "config" / "tariff_eu_delu.json")
    rates, is_peak = build_slot_tariff_arrays(tariff, horizon_slots=288)
    assert len(rates) == 288
    assert len(is_peak) == 288
    # First 4 quarter-hours must equal the first hourly CSV row (0.172408 EUR/kWh)
    assert abs(rates[0] - 0.172408) < 1e-6
    assert abs(rates[1] - 0.172408) < 1e-6
    assert abs(rates[2] - 0.172408) < 1e-6
    assert abs(rates[3] - 0.172408) < 1e-6
    # Slot 4 must equal the second hourly CSV row (0.168188 EUR/kWh)
    assert abs(rates[4] - 0.168188) < 1e-6


def test_hand_solved_stage2_hourly_csv_and_peak_demand():
    """
    Hand-solved 2-machine, 2-job, 8-slot (15-min) case with hourly CSV + measured peak-kW demand charge.
    - Hourly CSV: Hour 0 (slots 0..3) = 0.10 EUR/kWh, Hour 1 (slots 4..7) = 0.30 EUR/kWh.
    - M1: idle=2, proc=12 (inc=10), spike=4 -> alone = 4 + 14 = 18 kW.
    - M2: idle=2, proc=10 (inc=8),  spike=2 -> alone = 4 + 10 = 14 kW.
    - Both starting together: 4 + 14 + 10 = 28 kW.
    - Cap = 50 kW (loose), J1 (M1, dur=1, due=4), J2 (M2, dur=1, due=4).
    - Demand charge = 10.0 EUR/kW (full-month ratchet, prorate=False).
    Hand-derived optimum:
    - Stagger J1 and J2 in two different slots inside Hour 0 (slots 0..3):
      * Tardiness = 0
      * Measured Peak kW = 18.0 kW (instead of 28.0 kW if overlapped)
      * Idle energy cost = 4 kW * 0.25h * (4*0.10 + 4*0.30) = 1.60 EUR
      * J1 inc energy = 14 kW * 0.25h * 0.10 = 0.35 EUR
      * J2 inc energy = 10 kW * 0.25h * 0.10 = 0.25 EUR
      * Exact Energy Cost = 2.20 EUR
      * Exact Demand Charge = 18.0 * 10.0 = 180.00 EUR
      * Exact Total Bill Objective = 182.20 EUR
    """
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "tiny_hourly.csv"
        pd.DataFrame({
            "timestamp_utc": ["2026-12-14T00:00:00Z", "2026-12-14T01:00:00Z"],
            "price_eur_per_kwh": [0.10, 0.30],
        }).to_csv(csv_path, index=False)

        tariff = TariffConfig(
            currency="EUR",
            verified=True,
            slot_minutes=15,
            peak_start_hour=17,
            peak_end_hour=23,
            peak_rate_per_kwh=0.30,
            off_peak_rate_per_kwh=0.10,
            demand_charge_per_kw_month=10.0,
            sanctioned_load_kw=50.0,
            price_csv=str(csv_path),
            price_column="price_eur_per_kwh",
            price_unit="per_kwh",
            price_csv_granularity_minutes=60,
            demand_charge_mode="measured_peak",
            prorate_demand_charge=False,
        )
        machines = [
            Machine("M1", "Heater", idle_kw=2.0, processing_kw=12.0, startup_spike_kw=4.0),
            Machine("M2", "CNC", idle_kw=2.0, processing_kw=10.0, startup_spike_kw=2.0),
        ]
        jobs = [
            Job("J1", "A", weight=1, release_slot=0, due_slot=4),
            Job("J2", "B", weight=1, release_slot=0, due_slot=4),
        ]
        ops = [
            Operation("J1", 0, "M1", 1),
            Operation("J2", 0, "M2", 1),
        ]

        res = solve_cpsat(
            machines=machines,
            jobs=jobs,
            operations=ops,
            tariff=tariff,
            kw_cap=50.0,
            horizon_slots=8,
            use_price=True,
            optimize_peak_demand=True,
            random_seed=42,
            num_workers=1,
            max_deterministic_time=5.0,
        )
        assert res.status == "optimal"
        assert res.is_proven_optimal is True
        assert res.total_weighted_tardiness == 0
        assert abs(res.peak_kw - 18.0) < 1e-6
        assert abs(res.energy_cost_bdt - 2.20) < 1e-6
        assert abs(res.monthly_demand_charge_bdt - 180.0) < 1e-6
        assert abs(res.total_bill_objective - 182.20) < 1e-6
        assert validate_schedule_independently(machines, jobs, ops, res.scheduled_ops, 50.0, 8) == []


def test_stage2_peak_demand_determinism():
    root = Path(__file__).resolve().parents[1]
    tariff = load_tariff(root / "config" / "tariff_eu_delu.json")
    machines, jobs, ops, _ = generate_controlled_dataset(seed=1001, target_bottleneck_util=0.40)
    edd = solve_edd(machines, jobs, ops, tariff, kw_cap=120.0)
    h = edd.horizon_slots

    r1 = solve_cpsat(machines, jobs, ops, tariff, kw_cap=120.0, horizon_slots=h, use_price=True, optimize_peak_demand=True, random_seed=42, num_workers=1, max_deterministic_time=3.0)
    r2 = solve_cpsat(machines, jobs, ops, tariff, kw_cap=120.0, horizon_slots=h, use_price=True, optimize_peak_demand=True, random_seed=42, num_workers=1, max_deterministic_time=3.0)
    assert r1.status == r2.status
    assert r1.peak_kw == r2.peak_kw
    assert r1.total_bill_objective == r2.total_bill_objective
    assert r1.scheduled_ops == r2.scheduled_ops
    assert validate_schedule_independently(machines, jobs, ops, r1.scheduled_ops, 120.0, h) == []
