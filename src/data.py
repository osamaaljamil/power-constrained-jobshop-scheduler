"""Data structures, synthetic auto-parts cell generators, and CSV/config I/O (Stage 1 & Stage 2)."""

from dataclasses import dataclass, replace
from pathlib import Path
import json
import random
from typing import Dict, List, Optional, Tuple
import pandas as pd


VALID_SOURCE_LABELS = ("official", "measured", "datasheet", "public dataset", "third-party", "assumed")


@dataclass(frozen=True)
class Machine:
    machine_id: str
    name: str
    idle_kw: float
    processing_kw: float
    startup_spike_kw: float
    data_status: str = "unverified"
    source: str = "Synthetic auto-parts cell placeholder"
    source_label: str = "assumed"


@dataclass(frozen=True)
class Operation:
    job_id: str
    op_index: int
    machine_id: str
    duration_slots: int


@dataclass(frozen=True)
class Job:
    job_id: str
    part_name: str
    weight: int
    release_slot: int
    due_slot: int


@dataclass(frozen=True)
class TariffConfig:
    currency: str
    verified: bool
    slot_minutes: int
    peak_start_hour: int
    peak_end_hour: int
    peak_rate_per_kwh: float
    off_peak_rate_per_kwh: float
    demand_charge_per_kw_month: float
    sanctioned_load_kw: float
    # Stage 2 extensions (optional, backward compatible with Stage 1 configs)
    price_csv: Optional[str] = None
    price_column: str = "price_eur_per_kwh"
    price_unit: str = "per_kwh"  # "per_kwh" or "per_mwh"
    price_csv_granularity_minutes: int = 60
    demand_charge_mode: str = "sanctioned_fixed"  # "sanctioned_fixed" or "measured_peak"
    prorate_demand_charge: bool = True
    data_source: str = "unverified_placeholder"
    config_base_dir: Optional[str] = None
    spread_multiplier: float = 1.0
    price_offset_slots: int = 0  # first slot of this horizon within the price CSV
    power_factor: float = 1.0
    power_factor_label: str = "assumed"
    source: str = "Unverified placeholder"
    source_label: str = "assumed"
    demand_charge_source: str = "Unverified placeholder"
    demand_charge_label: str = "assumed"
    sanctioned_load_source: str = "Assumed plant contract"
    sanctioned_load_label: str = "assumed"


def default_machines() -> List[Machine]:
    """Return the 3 auto-parts cell machines with ASSUMED placeholder power values."""
    return [
        Machine(
            machine_id="M1",
            name="Induction Heater",
            idle_kw=3.0,
            processing_kw=45.0,
            startup_spike_kw=15.0,
            data_status="unverified",
            source="Assumed 3-machine auto-parts cell placeholder (idle/processing/startup kW)",
            source_label="assumed",
        ),
        Machine(
            machine_id="M2",
            name="Heat-Treatment Furnace",
            idle_kw=8.0,
            processing_kw=35.0,
            startup_spike_kw=12.0,
            data_status="unverified",
            source="Assumed 3-machine auto-parts cell placeholder (idle/processing/startup kW)",
            source_label="assumed",
        ),
        Machine(
            machine_id="M3",
            name="CNC Machining Center",
            idle_kw=2.0,
            processing_kw=18.0,
            startup_spike_kw=6.0,
            data_status="unverified",
            source="Assumed 3-machine auto-parts cell placeholder (idle/processing/startup kW)",
            source_label="assumed",
        ),
    ]


def load_tariff(path: str | Path) -> TariffConfig:
    p = Path(path).resolve()
    with open(p, "r", encoding="utf-8") as f:
        raw = json.load(f)
    pf = float(raw.get("power_factor", 1.0))
    if not (0.0 < pf <= 1.0):
        raise ValueError(f"power_factor must be in (0, 1], got {pf}")
    return TariffConfig(
        currency=str(raw["currency"]),
        verified=bool(raw["verified"]),
        slot_minutes=int(raw["slot_minutes"]),
        peak_start_hour=int(raw.get("peak_start_hour", 17)),
        peak_end_hour=int(raw.get("peak_end_hour", 23)),
        peak_rate_per_kwh=float(raw.get("peak_rate_per_kwh", 0.0)),
        off_peak_rate_per_kwh=float(raw.get("off_peak_rate_per_kwh", 0.0)),
        demand_charge_per_kw_month=float(raw["demand_charge_per_kw_month"]),
        sanctioned_load_kw=float(raw["sanctioned_load_kw"]),
        price_csv=raw.get("price_csv"),
        price_column=str(raw.get("price_column", "price_eur_per_kwh")),
        price_unit=str(raw.get("price_unit", "per_kwh")),
        price_csv_granularity_minutes=int(raw.get("price_csv_granularity_minutes", 60)),
        demand_charge_mode=str(raw.get("demand_charge_mode", "sanctioned_fixed")),
        prorate_demand_charge=bool(raw.get("prorate_demand_charge", True)),
        data_source=str(raw.get("data_source", "unverified_placeholder")),
        config_base_dir=str(p.parents[1]) if len(p.parents) > 1 else str(p.parent),
        spread_multiplier=float(raw.get("spread_multiplier", 1.0)),
        power_factor=float(raw.get("power_factor", 1.0)),
        power_factor_label=str(raw.get("power_factor_label", "assumed")),
        source=str(raw.get("source", raw.get("data_source", "Unverified placeholder"))),
        source_label=str(raw.get("source_label", "assumed")),
        demand_charge_source=str(raw.get("demand_charge_source", "Unverified placeholder")),
        demand_charge_label=str(raw.get("demand_charge_label", "assumed")),
        sanctioned_load_source=str(raw.get("sanctioned_load_source", "Assumed plant contract")),
        sanctioned_load_label=str(raw.get("sanctioned_load_label", "assumed")),
    )


def with_sensitivity_overrides(
    tariff: TariffConfig,
    demand_charge_per_kw_month: Optional[float] = None,
    spread_multiplier: Optional[float] = None,
) -> TariffConfig:
    """Return a copy of TariffConfig with optional demand-charge or spread overrides."""
    updates = {}
    if demand_charge_per_kw_month is not None:
        if demand_charge_per_kw_month < 0:
            raise ValueError("demand_charge_per_kw_month must be >= 0")
        updates["demand_charge_per_kw_month"] = float(demand_charge_per_kw_month)
    if spread_multiplier is not None:
        if spread_multiplier < 0:
            raise ValueError("spread_multiplier must be >= 0")
        updates["spread_multiplier"] = float(spread_multiplier)
    return replace(tariff, **updates) if updates else tariff


PART_NAMES = [
    "Drive Shaft",
    "Gear Blank",
    "Axle Hub",
    "Camshaft",
    "Crank Pin",
    "Wheel Hub",
    "Bevel Pinion",
    "Clutch Flange",
    "Front Spindle",
    "Connecting Rod",
]

DEFAULT_ROUTINGS = [
    ["M1", "M2", "M3"],
    ["M1", "M3", "M2"],
    ["M1", "M2", "M3"],
    ["M3", "M1", "M2"],
    ["M1", "M2", "M3"],
    ["M2", "M3", "M1"],
    ["M1", "M2", "M3"],
    ["M1", "M3", "M2"],
    ["M3", "M2", "M1"],
    ["M1", "M2", "M3"],
]


def _allocate_integer_durations(
    rng: random.Random,
    n_jobs: int,
    target_total: int,
    min_dur: int = 2,
    max_dur: int = 36,
) -> List[int]:
    raw = [rng.uniform(0.65, 1.35) for _ in range(n_jobs)]
    scale = target_total / sum(raw)
    durs = [max(min_dur, min(max_dur, int(round(x * scale)))) for x in raw]
    diff = target_total - sum(durs)
    step = 1 if diff > 0 else -1
    indices = list(range(n_jobs))
    while diff != 0:
        rng.shuffle(indices)
        changed = False
        for i in indices:
            if diff == 0:
                break
            cand = durs[i] + step
            if min_dur <= cand <= max_dur:
                durs[i] = cand
                diff -= step
                changed = True
        if not changed:
            break
    return durs


def generate_controlled_dataset(
    seed: int,
    target_bottleneck_util: float = 0.60,
    horizon_days: int = 3,
    slot_minutes: int = 15,
    due_date_slack_factor: float = 2.0,
) -> Tuple[List[Machine], List[Job], List[Operation], Dict[str, float]]:
    rng = random.Random(seed)
    machines = default_machines()
    slots_per_day = (24 * 60) // slot_minutes
    base_horizon = horizon_days * slots_per_day
    n_jobs = len(PART_NAMES)

    bn_slots = int(round(target_bottleneck_util * base_horizon))
    m2_slots = min(bn_slots, max(n_jobs * 2, int(round(bn_slots * rng.uniform(0.78, 0.92)))))
    m3_slots = min(bn_slots, max(n_jobs * 2, int(round(bn_slots * rng.uniform(0.68, 0.85)))))

    durs_by_machine = {
        "M1": _allocate_integer_durations(rng, n_jobs, bn_slots, min_dur=2, max_dur=40),
        "M2": _allocate_integer_durations(rng, n_jobs, m2_slots, min_dur=2, max_dur=36),
        "M3": _allocate_integer_durations(rng, n_jobs, m3_slots, min_dur=2, max_dur=36),
    }

    jobs: List[Job] = []
    operations: List[Operation] = []

    raw_jobs = []
    for idx, part in enumerate(PART_NAMES):
        job_id = f"J{idx + 1:02d}"
        weight = rng.choice([1, 1, 2, 2, 3])
        routing = DEFAULT_ROUTINGS[idx]
        op_durs = [durs_by_machine[m_id][idx] for m_id in routing]
        total_proc = sum(op_durs)

        max_rel = max(0, base_horizon - int(round(due_date_slack_factor * total_proc)))
        rel_upper = min(max_rel, int(round(0.60 * base_horizon)))
        release_slot = rng.randint(0, max(0, rel_upper))
        due_slot = min(base_horizon, release_slot + int(round(due_date_slack_factor * total_proc)))
        due_slot = max(due_slot, min(base_horizon, release_slot + total_proc))

        raw_jobs.append((job_id, part, weight, release_slot, due_slot, routing, op_durs))

    max_due_idx = max(range(n_jobs), key=lambda i: raw_jobs[i][4])
    if raw_jobs[max_due_idx][4] < base_horizon:
        j_id, part, w, rel, _, routing, op_durs = raw_jobs[max_due_idx]
        raw_jobs[max_due_idx] = (j_id, part, w, rel, base_horizon, routing, op_durs)

    for j_id, part, w, rel, due, routing, op_durs in raw_jobs:
        jobs.append(Job(job_id=j_id, part_name=part, weight=w, release_slot=rel, due_slot=due))
        for op_i, (m_id, dur) in enumerate(zip(routing, op_durs)):
            operations.append(Operation(job_id=j_id, op_index=op_i, machine_id=m_id, duration_slots=dur))

    last_due = max(j.due_slot for j in jobs)
    machine_totals = {
        m.machine_id: sum(o.duration_slots for o in operations if o.machine_id == m.machine_id)
        for m in machines
    }
    actual_bn_util = max(machine_totals.values()) / last_due

    meta = {
        "seed": seed,
        "target_bottleneck_util": target_bottleneck_util,
        "actual_bottleneck_util": actual_bn_util,
        "last_due_slot": last_due,
        "M1_slots": machine_totals["M1"],
        "M2_slots": machine_totals["M2"],
        "M3_slots": machine_totals["M3"],
    }
    return machines, jobs, operations, meta


def save_dataset_to_csv(
    output_dir: str | Path,
    machines: List[Machine],
    jobs: List[Job],
    operations: List[Operation],
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([m.__dict__ for m in machines]).to_csv(out / "machines.csv", index=False)
    pd.DataFrame([j.__dict__ for j in jobs]).to_csv(out / "jobs.csv", index=False)
    pd.DataFrame([o.__dict__ for o in operations]).to_csv(out / "operations.csv", index=False)


def load_dataset_from_csv(data_dir: str | Path) -> Tuple[List[Machine], List[Job], List[Operation]]:
    d = Path(data_dir)
    m_df = pd.read_csv(d / "machines.csv")
    j_df = pd.read_csv(d / "jobs.csv")
    o_df = pd.read_csv(d / "operations.csv")

    machines = [
        Machine(
            machine_id=str(r.machine_id),
            name=str(r.name),
            idle_kw=float(r.idle_kw),
            processing_kw=float(r.processing_kw),
            startup_spike_kw=float(r.startup_spike_kw),
            data_status=str(r.data_status),
            source=str(getattr(r, "source", "Unverified placeholder")),
            source_label=str(getattr(r, "source_label", "assumed")),
        )
        for r in m_df.itertuples(index=False)
    ]
    jobs = [
        Job(
            job_id=str(r.job_id),
            part_name=str(r.part_name),
            weight=int(r.weight),
            release_slot=int(r.release_slot),
            due_slot=int(r.due_slot),
        )
        for r in j_df.itertuples(index=False)
    ]
    operations = [
        Operation(
            job_id=str(r.job_id),
            op_index=int(r.op_index),
            machine_id=str(r.machine_id),
            duration_slots=int(r.duration_slots),
        )
        for r in o_df.itertuples(index=False)
    ]
    return machines, jobs, operations
