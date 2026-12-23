"""Tests for Task 3 data provenance labels, 11 kV MT-3 config, and power-factor demand math."""

from pathlib import Path
import pytest

from src.data import VALID_SOURCE_LABELS, default_machines, load_dataset_from_csv, load_tariff
from src.costing import monthly_demand_charge_at_pf


def test_machines_keep_unchanged_kw_and_assumed_labels():
    root = Path(__file__).resolve().parents[1]
    expected_kw = {
        "M1": (3.0, 45.0, 15.0),
        "M2": (8.0, 35.0, 12.0),
        "M3": (2.0, 18.0, 6.0),
    }
    csv_machines, _, _ = load_dataset_from_csv(root / "data")
    for m_list in [default_machines(), csv_machines]:
        assert len(m_list) == 3
        for m in m_list:
            assert (m.idle_kw, m.processing_kw, m.startup_spike_kw) == expected_kw[m.machine_id]
            assert m.source.strip() != ""
            assert m.source_label == "assumed"
            assert m.source_label in VALID_SOURCE_LABELS


def test_all_tariff_configs_have_valid_sources_and_labels():
    root = Path(__file__).resolve().parents[1]
    for name in [
        "tariff.json",
        "tariff_bd_tou.json",
        "tariff_bd_mt3_11kv.json",
        "tariff_eu_delu.json",
    ]:
        t = load_tariff(root / "config" / name)
        assert t.source.strip() != ""
        assert t.source_label in VALID_SOURCE_LABELS
        assert t.demand_charge_source.strip() != ""
        assert t.demand_charge_label in VALID_SOURCE_LABELS
        assert t.sanctioned_load_source.strip() != ""
        assert t.sanctioned_load_label in VALID_SOURCE_LABELS
        assert t.power_factor_label in VALID_SOURCE_LABELS
        assert 0.0 < t.power_factor <= 1.0


def test_bangladesh_ht3_and_mt3_configs_and_pf_comparison():
    root = Path(__file__).resolve().parents[1]
    ht3 = load_tariff(root / "config" / "tariff_bd_tou.json")
    mt3 = load_tariff(root / "config" / "tariff_bd_mt3_11kv.json")
    eu = load_tariff(root / "config" / "tariff_eu_delu.json")

    # Rates checked against the BERC notice of 3 June 2026; demand charge is per kW
    for tariff, peak, off_peak in ((ht3, 15.93, 11.47), (mt3, 16.06, 11.56)):
        assert tariff.source_label == "official"
        assert tariff.demand_charge_label == "official"
        assert (tariff.peak_rate_per_kwh, tariff.off_peak_rate_per_kwh) == (peak, off_peak)
        assert tariff.power_factor == 1.0
        assert round(monthly_demand_charge_at_pf(tariff, 0.0, tariff.power_factor), 2) == 10800.00

    # EU DE-LU: public dataset for energy prices, assumed for demand charge, PF=1.0
    assert eu.source_label == "public dataset"
    assert eu.demand_charge_label == "assumed"
    assert eu.power_factor == 1.0

    with pytest.raises(ValueError):
        monthly_demand_charge_at_pf(mt3, 0.0, 0.0)
