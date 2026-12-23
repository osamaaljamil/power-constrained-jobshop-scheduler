"""Tests for Task 2 sensitivity analysis (spread multiplier math, CLI sweep, infeasible tracking)."""

from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import pytest

from src.data import load_tariff, with_sensitivity_overrides
from src.costing import build_slot_tariff_arrays
from src.cli import main as cli_main


def test_spread_multiplier_fixed_tou_formula():
    root = Path(__file__).resolve().parents[1]
    base = load_tariff(root / "config" / "tariff_bd_tou.json")
    r_base, peak_base = build_slot_tariff_arrays(base, 96)

    # m = 0.0 -> flat at off_peak_rate
    t0 = with_sensitivity_overrides(base, spread_multiplier=0.0)
    r0, peak0 = build_slot_tariff_arrays(t0, 96)
    assert np.allclose(r0, base.off_peak_rate_per_kwh)
    assert np.array_equal(peak0, peak_base)

    # m = 1.0 -> identical to baseline
    t1 = with_sensitivity_overrides(base, spread_multiplier=1.0)
    r1, _ = build_slot_tariff_arrays(t1, 96)
    assert np.allclose(r1, r_base)

    # m = 2.0 -> off_peak unchanged, peak = off_peak + 2*(peak - off_peak)
    t2 = with_sensitivity_overrides(base, spread_multiplier=2.0)
    r2, _ = build_slot_tariff_arrays(t2, 96)
    expected_peak = base.off_peak_rate_per_kwh + 2.0 * (base.peak_rate_per_kwh - base.off_peak_rate_per_kwh)
    assert np.allclose(r2[~peak_base], base.off_peak_rate_per_kwh)
    assert np.allclose(r2[peak_base], expected_peak)

    with pytest.raises(ValueError):
        with_sensitivity_overrides(base, spread_multiplier=-0.5)


def test_spread_multiplier_hourly_spot_csv_mean_preserving():
    root = Path(__file__).resolve().parents[1]
    base = load_tariff(root / "config" / "tariff_eu_delu.json")
    r_base, peak_base = build_slot_tariff_arrays(base, 288)
    mean_base = float(np.mean(r_base))

    # m = 0.0 -> completely flat at horizon mean
    t0 = with_sensitivity_overrides(base, spread_multiplier=0.0)
    r0, peak0 = build_slot_tariff_arrays(t0, 288)
    assert np.allclose(r0, mean_base)
    assert np.array_equal(peak0, peak_base)

    # m = 1.0 -> bit-for-bit identical
    t1 = with_sensitivity_overrides(base, spread_multiplier=1.0)
    r1, _ = build_slot_tariff_arrays(t1, 288)
    assert np.allclose(r1, r_base)

    # m = 1.5 -> mean-preserving scaling (no negative clipping on Dec 2026 DE-LU data)
    t15 = with_sensitivity_overrides(base, spread_multiplier=1.5)
    r15, _ = build_slot_tariff_arrays(t15, 288)
    expected = np.maximum(0.0, mean_base + 1.5 * (r_base - mean_base))
    assert np.allclose(r15, expected)
    assert np.isclose(float(np.mean(r15)), mean_base, atol=1e-9)


def test_cli_sensitivity_sweep_eu_and_infeasible_tracking():
    root = Path(__file__).resolve().parents[1]
    tariff = root / "config" / "tariff_eu_delu.json"
    with tempfile.TemporaryDirectory() as tmp:
        rc = cli_main([
            "sweep",
            "--tariff", str(tariff),
            "--cap", "120",
            "--load", "40",
            "--seed", "1001",
            "--det-time", "1.5",
            "--demand-charges", "0", "15",
            "--spread-multipliers", "0.0", "1.0",
            "--out-dir", tmp,
        ])
        assert rc == 0
        csv_path = Path(tmp) / "sensitivity_sweep.csv"
        png_path = Path(tmp) / "sensitivity_sweep_plot.png"
        assert csv_path.exists()
        assert png_path.exists()
        assert png_path.stat().st_size > 10_000
        assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        df = pd.read_csv(csv_path)
        assert len(df) == 12  # 4 sweep points x 3 methods
        assert "Energy_Cost_EUR" in df.columns
        assert "Total_Bill_EUR" in df.columns
        assert "Infeasible_Count" in df.columns
        assert not any("BDT" in c for c in df.columns)
        assert int(df["Infeasible_Count"].sum()) == 0

        # At spread = 0.0, Price-Aware energy savings must be 0.00%
        pa_flat = df[(df["Sweep_Type"] == "tariff_spread") & (df["Param_Value"] == 0.0) & (df["Method"] == "CP-SAT Price-Aware")]
        assert len(pa_flat) == 1
        assert float(pa_flat["Energy_Savings_vs_Blind_Pct"].iloc[0]) == 0.0

    # Verify infeasible cap (50 kW < 68 kW minimum) is recorded and never dropped
    with tempfile.TemporaryDirectory() as tmp:
        rc = cli_main([
            "sweep",
            "--tariff", str(tariff),
            "--cap", "50",
            "--load", "40",
            "--seed", "1001",
            "--det-time", "1.0",
            "--demand-charges", "15",
            "--out-dir", tmp,
        ])
        assert rc == 0
        df_inf = pd.read_csv(Path(tmp) / "sensitivity_sweep.csv")
        assert len(df_inf) == 3
        assert set(df_inf["Status"]) == {"infeasible"}
        assert int(df_inf[df_inf["Method"] == "EDD"]["Infeasible_Count"].iloc[0]) == 1
        assert int(df_inf[df_inf["Method"] == "CP-SAT Price-Blind (5-seed avg)"]["Infeasible_Count"].iloc[0]) == 5
        assert int(df_inf[df_inf["Method"] == "CP-SAT Price-Aware"]["Infeasible_Count"].iloc[0]) == 1
