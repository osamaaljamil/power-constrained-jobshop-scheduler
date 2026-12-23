"""End-to-end tests for the unified CLI (src.cli)."""

from pathlib import Path
import tempfile
import pandas as pd

from src.cli import main as cli_main


def test_cli_run_eu_delu_and_csv_excel_agreement(capsys):
    root = Path(__file__).resolve().parents[1]
    tariff = root / "config" / "tariff_eu_delu.json"
    with tempfile.TemporaryDirectory() as tmp:
        rc = cli_main([
            "run",
            "--tariff", str(tariff),
            "--cap", "120",
            "--load", "40",
            "--seed", "1001",
            "--det-time", "2.0",
            "--verify-determinism",
            "--out-dir", tmp,
        ])
        assert rc == 0
        out_text = capsys.readouterr().out
        assert "Energy_Cost_BDT" not in out_text
        assert "Demand_Charge_BDT_Fixed" not in out_text
        assert "BDT" not in out_text
        assert "Energy_Cost_EUR" in out_text
        assert "Monthly_Demand_Charge_EUR_Measured" in out_text

        csv_path = Path(tmp) / "comparison_120kw.csv"
        xlsx_path = Path(tmp) / "schedule_120kw.xlsx"
        gantt_path = Path(tmp) / "gantt_120kw.png"
        assert csv_path.exists()
        assert xlsx_path.exists()
        assert gantt_path.exists()
        assert gantt_path.stat().st_size > 10_000
        assert gantt_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        csv_df = pd.read_csv(csv_path)
        xlsx_comp = pd.read_excel(xlsx_path, sheet_name="Comparison")
        xlsx_load = pd.read_excel(xlsx_path, sheet_name="Load_Profile_15min")

        assert "Energy_Cost_EUR" in csv_df.columns
        assert "Monthly_Demand_Charge_EUR_Measured" in csv_df.columns
        assert "Energy_Cost_BDT" not in csv_df.columns
        assert "Monthly_Demand_Charge_BDT_Fixed" not in csv_df.columns
        assert not any("BDT" in str(v) for v in csv_df["Notes"])
        assert "Rate_EUR_per_kWh" in xlsx_load.columns
        assert "Rate_BDT_per_kWh" not in xlsx_load.columns

        pd.testing.assert_frame_equal(xlsx_comp, csv_df, check_dtype=False)
