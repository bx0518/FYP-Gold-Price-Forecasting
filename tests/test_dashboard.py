"""Runs the dashboard with made-up prices, so it needs no internet access."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parent.parent / "dashboard.py"


def fake_download(ticker, **options):
    """Sixty weekdays of prices around 100 for the US Dollar Index and 2,000 for the rest."""
    days = pd.bdate_range("2024-01-01", periods=60, name="Date")
    base = 100.0 if ticker == "DX-Y.NYB" else 2000.0
    close = base * (1 + 0.02 * np.sin(np.arange(60) / 5))
    data = pd.DataFrame(
        {"Open": close * 0.999, "High": close * 1.005, "Low": close * 0.995, "Close": close, "Volume": 1000},
        index=days,
    )
    if options.get("multi_level_index", True):  # yfinance's default column layout
        data.columns = pd.MultiIndex.from_product([data.columns, [ticker]], names=["Price", "Ticker"])
    return data


@unittest.skipIf(
    "lstm_model.h5" in DASHBOARD.read_text(encoding="utf-8"),
    "lstm_model.h5 does not load in current Keras; pull request 2 replaces it",
)
class DashboardTest(unittest.TestCase):
    def test_predicts_a_price_near_the_latest_close(self):
        with patch("yfinance.download", fake_download):
            app = AppTest.from_file(str(DASHBOARD), default_timeout=120).run()
            self.assertEqual([e.value for e in app.exception], [])
            app.button[0].click().run()
        self.assertEqual([e.value for e in app.exception], [])
        self.assertEqual(len(app.success), 1)
        price = float(app.success[0].value.split("$")[1].replace(",", ""))
        self.assertAlmostEqual(price, 2000, delta=200)


if __name__ == "__main__":
    unittest.main()
