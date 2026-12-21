import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from smartmoneyconcepts import alert_monitor


class TestAlertMonitor(unittest.TestCase):
    def test_fetch_closed_bars_excludes_incomplete_candle(self):
        payload = {
            "values": [
                {
                    "datetime": "2024-01-01 08:00:00",
                    "open": "1.1",
                    "high": "1.2",
                    "low": "1.0",
                    "close": "1.15",
                },
                {
                    "datetime": "2024-01-01 04:00:00",
                    "open": "1.0",
                    "high": "1.1",
                    "low": "0.9",
                    "close": "1.05",
                },
            ]
        }

        with patch.object(alert_monitor, "_request_json", return_value=payload):
            ohlc, timestamps = alert_monitor.fetch_closed_bars(
                "EUR/USD",
                "test-key",
                now=pd.Timestamp("2024-01-01 09:00:00", tz="UTC"),
            )

        self.assertEqual(len(ohlc), 1)
        self.assertEqual(float(ohlc.iloc[0]["close"]), 1.05)
        self.assertEqual(
            timestamps.iloc[0], pd.Timestamp("2024-01-01 04:00:00", tz="UTC")
        )

    def test_first_scan_sets_baseline_without_email(self):
        timestamps = pd.Series(
            pd.to_datetime(
                ["2024-01-01T04:00:00Z", "2024-01-01T08:00:00Z"], utc=True
            )
        )
        ohlc = pd.DataFrame(
            {
                "open": [1.0, 1.1],
                "high": [1.1, 1.2],
                "low": [0.9, 1.0],
                "close": [1.05, 1.15],
            }
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            state_path = Path(temporary_directory) / "state.json"
            with patch.object(
                alert_monitor, "fetch_closed_bars", return_value=(ohlc, timestamps)
            ), patch.object(
                alert_monitor, "send_email"
            ) as send_email:
                events = alert_monitor.run_monitor(
                    api_key="test-key",
                    gmail_username="test@example.com",
                    gmail_app_password="password",
                    state_path=state_path,
                )

            self.assertEqual(events, [])
            send_email.assert_not_called()
            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(
                state["last_checked"]["EUR/USD"], timestamps.iloc[-1].isoformat()
            )

    def test_new_events_are_sent_before_checkpoint_is_saved(self):
        timestamps = pd.Series(
            pd.to_datetime(
                ["2024-01-01T04:00:00Z", "2024-01-01T08:00:00Z"], utc=True
            )
        )
        ohlc = pd.DataFrame(
            {
                "open": [1.0, 1.1],
                "high": [1.1, 1.2],
                "low": [0.9, 1.0],
                "close": [1.05, 1.15],
            }
        )
        setup = {
            "symbol": "EUR/USD",
            "direction": "bullish",
            "entry_type": "limit order",
            "entry_price": 1.1,
            "market_price": 1.15,
            "zone_mid": 1.1,
            "zone_top": 1.2,
            "zone_bottom": 1.0,
            "zone_source": "OB+FVG",
            "stop": 0.99,
            "target": 1.5,
            "rr_zone_mid": 3.6,
            "rr_market": 3.5,
            "score": 2,
            "sessions": ["London"],
            "timestamp": timestamps.iloc[-1],
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            state_path = Path(temporary_directory) / "state.json"
            state_path.write_text(
                json.dumps(
                    {"last_checked": {"EUR/USD": timestamps.iloc[0].isoformat()}}
                ),
                encoding="utf-8",
            )
            with patch.object(
                alert_monitor, "fetch_closed_bars", return_value=(ohlc, timestamps)
            ), patch.object(
                alert_monitor,
                "analyze",
                return_value={"status": "setup", "diagnostic": "ok", "setup": setup},
            ), patch.object(alert_monitor, "send_email") as send_email:
                events = alert_monitor.run_monitor(
                    api_key="test-key",
                    gmail_username="test@example.com",
                    gmail_app_password="password",
                    state_path=state_path,
                )

            self.assertEqual(events, [setup])
            send_email.assert_called_once()
            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(
                state["last_checked"]["EUR/USD"], timestamps.iloc[-1].isoformat()
            )

    def test_email_failure_does_not_advance_checkpoint(self):
        timestamps = pd.Series(
            pd.to_datetime(
                ["2024-01-01T04:00:00Z", "2024-01-01T08:00:00Z"], utc=True
            )
        )
        ohlc = pd.DataFrame(
            {
                "open": [1.0, 1.1],
                "high": [1.1, 1.2],
                "low": [0.9, 1.0],
                "close": [1.05, 1.15],
            }
        )
        setup = {
            "symbol": "EUR/USD",
            "direction": "bullish",
            "entry_type": "limit order",
            "entry_price": 1.1,
            "market_price": 1.15,
            "zone_mid": 1.1,
            "zone_top": 1.2,
            "zone_bottom": 1.0,
            "zone_source": "OB+FVG",
            "stop": 0.99,
            "target": 1.5,
            "rr_zone_mid": 3.6,
            "rr_market": 3.5,
            "score": 2,
            "sessions": ["London"],
            "timestamp": timestamps.iloc[-1],
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            state_path = Path(temporary_directory) / "state.json"
            state_path.write_text(
                json.dumps(
                    {"last_checked": {"EUR/USD": timestamps.iloc[0].isoformat()}}
                ),
                encoding="utf-8",
            )
            with patch.object(
                alert_monitor, "fetch_closed_bars", return_value=(ohlc, timestamps)
            ), patch.object(
                alert_monitor,
                "analyze",
                return_value={"status": "setup", "diagnostic": "ok", "setup": setup},
            ), patch.object(
                alert_monitor, "send_email", side_effect=RuntimeError("SMTP failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "SMTP failed"):
                    alert_monitor.run_monitor(
                        api_key="test-key",
                        gmail_username="test@example.com",
                        gmail_app_password="password",
                        state_path=state_path,
                    )

            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(
                state["last_checked"]["EUR/USD"], timestamps.iloc[0].isoformat()
            )


if __name__ == "__main__":
    unittest.main()
