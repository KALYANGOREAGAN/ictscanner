import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from smartmoneyconcepts import setup_scanner


def make_frame(length=25):
    index = pd.date_range("2024-01-01", periods=length, freq="4h", tz="UTC")
    return pd.DataFrame(
        {
            "open": [10.0] * length,
            "high": [10.1] * length,
            "low": [9.9] * length,
            "close": [10.0] * length,
        },
        index=index,
    )


class TestSetupScanner(unittest.TestCase):
    def test_find_swings_alternates_and_keeps_more_extreme_pivots(self):
        frame = make_frame(length=6)
        raw = pd.DataFrame(
            {
                "HighLow": [1, 1, 1, -1, -1, 1],
                "Level": [10.0, 12.0, 11.0, 5.0, 3.0, 13.0],
            }
        )

        with patch.object(
            setup_scanner.smc, "swing_highs_lows", return_value=raw
        ):
            swings = setup_scanner.find_swings(frame, swing_length=1)

        actual = [
            (int(row.HighLow), float(row.Level))
            for row in swings.itertuples()
            if not pd.isna(row.HighLow)
        ]
        self.assertEqual(actual, [(1, 12.0), (-1, 3.0), (1, 13.0)])

    def test_pip_info_strips_broker_suffixes_before_jpy_check(self):
        for symbol in ("USDJPYmicro", "USDJPYmini", "USDJPYraw", "USDJPYecn", "USDJPY.m"):
            with self.subTest(symbol=symbol):
                self.assertEqual(setup_scanner.pip_info(symbol), 0.01)
        self.assertEqual(setup_scanner.pip_info("EURUSDmicro"), 0.0001)

    def test_active_sessions_use_local_session_hours(self):
        self.assertIn(
            "London",
            setup_scanner.active_sessions(pd.Timestamp("2024-01-01T08:00:00Z")),
        )
        self.assertIn(
            "New York",
            setup_scanner.active_sessions(pd.Timestamp("2024-01-01T13:00:00Z")),
        )
        self.assertEqual(
            setup_scanner.active_sessions(pd.Timestamp("2024-01-01T00:00:00Z")),
            ["Asia"],
        )
        self.assertIn(
            "London",
            setup_scanner.active_sessions(
                pd.Timestamp("2024-01-01T04:00:00Z"),
                duration=pd.Timedelta(hours=4),
            ),
        )

    def test_order_blocks_use_twenty_bar_impulse_lookback(self):
        frame = make_frame()
        frame.iloc[3, frame.columns.get_loc("open")] = 10.1
        frame.iloc[3, frame.columns.get_loc("close")] = 10.0
        frame.iloc[3, frame.columns.get_loc("high")] = 10.15
        frame.iloc[3, frame.columns.get_loc("low")] = 9.95
        frame.iloc[20, frame.columns.get_loc("open")] = 10.1
        frame.iloc[20, frame.columns.get_loc("close")] = 10.3
        frame.iloc[20, frame.columns.get_loc("high")] = 10.35

        zones = setup_scanner.order_blocks(
            frame, atr=pd.Series(0.2, index=frame.index)
        )

        self.assertEqual(len(zones), 1)
        self.assertEqual(zones[0]["direction"], "bullish")
        self.assertEqual(zones[0]["origin"], 3)

    def test_order_blocks_reject_wide_zones_and_allow_partial_wick_mitigation(self):
        frame = make_frame()
        frame.iloc[3, frame.columns.get_loc("open")] = 10.1
        frame.iloc[3, frame.columns.get_loc("close")] = 10.0
        frame.iloc[3, frame.columns.get_loc("high")] = 10.15
        frame.iloc[3, frame.columns.get_loc("low")] = 9.5
        frame.iloc[20, frame.columns.get_loc("open")] = 10.1
        frame.iloc[20, frame.columns.get_loc("close")] = 10.3
        frame.iloc[20, frame.columns.get_loc("high")] = 10.35
        atr = pd.Series(0.2, index=frame.index)

        self.assertEqual(setup_scanner.order_blocks(frame, atr=atr), [])

        frame.iloc[3, frame.columns.get_loc("low")] = 9.95
        frame.iloc[21, frame.columns.get_loc("low")] = 9.8
        frame.iloc[21, frame.columns.get_loc("close")] = 10.0
        self.assertEqual(len(setup_scanner.order_blocks(frame, atr=atr)), 1)

        frame.iloc[21, frame.columns.get_loc("close")] = 9.95
        self.assertEqual(setup_scanner.order_blocks(frame, atr=atr), [])

    def test_active_fvg_survives_partial_wick_but_not_full_close_through(self):
        frame = make_frame(length=5)
        frame.iloc[0, frame.columns.get_loc("high")] = 10.1
        frame.iloc[1, frame.columns.get_loc("open")] = 10.1
        frame.iloc[1, frame.columns.get_loc("close")] = 10.3
        frame.iloc[1, frame.columns.get_loc("high")] = 10.35
        frame.iloc[1, frame.columns.get_loc("low")] = 10.05
        frame.iloc[2, frame.columns.get_loc("open")] = 10.3
        frame.iloc[2, frame.columns.get_loc("close")] = 10.35
        frame.iloc[2, frame.columns.get_loc("high")] = 10.4
        frame.iloc[2, frame.columns.get_loc("low")] = 10.25
        frame.iloc[3, frame.columns.get_loc("open")] = 10.2
        frame.iloc[3, frame.columns.get_loc("close")] = 10.2
        frame.iloc[3, frame.columns.get_loc("high")] = 10.3
        frame.iloc[3, frame.columns.get_loc("low")] = 10.15
        frame.iloc[4, frame.columns.get_loc("open")] = 10.2
        frame.iloc[4, frame.columns.get_loc("close")] = 10.2
        frame.iloc[4, frame.columns.get_loc("high")] = 10.25
        frame.iloc[4, frame.columns.get_loc("low")] = 10.15

        zones = setup_scanner.active_fvgs(frame)
        self.assertEqual(len(zones), 1)
        self.assertEqual(zones[0]["direction"], "bullish")

        frame.iloc[4, frame.columns.get_loc("open")] = 10.2
        frame.iloc[4, frame.columns.get_loc("close")] = 10.1
        frame.iloc[4, frame.columns.get_loc("high")] = 10.25
        frame.iloc[4, frame.columns.get_loc("low")] = 10.0
        self.assertEqual(setup_scanner.active_fvgs(frame), [])

    def test_bearish_mitigation_requires_close_through_top(self):
        closes = pd.Series([10.0, 10.5])
        self.assertFalse(
            setup_scanner._is_fully_mitigated(
                closes, "bearish", top=11.0, bottom=10.0, start_position=0
            )
        )
        closes.iloc[1] = 11.0
        self.assertTrue(
            setup_scanner._is_fully_mitigated(
                closes, "bearish", top=11.0, bottom=10.0, start_position=0
            )
        )

    def test_target_pools_exclude_levels_traded_through_after_swing(self):
        frame = make_frame(length=4)
        frame.iloc[1, frame.columns.get_loc("high")] = 10.0
        frame.iloc[1, frame.columns.get_loc("low")] = 8.0
        frame.iloc[0, frame.columns.get_loc("high")] = 9.0
        frame.iloc[2, frame.columns.get_loc("high")] = 9.9
        frame.iloc[2, frame.columns.get_loc("low")] = 8.1
        frame.iloc[3, frame.columns.get_loc("high")] = 9.8
        frame.iloc[3, frame.columns.get_loc("low")] = 8.2
        swings = pd.DataFrame(
            {"HighLow": [np.nan, 1, -1, np.nan], "Level": [np.nan, 10.0, 8.0, np.nan]},
            index=frame.index,
        )

        self.assertEqual(len(setup_scanner.target_pools(frame, swings)), 2)

        frame.iloc[3, frame.columns.get_loc("high")] = 10.01
        frame.iloc[3, frame.columns.get_loc("low")] = 7.99
        self.assertEqual(setup_scanner.target_pools(frame, swings), [])

    def test_market_structure_does_not_reuse_previously_swept_levels(self):
        frame = make_frame(length=3)
        frame.iloc[1, frame.columns.get_loc("low")] = 8.8
        frame.iloc[2, frame.columns.get_loc("low")] = 8.7
        frame.iloc[2, frame.columns.get_loc("close")] = 9.1
        swings = pd.DataFrame(
            {"HighLow": [-1, np.nan, np.nan], "Level": [9.0, np.nan, np.nan]},
            index=frame.index,
        )

        structure = setup_scanner.market_structure(frame, swings=swings)

        self.assertEqual(structure["sweeps"], [])

    def test_analyze_distinguishes_no_zones_from_zones_not_near_price(self):
        frame = make_frame(length=20)
        empty_swings = pd.DataFrame(
            {"HighLow": np.nan, "Level": np.nan}, index=frame.index
        )
        with patch.object(setup_scanner, "find_swings", return_value=empty_swings), patch.object(
            setup_scanner,
            "market_structure",
            return_value={"swings": empty_swings, "sweeps": []},
        ), patch.object(setup_scanner, "order_blocks", return_value=[]), patch.object(
            setup_scanner, "active_fvgs", return_value=[]
        ):
            result = setup_scanner.analyze(frame, "EUR/USD")

        self.assertEqual(result["status"], "no_zones_detected")

        distant_zone = {
            "source": "OB",
            "direction": "bullish",
            "top": 11.0,
            "bottom": 10.8,
            "origin": 2,
            "timestamp": frame.index[2],
        }
        with patch.object(setup_scanner, "find_swings", return_value=empty_swings), patch.object(
            setup_scanner,
            "market_structure",
            return_value={"swings": empty_swings, "sweeps": []},
        ), patch.object(
            setup_scanner, "order_blocks", return_value=[distant_zone]
        ), patch.object(setup_scanner, "active_fvgs", return_value=[]):
            result = setup_scanner.analyze(frame, "EUR/USD")

        self.assertEqual(result["status"], "zones_exist_price_not_near")

    def test_confluence_can_qualify_without_a_sweep(self):
        frame = make_frame(length=20)
        frame.iloc[-1, frame.columns.get_loc("close")] = 10.1
        swings = pd.DataFrame(
            {"HighLow": np.nan, "Level": np.nan}, index=frame.index
        )
        order_block = {
            "source": "OB",
            "direction": "bullish",
            "top": 10.2,
            "bottom": 10.0,
            "origin": 5,
            "timestamp": frame.index[5],
        }
        fvg = {
            "source": "FVG",
            "direction": "bullish",
            "top": 10.15,
            "bottom": 10.05,
            "origin": 7,
            "timestamp": frame.index[7],
        }

        with patch.object(setup_scanner, "find_swings", return_value=swings), patch.object(
            setup_scanner,
            "market_structure",
            return_value={"swings": swings, "sweeps": []},
        ), patch.object(
            setup_scanner, "order_blocks", return_value=[order_block]
        ), patch.object(setup_scanner, "active_fvgs", return_value=[fvg]), patch.object(
            setup_scanner,
            "target_pools",
            return_value=[{"direction": "bullish", "price": 11.0}],
        ):
            result = setup_scanner.analyze(frame, "EUR/USD")

        self.assertEqual(result["status"], "setup")
        self.assertEqual(result["setup"]["zone_source"], "OB+FVG")
        self.assertEqual(result["setup"]["score"], 1)
        self.assertEqual(result["setup"]["entry_type"], "market entry")
        self.assertGreaterEqual(result["setup"]["rr_market"], 2.0)
        self.assertIsNotNone(result["setup"]["rr_zone_mid"])

    def test_limit_setup_uses_zone_mid_when_price_is_near_but_outside(self):
        frame = make_frame(length=20)
        frame.iloc[-1, frame.columns.get_loc("close")] = 10.24
        frame.iloc[-1, frame.columns.get_loc("high")] = 10.25
        frame.iloc[-1, frame.columns.get_loc("low")] = 10.05
        swings = pd.DataFrame(
            {"HighLow": np.nan, "Level": np.nan}, index=frame.index
        )
        order_block = {
            "source": "OB",
            "direction": "bullish",
            "top": 10.2,
            "bottom": 10.0,
            "origin": 5,
            "timestamp": frame.index[5],
        }
        fvg = {
            "source": "FVG",
            "direction": "bullish",
            "top": 10.15,
            "bottom": 10.05,
            "origin": 7,
            "timestamp": frame.index[7],
        }

        with patch.object(setup_scanner, "find_swings", return_value=swings), patch.object(
            setup_scanner,
            "market_structure",
            return_value={"swings": swings, "sweeps": []},
        ), patch.object(
            setup_scanner, "order_blocks", return_value=[order_block]
        ), patch.object(setup_scanner, "active_fvgs", return_value=[fvg]), patch.object(
            setup_scanner,
            "target_pools",
            return_value=[{"direction": "bullish", "price": 10.8}],
        ):
            result = setup_scanner.analyze(frame, "EUR/USD")

        self.assertEqual(result["status"], "setup")
        self.assertEqual(result["setup"]["entry_type"], "limit order")
        self.assertAlmostEqual(result["setup"]["entry_price"], 10.1)

    def test_current_price_rr_is_checked_even_if_zone_mid_rr_passes(self):
        frame = make_frame(length=20)
        frame.iloc[-1, frame.columns.get_loc("close")] = 10.19
        swings = pd.DataFrame(
            {"HighLow": np.nan, "Level": np.nan}, index=frame.index
        )
        order_block = {
            "source": "OB",
            "direction": "bullish",
            "top": 10.2,
            "bottom": 9.8,
            "origin": 5,
            "timestamp": frame.index[5],
        }
        fvg = {
            "source": "FVG",
            "direction": "bullish",
            "top": 10.15,
            "bottom": 9.85,
            "origin": 7,
            "timestamp": frame.index[7],
        }

        with patch.object(setup_scanner, "find_swings", return_value=swings), patch.object(
            setup_scanner,
            "market_structure",
            return_value={"swings": swings, "sweeps": []},
        ), patch.object(
            setup_scanner, "order_blocks", return_value=[order_block]
        ), patch.object(setup_scanner, "active_fvgs", return_value=[fvg]), patch.object(
            setup_scanner,
            "target_pools",
            return_value=[{"direction": "bullish", "price": 10.5}],
        ):
            result = setup_scanner.analyze(frame, "EUR/USD")

        self.assertEqual(result["status"], "current_rr_below_minimum")
        zone_mid_rr = setup_scanner._risk_reward(
            "bullish", 10.0, 9.78, 10.5
        )
        self.assertGreaterEqual(zone_mid_rr, 2.0)

    def test_asian_sweep_scores_lower_than_london_sweep(self):
        frame = make_frame(length=20)
        swings = pd.DataFrame(
            {"HighLow": np.nan, "Level": np.nan}, index=frame.index
        )
        order_block = {
            "source": "OB",
            "direction": "bullish",
            "top": 10.2,
            "bottom": 10.0,
            "origin": 5,
            "timestamp": frame.index[5],
        }
        fvg = {
            "source": "FVG",
            "direction": "bullish",
            "top": 10.15,
            "bottom": 10.05,
            "origin": 7,
            "timestamp": frame.index[7],
        }
        def score_for(sessions):
            structure = {
                "swings": swings,
                "sweeps": [
                    {"direction": "bullish", "sessions": sessions, "level": 9.9}
                ],
            }
            with patch.object(
                setup_scanner, "find_swings", return_value=swings
            ), patch.object(
                setup_scanner, "market_structure", return_value=structure
            ), patch.object(
                setup_scanner, "order_blocks", return_value=[order_block]
            ), patch.object(
                setup_scanner, "active_fvgs", return_value=[fvg]
            ), patch.object(
                setup_scanner,
                "target_pools",
                return_value=[{"direction": "bullish", "price": 11.0}],
            ):
                return setup_scanner.analyze(
                    frame, "EUR/USD", min_score=0
                )["setup"]["score"]

        self.assertGreater(score_for(["London"]), score_for(["Asia"]))

    def test_analyze_guards_against_missing_atr(self):
        frame = make_frame(length=5)
        result = setup_scanner.analyze(frame, "EUR/USD")
        self.assertEqual(result["status"], "insufficient_atr_data")


if __name__ == "__main__":
    unittest.main()
