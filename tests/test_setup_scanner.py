import unittest
from contextlib import contextmanager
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


@contextmanager
def scanner_analysis_context():
    with patch.object(
        setup_scanner, "daily_bias", return_value="bullish"
    ), patch.object(
        setup_scanner,
        "premium_discount",
        return_value={"bullish": True, "zone": "discount"},
    ), patch.object(
        setup_scanner, "active_sessions", return_value=["London"]
    ), patch.object(setup_scanner, "_impulse_from_origin", return_value=2.0):
        yield


class TestSetupScanner(unittest.TestCase):
    def test_find_swings_alternates_and_keeps_more_extreme_pivots(self):
        frame = make_frame(length=10)
        frame.iloc[3, frame.columns.get_loc("high")] = 12.0
        frame.iloc[6, frame.columns.get_loc("low")] = 8.0
        frame.iloc[8, frame.columns.get_loc("high")] = 13.0

        swings = setup_scanner.find_swings(frame, swing_length=2)

        self.assertEqual(swings["HighLow"].iloc[3], 1)
        self.assertEqual(swings["HighLow"].iloc[6], -1)
        self.assertTrue(pd.isna(swings["HighLow"].iloc[8]))

    def test_find_swings_removes_same_type_pivots_in_favor_of_extreme(self):
        frame = make_frame(length=9)
        frame.iloc[2, frame.columns.get_loc("high")] = 11.0
        frame.iloc[4, frame.columns.get_loc("high")] = 12.0
        frame.iloc[6, frame.columns.get_loc("low")] = 8.0

        swings = setup_scanner.find_swings(frame, swing_length=1)

        self.assertTrue(pd.isna(swings["HighLow"].iloc[2]))
        self.assertEqual(swings["HighLow"].iloc[4], 1)
        self.assertEqual(swings["HighLow"].iloc[6], -1)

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

    def test_wide_usdcad_scale_fvg_is_rejected(self):
        frame = make_frame(length=5)
        frame.iloc[0, frame.columns.get_loc("high")] = 1.3500
        frame.iloc[1, frame.columns.get_loc("open")] = 1.3501
        frame.iloc[1, frame.columns.get_loc("close")] = 1.3550
        frame.iloc[1, frame.columns.get_loc("high")] = 1.3560
        frame.iloc[1, frame.columns.get_loc("low")] = 1.3490
        frame.iloc[2, frame.columns.get_loc("open")] = 1.3540
        frame.iloc[2, frame.columns.get_loc("close")] = 1.3550
        frame.iloc[2, frame.columns.get_loc("high")] = 1.3560
        frame.iloc[2, frame.columns.get_loc("low")] = 1.3543
        frame.iloc[3, frame.columns.get_loc("open")] = 1.3540
        frame.iloc[3, frame.columns.get_loc("close")] = 1.3540
        frame.iloc[3, frame.columns.get_loc("high")] = 1.3550
        frame.iloc[3, frame.columns.get_loc("low")] = 1.3530
        diagnostics = []

        zones = setup_scanner.active_fvgs(
            frame,
            atr=pd.Series(0.001, index=frame.index),
            diagnostics=diagnostics,
        )

        self.assertEqual(zones, [])
        self.assertEqual(diagnostics[0]["status"], "zone_too_wide")

    def test_stop_risk_floor_widens_tight_h4_stops_for_alert_symbols(self):
        for symbol in ("GBP/USD", "USD/CHF", "USD/CAD", "NZD/USD"):
            with self.subTest(symbol=symbol):
                initial_stop, final_stop, min_risk = setup_scanner._final_stop(
                    "bearish",
                    entry=1.2800,
                    zone_top=1.2801,
                    zone_bottom=1.2799,
                    atr=0.001,
                )
                self.assertLess(initial_stop - 1.2800, min_risk)
                self.assertGreaterEqual(final_stop - 1.2800 + 1e-12, 0.001)
                self.assertAlmostEqual(final_stop - 1.2800, 0.001)

    def test_dec24_reported_42_to_10_pip_initial_stops_use_atr_risk_floor(self):
        entry = 1.28000
        for risk_pips in (4.2, 10.0):
            with self.subTest(risk_pips=risk_pips):
                atr = 0.001
                initial_risk = risk_pips * 0.0001
                zone_top = entry + initial_risk - 0.25 * atr
                zone_bottom = zone_top - 0.0001
                initial_stop, final_stop, min_risk = setup_scanner._final_stop(
                    "bearish",
                    entry,
                    zone_top,
                    zone_bottom,
                    atr,
                )
                self.assertAlmostEqual(initial_stop - entry, initial_risk)
                self.assertGreaterEqual(final_stop - entry + 1e-12, min_risk)

    def test_dec24_gbpusd_style_bearish_rr_is_recomputed_after_stop_widening(self):
        frame = make_frame(length=20)
        frame.loc[:, "open"] = 1.2800
        frame.loc[:, "close"] = 1.2800
        frame.loc[:, "high"] = 1.2802
        frame.loc[:, "low"] = 1.2798
        swings = pd.DataFrame(
            {"HighLow": np.nan, "Level": np.nan}, index=frame.index
        )
        order_block = {
            "source": "OB",
            "direction": "bearish",
            "top": 1.2801,
            "bottom": 1.2799,
            "origin": 5,
            "break_position": 6,
            "impulse_atr": 2.0,
            "timestamp": frame.index[5],
        }
        fvg = {
            "source": "FVG",
            "direction": "bearish",
            "top": 1.28005,
            "bottom": 1.27995,
            "origin": 7,
            "break_position": 8,
            "impulse_atr": 2.0,
            "timestamp": frame.index[7],
        }
        atr = pd.Series(0.001, index=frame.index)

        with scanner_analysis_context(), patch.object(
            setup_scanner, "calculate_atr", return_value=atr
        ), patch.object(
            setup_scanner, "find_swings", return_value=swings
        ), patch.object(
            setup_scanner,
            "market_structure",
            return_value={"swings": swings, "sweeps": [], "bos": []},
        ), patch.object(
            setup_scanner, "order_blocks", return_value=[order_block]
        ), patch.object(
            setup_scanner, "active_fvgs", return_value=[fvg]
        ), patch.object(
            setup_scanner, "daily_bias", return_value="bearish"
        ), patch.object(
            setup_scanner,
            "premium_discount",
            return_value={"bullish": False, "zone": "premium"},
        ), patch.object(
            setup_scanner,
            "target_pools",
            return_value=[{"direction": "bearish", "price": 1.275}],
        ):
            result = setup_scanner.analyze(frame, "GBP/USD")

        self.assertEqual(result["status"], "setup")
        setup = result["setup"]
        self.assertEqual(setup["entry_type"], "MARKET")
        self.assertGreaterEqual(
            setup["stop"] - setup["entry_price"] + 1e-12, 0.001
        )
        self.assertAlmostEqual(setup["rr_current"], 5.0, places=2)
        self.assertLess(setup["rr_current"], 15.0)
        for field in ("entry_price", "stop", "target", "zone_bottom", "zone_top"):
            self.assertEqual(setup[field], round(setup[field], 5))

    def test_market_structure_requires_h4_break_after_confirmed_sweep(self):
        frame = make_frame(length=5)
        frame.iloc[0, frame.columns.get_loc("high")] = 11.0
        frame.iloc[1, frame.columns.get_loc("low")] = 9.0
        frame.iloc[2, frame.columns.get_loc("low")] = 9.2
        frame.iloc[3, frame.columns.get_loc("low")] = 8.8
        frame.iloc[3, frame.columns.get_loc("close")] = 9.2
        frame.iloc[4, frame.columns.get_loc("close")] = 10.5
        frame.iloc[4, frame.columns.get_loc("high")] = 11.2
        swings = pd.DataFrame(
            {
                "HighLow": [1, -1, np.nan, np.nan, np.nan],
                "Level": [11.0, 9.0, np.nan, np.nan, np.nan],
            },
            index=frame.index,
        )

        structure = setup_scanner.market_structure(
            frame,
            swings=swings,
            swing_length=1,
            atr=pd.Series(0.1, index=frame.index),
        )
        bullish_sweep = next(
            sweep for sweep in structure["sweeps"] if sweep["direction"] == "bullish"
        )
        self.assertNotIn("bos", bullish_sweep)

        frame.iloc[4, frame.columns.get_loc("close")] = 11.1
        structure = setup_scanner.market_structure(
            frame,
            swings=swings,
            swing_length=1,
            atr=pd.Series(0.1, index=frame.index),
        )
        bullish_sweep = next(
            sweep for sweep in structure["sweeps"] if sweep["direction"] == "bullish"
        )
        self.assertEqual(bullish_sweep["bos"]["break_position"], 4)

    def test_market_entry_on_invalidation_boundary_is_rejected(self):
        frame = make_frame(length=20)
        frame.iloc[-1, frame.columns.get_loc("close")] = 10.05
        swings = pd.DataFrame(
            {"HighLow": np.nan, "Level": np.nan}, index=frame.index
        )
        order_block = {
            "source": "OB",
            "direction": "bullish",
            "top": 10.2,
            "bottom": 10.0,
            "origin": 5,
            "break_position": 6,
            "impulse_atr": 2.0,
            "timestamp": frame.index[5],
        }
        fvg = {
            "source": "FVG",
            "direction": "bullish",
            "top": 10.15,
            "bottom": 10.05,
            "origin": 7,
            "break_position": 8,
            "impulse_atr": 2.0,
            "timestamp": frame.index[7],
        }

        with scanner_analysis_context(), patch.object(
            setup_scanner, "find_swings", return_value=swings
        ), patch.object(
            setup_scanner,
            "market_structure",
            return_value={"swings": swings, "sweeps": [], "bos": []},
        ), patch.object(
            setup_scanner, "order_blocks", return_value=[order_block]
        ), patch.object(
            setup_scanner, "active_fvgs", return_value=[fvg]
        ), patch.object(
            setup_scanner,
            "target_pools",
            return_value=[{"direction": "bullish", "price": 11.0}],
        ):
            result = setup_scanner.analyze(frame, "EUR/USD")

        self.assertEqual(result["status"], "current_rr_below_minimum")
        self.assertIn(
            "current_rr_below_minimum",
            [rejection["status"] for rejection in result["rejections"]],
        )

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

        zones = setup_scanner.active_fvgs(
            frame, atr=pd.Series(0.1, index=frame.index)
        )
        self.assertEqual(len(zones), 1)
        self.assertEqual(zones[0]["direction"], "bullish")

        frame.iloc[4, frame.columns.get_loc("open")] = 10.2
        frame.iloc[4, frame.columns.get_loc("close")] = 10.1
        frame.iloc[4, frame.columns.get_loc("high")] = 10.25
        frame.iloc[4, frame.columns.get_loc("low")] = 10.0
        self.assertEqual(
            setup_scanner.active_fvgs(frame, atr=pd.Series(0.1, index=frame.index)),
            [],
        )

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

        structure = setup_scanner.market_structure(frame, swings=swings, swing_length=1)

        self.assertEqual(structure["sweeps"], [])

    def test_analyze_distinguishes_no_zones_from_zones_not_near_price(self):
        frame = make_frame(length=20)
        empty_swings = pd.DataFrame(
            {"HighLow": np.nan, "Level": np.nan}, index=frame.index
        )
        with scanner_analysis_context(), patch.object(setup_scanner, "find_swings", return_value=empty_swings), patch.object(
            setup_scanner,
            "market_structure",
            return_value={"swings": empty_swings, "sweeps": []},
        ), patch.object(setup_scanner, "order_blocks", return_value=[]), patch.object(
            setup_scanner, "active_fvgs", return_value=[]
        ):
            result = setup_scanner.analyze(frame, "EUR/USD")

        self.assertEqual(result["status"], "no_zones")

        distant_zone = {
            "source": "OB",
            "direction": "bullish",
            "top": 11.0,
            "bottom": 10.8,
            "origin": 2,
            "timestamp": frame.index[2],
        }
        with scanner_analysis_context(), patch.object(setup_scanner, "find_swings", return_value=empty_swings), patch.object(
            setup_scanner,
            "market_structure",
            return_value={"swings": empty_swings, "sweeps": []},
        ), patch.object(
            setup_scanner, "order_blocks", return_value=[distant_zone]
        ), patch.object(setup_scanner, "active_fvgs", return_value=[]):
            result = setup_scanner.analyze(frame, "EUR/USD")

        self.assertEqual(result["status"], "price_too_far_from_zone")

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
            "break_position": 6,
            "impulse_atr": 2.0,
            "timestamp": frame.index[5],
        }
        fvg = {
            "source": "FVG",
            "direction": "bullish",
            "top": 10.15,
            "bottom": 10.05,
            "origin": 7,
            "break_position": 8,
            "impulse_atr": 2.0,
            "timestamp": frame.index[7],
        }

        with scanner_analysis_context(), patch.object(setup_scanner, "find_swings", return_value=swings), patch.object(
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
        self.assertEqual(result["setup"]["score"], 5)
        self.assertEqual(result["setup"]["entry_type"], "MARKET")
        self.assertGreaterEqual(result["setup"]["rr_current"], 2.0)
        self.assertIsNotNone(result["setup"]["rr_zone_mid"])

    def test_limit_setup_uses_zone_mid_when_price_is_near_but_outside(self):
        frame = make_frame(length=20)
        frame.iloc[-1, frame.columns.get_loc("close")] = 10.18
        frame.iloc[-1, frame.columns.get_loc("high")] = 10.2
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
            "break_position": 6,
            "impulse_atr": 2.0,
            "timestamp": frame.index[5],
        }
        fvg = {
            "source": "FVG",
            "direction": "bullish",
            "top": 10.15,
            "bottom": 10.05,
            "origin": 7,
            "break_position": 8,
            "impulse_atr": 2.0,
            "timestamp": frame.index[7],
        }

        with scanner_analysis_context(), patch.object(setup_scanner, "find_swings", return_value=swings), patch.object(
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
        self.assertEqual(result["setup"]["entry_type"], "LIMIT")
        self.assertAlmostEqual(result["setup"]["entry_price"], 10.1)

    def test_current_price_rr_is_checked_even_if_zone_mid_rr_passes(self):
        frame = make_frame(length=20)
        frame.iloc[-1, frame.columns.get_loc("close")] = 10.09
        swings = pd.DataFrame(
            {"HighLow": np.nan, "Level": np.nan}, index=frame.index
        )
        order_block = {
            "source": "OB",
            "direction": "bullish",
            "top": 10.2,
            "bottom": 9.8,
            "origin": 5,
            "break_position": 6,
            "impulse_atr": 2.0,
            "timestamp": frame.index[5],
        }
        fvg = {
            "source": "FVG",
            "direction": "bullish",
            "top": 10.15,
            "bottom": 9.85,
            "origin": 7,
            "break_position": 8,
            "impulse_atr": 2.0,
            "timestamp": frame.index[7],
        }

        with scanner_analysis_context(), patch.object(setup_scanner, "find_swings", return_value=swings), patch.object(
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

        self.assertEqual(result["status"], "no_target_after_min_sl")
        zone_mid_rr = setup_scanner._risk_reward(
            "bullish", 10.0, 9.55, 10.5
        )
        self.assertLess(zone_mid_rr, 2.0)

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
            "break_position": 6,
            "impulse_atr": 2.0,
            "timestamp": frame.index[5],
        }
        fvg = {
            "source": "FVG",
            "direction": "bullish",
            "top": 10.15,
            "bottom": 10.05,
            "origin": 7,
            "break_position": 8,
            "impulse_atr": 2.0,
            "timestamp": frame.index[7],
        }
        def score_for(sessions):
            structure = {
                "swings": swings,
                "sweeps": [
                    {
                        "direction": "bullish",
                        "sessions": sessions,
                        "level": 9.9,
                        "position": 3,
                        "sweep_position": 10,
                        "sweep_extreme": 9.8,
                        "bos": {
                            "direction": "bullish",
                            "break_position": 12,
                            "level": 10.0,
                        },
                    }
                ],
            }
            with scanner_analysis_context(), patch.object(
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
