import re

import numpy as np
import pandas as pd

from smartmoneyconcepts.smc import smc


OHLC_COLUMNS = ("open", "high", "low", "close")
ATR_PERIOD = 14
SWING_LENGTH = 5
OB_LOOKBACK = 20
MAX_OB_ATR_WIDTH = 1.5
MIN_RR = 2.0
MIN_SCORE = 1
ZONE_PROXIMITY_ATR = 0.5
STOP_BUFFER_ATR = 0.1


def _validate_ohlc(ohlc):
    if not isinstance(ohlc, pd.DataFrame):
        raise TypeError("ohlc must be a pandas DataFrame.")

    frame = ohlc.rename(
        columns={column: str(column).lower() for column in ohlc.columns}
    ).copy()
    missing = set(OHLC_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(
            "OHLC data is missing columns: {0}".format(", ".join(sorted(missing)))
        )

    for column in OHLC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    return frame


def pip_info(symbol):
    normalized = str(symbol).lower().strip()
    while True:
        stripped = re.sub(r"(?:micro|mini|raw|ecn|\.m)$", "", normalized)
        if stripped == normalized:
            break
        normalized = stripped
    normalized = re.sub(r"[^a-z]", "", normalized).upper()
    return 0.01 if normalized.endswith("JPY") else 0.0001


def calculate_atr(ohlc, period=ATR_PERIOD):
    if period < 1:
        raise ValueError("ATR period must be positive.")
    frame = _validate_ohlc(ohlc)
    previous_close = frame["close"].shift(1)
    true_range = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - previous_close).abs(),
            (frame["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.rolling(window=period, min_periods=period).mean()


def find_swings(ohlc, swing_length=SWING_LENGTH):
    if swing_length < 1:
        raise ValueError("Swing length must be positive.")
    frame = _validate_ohlc(ohlc)
    raw = smc.swing_highs_lows(frame, swing_length=swing_length)
    candidates = np.flatnonzero(raw["HighLow"].notna().to_numpy())
    alternating = []

    for position in candidates:
        swing_type = int(raw["HighLow"].iloc[position])
        level = float(raw["Level"].iloc[position])
        if alternating and alternating[-1][1] == swing_type:
            previous_level = alternating[-1][2]
            is_more_extreme = (
                level > previous_level if swing_type == 1 else level < previous_level
            )
            if is_more_extreme:
                alternating[-1] = (position, swing_type, level)
        else:
            alternating.append((position, swing_type, level))

    swings = pd.DataFrame(
        {"HighLow": np.nan, "Level": np.nan}, index=frame.index
    )
    for position, swing_type, level in alternating:
        swings.iloc[position, swings.columns.get_loc("HighLow")] = swing_type
        swings.iloc[position, swings.columns.get_loc("Level")] = level
    return swings


def _timestamp_at(frame, position):
    if "datetime" in frame.columns:
        timestamp = pd.Timestamp(frame["datetime"].iloc[position])
    elif isinstance(frame.index, pd.DatetimeIndex):
        timestamp = pd.Timestamp(frame.index[position])
    else:
        return None

    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _sessions_at(timestamp):
    london = timestamp.tz_convert("Europe/London")
    new_york = timestamp.tz_convert("America/New_York")
    tokyo = timestamp.tz_convert("Asia/Tokyo")

    sessions = []
    if 7 <= london.hour < 12:
        sessions.append("London")
    if 8 <= new_york.hour < 12:
        sessions.append("New York")
    if not sessions and 9 <= tokyo.hour < 15:
        sessions.append("Asia")
    return sessions


def active_sessions(timestamp, duration=pd.Timedelta(0)):
    if timestamp is None:
        return []
    timestamp = pd.Timestamp(timestamp)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    duration = pd.Timedelta(duration)
    if duration <= pd.Timedelta(0):
        return _sessions_at(timestamp)

    sessions = set()
    current = timestamp
    step = pd.Timedelta(minutes=15)
    end = timestamp + duration
    while current < end:
        sessions.update(_sessions_at(current))
        current += step
    if "London" in sessions or "New York" in sessions:
        sessions.discard("Asia")
    return [session for session in ("London", "New York", "Asia") if session in sessions]


def _bar_duration(frame):
    if len(frame) < 2:
        return pd.Timedelta(0)
    if "datetime" in frame.columns:
        timestamps = pd.to_datetime(frame["datetime"], utc=True, errors="raise")
    elif isinstance(frame.index, pd.DatetimeIndex):
        timestamps = pd.Series(frame.index)
    else:
        return pd.Timedelta(0)

    intervals = timestamps.diff().dropna()
    intervals = intervals.loc[intervals > pd.Timedelta(0)]
    return intervals.median() if not intervals.empty else pd.Timedelta(0)


def market_structure(ohlc, swings=None, swing_length=SWING_LENGTH):
    frame = _validate_ohlc(ohlc)
    if swings is None:
        swings = find_swings(frame, swing_length=swing_length)

    last_position = len(frame) - 1
    if last_position < 1:
        return {"swings": swings, "sweeps": []}

    last_bar = frame.iloc[last_position]
    timestamp = _timestamp_at(frame, last_position)
    sessions = active_sessions(timestamp, duration=_bar_duration(frame))
    sweeps = []

    for position in range(last_position - 1, -1, -1):
        swing_type = swings["HighLow"].iloc[position]
        if pd.isna(swing_type):
            continue
        level = float(swings["Level"].iloc[position])

        prior_bars = frame.iloc[position + 1 : last_position]
        if swing_type == -1 and (prior_bars["low"] < level).any():
            continue
        if swing_type == 1 and (prior_bars["high"] > level).any():
            continue

        if swing_type == -1 and last_bar["low"] < level and last_bar["close"] > level:
            direction = "bullish"
        elif swing_type == 1 and last_bar["high"] > level and last_bar["close"] < level:
            direction = "bearish"
        else:
            continue

        sweeps.append(
            {
                "direction": direction,
                "level": level,
                "position": position,
                "timestamp": timestamp,
                "sessions": sessions,
            }
        )
        if len({sweep["direction"] for sweep in sweeps}) == 2:
            break

    return {"swings": swings, "sweeps": sweeps}


def _is_fully_mitigated(closes, direction, top, bottom, start_position):
    subsequent_closes = closes.iloc[start_position + 1 :]
    if direction == "bullish":
        return bool((subsequent_closes <= bottom).any())
    return bool((subsequent_closes >= top).any())


def order_blocks(
    ohlc,
    atr=None,
    lookback=OB_LOOKBACK,
    max_atr_width=MAX_OB_ATR_WIDTH,
):
    if lookback < 1:
        raise ValueError("Order-block lookback must be positive.")
    if max_atr_width <= 0:
        raise ValueError("Maximum order-block ATR width must be positive.")
    frame = _validate_ohlc(ohlc)
    a = calculate_atr(frame) if atr is None else atr
    zones = {}

    for i in range(lookback, len(frame)):
        atr_at_impulse = a.iloc[i]
        if (
            pd.isna(atr_at_impulse)
            or not np.isfinite(atr_at_impulse)
            or atr_at_impulse <= 0
        ):
            continue

        start = i - lookback
        prior_high = frame["high"].iloc[start:i].max()
        prior_low = frame["low"].iloc[start:i].min()
        close = frame["close"].iloc[i]
        open_price = frame["open"].iloc[i]

        if close > prior_high and close > open_price:
            direction = "bullish"
            opposing = np.flatnonzero(
                (frame["close"].iloc[start:i] < frame["open"].iloc[start:i]).to_numpy()
            )
            if len(opposing) == 0:
                continue
            origin = start + int(opposing[-1])
            bottom = float(frame["low"].iloc[origin])
            top = float(frame["open"].iloc[origin])
        elif close < prior_low and close < open_price:
            direction = "bearish"
            opposing = np.flatnonzero(
                (frame["close"].iloc[start:i] > frame["open"].iloc[start:i]).to_numpy()
            )
            if len(opposing) == 0:
                continue
            origin = start + int(opposing[-1])
            top = float(frame["high"].iloc[origin])
            bottom = float(frame["open"].iloc[origin])
        else:
            continue

        if top <= bottom or top - bottom > max_atr_width * float(atr_at_impulse):
            continue
        if _is_fully_mitigated(
            frame["close"], direction, top, bottom, origin
        ):
            continue

        key = (direction, origin)
        zones[key] = {
            "source": "OB",
            "direction": direction,
            "top": top,
            "bottom": bottom,
            "origin": origin,
            "timestamp": _timestamp_at(frame, origin),
        }

    return list(zones.values())


def active_fvgs(ohlc):
    frame = _validate_ohlc(ohlc)
    zones = []

    for i in range(1, len(frame) - 1):
        if (
            frame["high"].iloc[i - 1] < frame["low"].iloc[i + 1]
            and frame["close"].iloc[i] > frame["open"].iloc[i]
        ):
            direction = "bullish"
            bottom = float(frame["high"].iloc[i - 1])
            top = float(frame["low"].iloc[i + 1])
        elif (
            frame["low"].iloc[i - 1] > frame["high"].iloc[i + 1]
            and frame["close"].iloc[i] < frame["open"].iloc[i]
        ):
            direction = "bearish"
            top = float(frame["low"].iloc[i - 1])
            bottom = float(frame["high"].iloc[i + 1])
        else:
            continue

        if _is_fully_mitigated(
            frame["close"], direction, top, bottom, i + 1
        ):
            continue
        zones.append(
            {
                "source": "FVG",
                "direction": direction,
                "top": top,
                "bottom": bottom,
                "origin": i + 1,
                "timestamp": _timestamp_at(frame, i + 1),
            }
        )

    return zones


def target_pools(ohlc, swings):
    frame = _validate_ohlc(ohlc)
    pools = []

    for position in range(len(frame)):
        swing_type = swings["HighLow"].iloc[position]
        if pd.isna(swing_type):
            continue
        level = float(swings["Level"].iloc[position])

        if swing_type == 1:
            already_swept = bool((frame["high"].iloc[position + 1 :] > level).any())
            direction = "bullish"
        else:
            already_swept = bool((frame["low"].iloc[position + 1 :] < level).any())
            direction = "bearish"
        if not already_swept:
            pools.append(
                {
                    "direction": direction,
                    "price": level,
                    "origin": position,
                    "timestamp": _timestamp_at(frame, position),
                }
            )
    return pools


def _zone_candidates(order_block_zones, fvg_zones):
    candidates = []

    for order_block in order_block_zones:
        for fvg in fvg_zones:
            if order_block["direction"] != fvg["direction"]:
                continue
            bottom = max(order_block["bottom"], fvg["bottom"])
            top = min(order_block["top"], fvg["top"])
            if bottom > top:
                continue
            candidates.append(
                {
                    "source": "OB+FVG",
                    "direction": order_block["direction"],
                    "top": top,
                    "bottom": bottom,
                    "confluence": True,
                    "origins": [order_block["origin"], fvg["origin"]],
                }
            )
    for zone in order_block_zones:
        candidate = dict(zone)
        candidate["confluence"] = False
        candidate["origins"] = [zone["origin"]]
        candidates.append(candidate)

    for zone in fvg_zones:
        candidate = dict(zone)
        candidate["confluence"] = False
        candidate["origins"] = [zone["origin"]]
        candidates.append(candidate)

    return candidates


def _risk_reward(direction, entry, stop, target):
    if direction == "bullish":
        risk = entry - stop
        reward = target - entry
    else:
        risk = stop - entry
        reward = entry - target
    if risk <= 0 or reward <= 0:
        return None
    return reward / risk


def _diagnostic(status, message):
    return {"status": status, "diagnostic": message, "setup": None}


def analyze(
    ohlc,
    symbol,
    min_rr=MIN_RR,
    min_score=MIN_SCORE,
    swing_length=SWING_LENGTH,
    atr_period=ATR_PERIOD,
    proximity_atr=ZONE_PROXIMITY_ATR,
    ob_lookback=OB_LOOKBACK,
):
    if not np.isfinite(min_rr) or min_rr < 0:
        raise ValueError("Minimum reward/risk must be finite and non-negative.")
    if min_score < 0:
        raise ValueError("Minimum score must be non-negative.")
    if swing_length < 1 or atr_period < 1 or ob_lookback < 1:
        raise ValueError("Swing length, ATR period, and OB lookback must be positive.")
    if not np.isfinite(proximity_atr) or proximity_atr < 0:
        raise ValueError("Zone proximity ATR must be finite and non-negative.")
    frame = _validate_ohlc(ohlc)
    if frame.empty:
        return _diagnostic("insufficient_data", "No candle data was supplied.")

    a = calculate_atr(frame, period=atr_period)
    atr_now = a.iloc[-1]
    if pd.isna(atr_now) or not np.isfinite(atr_now) or atr_now <= 0:
        return _diagnostic(
            "insufficient_atr_data",
            "Not enough valid candles to calculate the current ATR.",
        )

    latest = frame.iloc[-1]
    if not np.isfinite(latest[list(OHLC_COLUMNS)].to_numpy(dtype=float)).all():
        return _diagnostic(
            "invalid_latest_candle", "The latest candle contains NaN or infinite OHLC."
        )

    swings = find_swings(frame, swing_length=swing_length)
    structure = market_structure(frame, swings=swings)
    order_block_zones = order_blocks(
        frame,
        atr=a,
        lookback=ob_lookback,
        max_atr_width=MAX_OB_ATR_WIDTH,
    )
    fvg_zones = active_fvgs(frame)
    all_zones = order_block_zones + fvg_zones
    if not all_zones:
        return _diagnostic("no_zones_detected", "No active OB or FVG zones detected.")

    price = float(latest["close"])
    near_zones = [
        zone
        for zone in _zone_candidates(order_block_zones, fvg_zones)
        if zone["bottom"] - proximity_atr * float(atr_now)
        <= price
        <= zone["top"] + proximity_atr * float(atr_now)
    ]
    if not near_zones:
        return _diagnostic(
            "zones_exist_price_not_near",
            "Active zones exist, but price is not within the configured proximity.",
        )

    pools = target_pools(frame, swings)
    sweep_by_direction = {}
    for sweep in structure["sweeps"]:
        sweep_by_direction.setdefault(sweep["direction"], sweep)
    viable_setups = []
    saw_eligible_setup = False
    saw_score_qualified = False
    saw_target = False

    for zone in near_zones:
        direction = zone["direction"]
        sweep = sweep_by_direction.get(direction)
        confluence = zone["confluence"]
        if sweep is None and not confluence:
            continue
        saw_eligible_setup = True

        session_bonus = 0
        sessions = sweep["sessions"] if sweep else []
        if sweep and any(session in sessions for session in ("London", "New York")):
            session_bonus = 1
        elif sweep and sessions == ["Asia"]:
            session_bonus = -1

        score = int(sweep is not None) + int(confluence) + session_bonus
        if score < min_score:
            continue
        saw_score_qualified = True

        if direction == "bullish":
            eligible_targets = [
                pool["price"]
                for pool in pools
                if pool["direction"] == "bullish" and pool["price"] > price
            ]
            stop = zone["bottom"] - STOP_BUFFER_ATR * float(atr_now)
            target = min(eligible_targets) if eligible_targets else None
        else:
            eligible_targets = [
                pool["price"]
                for pool in pools
                if pool["direction"] == "bearish" and pool["price"] < price
            ]
            stop = zone["top"] + STOP_BUFFER_ATR * float(atr_now)
            target = max(eligible_targets) if eligible_targets else None

        if target is None:
            continue
        saw_target = True

        market_rr = _risk_reward(direction, price, stop, target)
        if market_rr is None or market_rr < min_rr:
            continue

        zone_mid = (zone["top"] + zone["bottom"]) / 2
        zone_mid_rr = _risk_reward(direction, zone_mid, stop, target)
        if zone["bottom"] <= price <= zone["top"]:
            entry_type = "market entry"
            entry_price = price
        else:
            entry_type = "limit order"
            entry_price = zone_mid

        viable_setups.append(
            {
                "symbol": symbol,
                "direction": direction,
                "entry_type": entry_type,
                "entry_price": entry_price,
                "market_price": price,
                "zone_mid": zone_mid,
                "zone_top": zone["top"],
                "zone_bottom": zone["bottom"],
                "zone_source": zone["source"],
                "stop": stop,
                "target": target,
                "rr_zone_mid": zone_mid_rr,
                "rr_market": market_rr,
                "score": score,
                "sweep": sweep,
                "sessions": sessions,
                "timestamp": _timestamp_at(frame, len(frame) - 1),
                "pip_size": pip_info(symbol),
            }
        )

    if not viable_setups:
        if not saw_eligible_setup:
            return _diagnostic(
                "no_sweep_or_confluence",
                "Nearby zones exist, but none has a matching sweep or OB/FVG confluence.",
            )
        if not saw_score_qualified:
            return _diagnostic(
                "below_minimum_score",
                "Eligible setups did not reach the configured minimum score.",
            )
        if not saw_target:
            return _diagnostic(
                "no_unswept_target",
                "No unswept swing pool is available in the setup direction.",
            )
        return _diagnostic(
            "current_rr_below_minimum",
            "All eligible setups have current-price RR below the configured minimum.",
        )

    viable_setups.sort(
        key=lambda setup: (setup["score"], setup["rr_market"]), reverse=True
    )
    return {
        "status": "setup",
        "diagnostic": "Setup passed zone, sweep/confluence, target, score, and RR filters.",
        "setup": viable_setups[0],
    }
