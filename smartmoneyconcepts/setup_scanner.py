import re

import numpy as np
import pandas as pd


OHLC_COLUMNS = ("open", "high", "low", "close")
ATR_PERIOD = 14
SWING_LENGTH = 5
OB_LOOKBACK = 20
MIN_RR = 2.0
ZONE_PROXIMITY_ATR = 0.5
SL_BUFFER_ATR = 0.25
MIN_SL_ATR = 1.0
MIN_SL_ZONE_MULT = 1.5
MAX_ZONE_ATR = 1.5
MIN_IMPULSE_ATR = 1.5
MAX_LIMIT_ATR = 0.5
MIN_SCORE = 4
MIN_MARKET_SAFETY_RISK_FRACTION = 0.25
MAX_SPREAD_RISK_FRACTION = 0.15
COOLDOWN_HOURS = 36
SESSION_PENALTY = -1
SWEEP_ZONE_ATR_TOLERANCE = 0.5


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
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    candidates = []
    for position in range(swing_length, len(frame) - swing_length):
        high_window = highs[position - swing_length : position + swing_length + 1]
        low_window = lows[position - swing_length : position + swing_length + 1]
        if (
            highs[position] == np.max(high_window)
            and np.count_nonzero(high_window == highs[position]) == 1
        ):
            candidates.append((position, 1, highs[position]))
        elif (
            lows[position] == np.min(low_window)
            and np.count_nonzero(low_window == lows[position]) == 1
        ):
            candidates.append((position, -1, lows[position]))

    alternating = []

    for position, swing_type, level in candidates:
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


def market_structure(
    ohlc,
    swings=None,
    swing_length=SWING_LENGTH,
    atr=None,
):
    frame = _validate_ohlc(ohlc)
    if swings is None:
        swings = find_swings(frame, swing_length=swing_length)
    a = calculate_atr(frame) if atr is None else atr
    swing_positions = np.flatnonzero(swings["HighLow"].notna().to_numpy())
    if len(frame) < 2:
        return {"swings": swings, "sweeps": [], "bos": []}

    sweeps = []
    for position in swing_positions:
        confirmation_position = position + swing_length
        if confirmation_position >= len(frame) - 1:
            continue
        swing_type = int(swings["HighLow"].iloc[position])
        level = float(swings["Level"].iloc[position])
        confirmation_window = frame.iloc[position + 1 : confirmation_position + 1]
        if swing_type == -1 and (confirmation_window["low"] < level).any():
            continue
        if swing_type == 1 and (confirmation_window["high"] > level).any():
            continue
        for sweep_position in range(confirmation_position + 1, len(frame)):
            before_sweep = frame.iloc[confirmation_position + 1 : sweep_position]
            if swing_type == -1:
                was_taken = bool((before_sweep["low"] < level).any())
                swept = (
                    not was_taken
                    and frame["low"].iloc[sweep_position] < level
                    and frame["close"].iloc[sweep_position] > level
                )
                direction = "bullish"
            else:
                was_taken = bool((before_sweep["high"] > level).any())
                swept = (
                    not was_taken
                    and frame["high"].iloc[sweep_position] > level
                    and frame["close"].iloc[sweep_position] < level
                )
                direction = "bearish"
            if not swept:
                continue

            atr_value = _atr_at(a, sweep_position)
            if atr_value is None:
                continue
            timestamp = _timestamp_at(frame, sweep_position)
            sweep_sessions = active_sessions(
                timestamp, duration=_bar_duration(frame)
            )
            sweeps.append(
                {
                    "direction": direction,
                    "level": level,
                    "position": position,
                    "sweep_position": sweep_position,
                    "sweep_extreme": float(
                        frame["low"].iloc[sweep_position]
                        if direction == "bullish"
                        else frame["high"].iloc[sweep_position]
                    ),
                    "timestamp": timestamp,
                    "sessions": sweep_sessions,
                }
            )
            break

    bos = []
    for sweep in sweeps:
        direction = sweep["direction"]
        sweep_position = sweep["sweep_position"]
        relevant_types = (1 if direction == "bullish" else -1)
        prior_structure = []
        for position in swing_positions:
            if (
                position + swing_length > sweep_position
                or swings["HighLow"].iloc[position] != relevant_types
            ):
                continue
            structure_level = float(swings["Level"].iloc[position])
            closes_before_sweep = frame["close"].iloc[
                position + swing_length + 1 : sweep_position + 1
            ]
            already_broken = (
                bool((closes_before_sweep > structure_level).any())
                if direction == "bullish"
                else bool((closes_before_sweep < structure_level).any())
            )
            if not already_broken:
                prior_structure.append(int(position))
        if not prior_structure:
            continue
        structure_position = prior_structure[-1]
        structure_level = float(swings["Level"].iloc[structure_position])
        for break_position in range(sweep_position + 1, len(frame)):
            close = float(frame["close"].iloc[break_position])
            broken = close > structure_level if direction == "bullish" else close < structure_level
            if not broken:
                continue
            bos.append(
                {
                    "direction": direction,
                    "level": structure_level,
                    "position": structure_position,
                    "break_position": break_position,
                    "timestamp": _timestamp_at(frame, break_position),
                    "after_sweep_position": sweep_position,
                }
            )
            sweep["bos"] = bos[-1]
            break

    return {"swings": swings, "sweeps": sweeps, "bos": bos}


def daily_bias(daily_ohlc, swing_length=SWING_LENGTH):
    if daily_ohlc is None or len(daily_ohlc) < swing_length * 2 + 3:
        return None
    daily = _validate_ohlc(daily_ohlc)
    swings = find_swings(daily, swing_length=swing_length)
    highs = swings.loc[swings["HighLow"] == 1, "Level"].tolist()
    lows = swings.loc[swings["HighLow"] == -1, "Level"].tolist()
    if len(highs) < 2 or len(lows) < 2:
        return None
    if highs[-1] > highs[-2] and lows[-1] > lows[-2]:
        return "bullish"
    if highs[-1] < highs[-2] and lows[-1] < lows[-2]:
        return "bearish"
    return None


def premium_discount(ohlc, swings=None, swing_length=SWING_LENGTH):
    frame = _validate_ohlc(ohlc)
    swing_frame = find_swings(frame, swing_length) if swings is None else swings
    swing_highs = swing_frame.loc[swing_frame["HighLow"] == 1, "Level"]
    swing_lows = swing_frame.loc[swing_frame["HighLow"] == -1, "Level"]
    if swing_highs.empty or swing_lows.empty:
        return None
    midpoint = (float(swing_highs.iloc[-1]) + float(swing_lows.iloc[-1])) / 2
    return {
        "midpoint": midpoint,
        "zone": "discount" if float(frame["close"].iloc[-1]) <= midpoint else "premium",
        "bullish": float(frame["close"].iloc[-1]) <= midpoint,
    }


def _is_fully_mitigated(closes, direction, top, bottom, start_position):
    subsequent_closes = closes.iloc[start_position + 1 :]
    if direction == "bullish":
        return bool((subsequent_closes <= bottom).any())
    return bool((subsequent_closes >= top).any())


def _record_rejection(diagnostics, reason, detail):
    if diagnostics is not None:
        diagnostics.append({"status": reason, "diagnostic": detail})


def _atr_at(atr, position):
    value = atr.iloc[position]
    if pd.isna(value) or not np.isfinite(value) or value <= 0:
        return None
    return float(value)


def _exceeds_atr_width(width, atr, max_atr_width):
    limit = max_atr_width * atr
    return width > limit and not np.isclose(width, limit, rtol=1e-9, atol=1e-12)


def order_blocks(
    ohlc,
    atr=None,
    lookback=OB_LOOKBACK,
    max_atr_width=MAX_ZONE_ATR,
    diagnostics=None,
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

        width = top - bottom
        if top <= bottom or _exceeds_atr_width(
            width, float(atr_at_impulse), max_atr_width
        ):
            _record_rejection(
                diagnostics,
                "zone_too_wide",
                "Order-block width exceeds {0:.2f} ATR.".format(max_atr_width),
            )
            continue

        zone_origin_close = float(frame["close"].iloc[origin])
        if direction == "bullish":
            impulse = float(frame["close"].iloc[i]) - zone_origin_close
        else:
            impulse = zone_origin_close - float(frame["close"].iloc[i])
        if impulse < MIN_IMPULSE_ATR * float(atr_at_impulse):
            _record_rejection(
                diagnostics,
                "weak_impulse",
                "Order-block impulse is below {0:.2f} ATR.".format(
                    MIN_IMPULSE_ATR
                ),
            )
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
            "break_position": i,
            "impulse_atr": impulse / float(atr_at_impulse),
            "timestamp": _timestamp_at(frame, origin),
        }

    return list(zones.values())


def active_fvgs(ohlc, atr=None, max_atr_width=MAX_ZONE_ATR, diagnostics=None):
    frame = _validate_ohlc(ohlc)
    a = calculate_atr(frame) if atr is None else atr
    zones = []

    for i in range(1, len(frame) - 1):
        atr_at_formation = _atr_at(a, i + 1)
        if atr_at_formation is None:
            continue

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

        width = top - bottom
        if width <= 0 or _exceeds_atr_width(
            width, atr_at_formation, max_atr_width
        ):
            _record_rejection(
                diagnostics,
                "zone_too_wide",
                "FVG width exceeds {0:.2f} ATR.".format(max_atr_width),
            )
            continue

        impulse = (
            float(frame["close"].iloc[i + 1]) - float(frame["close"].iloc[i - 1])
            if direction == "bullish"
            else float(frame["close"].iloc[i - 1])
            - float(frame["close"].iloc[i + 1])
        )
        if impulse < MIN_IMPULSE_ATR * atr_at_formation:
            _record_rejection(
                diagnostics,
                "weak_impulse",
                "FVG impulse is below {0:.2f} ATR.".format(MIN_IMPULSE_ATR),
            )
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
                "break_position": i + 1,
                "impulse_atr": impulse / atr_at_formation,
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
                    "break_position": max(
                        order_block.get("break_position", order_block["origin"]),
                        fvg.get("break_position", fvg["origin"]),
                    ),
                    "impulse_atr": min(
                        order_block.get("impulse_atr", 0.0),
                        fvg.get("impulse_atr", 0.0),
                    ),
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
    risk = abs(entry - stop)
    if direction == "bullish":
        if stop >= entry or target <= entry:
            return 0.0
    elif stop <= entry or target >= entry:
        return 0.0
    if risk == 0:
        return 0.0
    return abs(target - entry) / risk


def _diagnostic(status, message, rejections=None):
    entries = [] if rejections is None else list(rejections)
    if not any(item["status"] == status for item in entries):
        entries.append({"status": status, "diagnostic": message})
    return {
        "status": status,
        "diagnostic": message,
        "setup": None,
        "rejections": entries,
    }


def _relevant_sweep(direction, zone, sweeps, atr_now):
    ordered_sweeps = sorted(
        sweeps, key=lambda sweep: sweep["sweep_position"], reverse=True
    )
    for sweep in ordered_sweeps:
        if sweep["direction"] != direction:
            continue
        if direction == "bullish":
            relevant = sweep["level"] <= zone["bottom"] + (
                SWEEP_ZONE_ATR_TOLERANCE * atr_now
            )
        else:
            relevant = sweep["level"] >= zone["top"] - (
                SWEEP_ZONE_ATR_TOLERANCE * atr_now
            )
        if relevant:
            return sweep
    return None


def _impulse_from_origin(frame, zone, atr_now, end_position=None):
    origin = int(zone["origin"])
    end = len(frame) - 1 if end_position is None else int(end_position)
    if end <= origin:
        return 0.0
    if zone["direction"] == "bullish":
        impulse = float(frame["high"].iloc[origin + 1 : end + 1].max()) - zone["bottom"]
    else:
        impulse = zone["top"] - float(frame["low"].iloc[origin + 1 : end + 1].min())
    return impulse / atr_now


def _round_setup_prices(setup, decimals):
    for field in (
        "entry_price",
        "market_price",
        "zone_mid",
        "zone_top",
        "zone_bottom",
        "stop",
        "target",
        "sweep_extreme",
        "spread",
    ):
        if field in setup and setup[field] is not None:
            setup[field] = round(float(setup[field]), decimals)
    return setup


def _find_target(direction, pools, entry, stop, min_rr):
    candidates = sorted(
        (
            pool["price"]
            for pool in pools
            if (
                pool["direction"] == "bullish" and pool["price"] > entry
                if direction == "bullish"
                else pool["direction"] == "bearish" and pool["price"] < entry
            )
        ),
        reverse=direction == "bearish",
    )
    for target in candidates:
        if _risk_reward(direction, entry, stop, target) >= min_rr:
            return target
    return None


def _final_stop(
    direction,
    entry,
    zone_top,
    zone_bottom,
    atr,
    sweep_extreme=None,
    sl_buffer_atr=SL_BUFFER_ATR,
    min_sl_atr=MIN_SL_ATR,
    min_sl_zone_mult=MIN_SL_ZONE_MULT,
):
    zone_width = zone_top - zone_bottom
    buffer = max(sl_buffer_atr * atr, 0.25 * zone_width)
    if direction == "bullish":
        boundary = min(
            zone_bottom,
            sweep_extreme if sweep_extreme is not None else zone_bottom,
        )
        initial_stop = boundary - buffer
    else:
        boundary = max(
            zone_top,
            sweep_extreme if sweep_extreme is not None else zone_top,
        )
        initial_stop = boundary + buffer

    min_risk = max(min_sl_atr * atr, min_sl_zone_mult * zone_width)
    if abs(entry - initial_stop) < min_risk:
        final_stop = (
            min(initial_stop, entry - min_risk)
            if direction == "bullish"
            else max(initial_stop, entry + min_risk)
        )
    else:
        final_stop = initial_stop
    return initial_stop, final_stop, min_risk


def analyze(
    ohlc,
    symbol,
    min_rr=MIN_RR,
    min_score=MIN_SCORE,
    swing_length=SWING_LENGTH,
    atr_period=ATR_PERIOD,
    proximity_atr=ZONE_PROXIMITY_ATR,
    ob_lookback=OB_LOOKBACK,
    daily_ohlc=None,
    sl_buffer_atr=SL_BUFFER_ATR,
    min_sl_atr=MIN_SL_ATR,
    min_sl_zone_mult=MIN_SL_ZONE_MULT,
    max_zone_atr=MAX_ZONE_ATR,
    max_limit_atr=MAX_LIMIT_ATR,
    min_impulse_atr=MIN_IMPULSE_ATR,
):
    if not np.isfinite(min_rr) or min_rr < 0:
        raise ValueError("Minimum reward/risk must be finite and non-negative.")
    if min_score < 0:
        raise ValueError("Minimum score must be non-negative.")
    if swing_length < 1 or atr_period < 1 or ob_lookback < 1:
        raise ValueError("Swing length, ATR period, and OB lookback must be positive.")
    if not np.isfinite(proximity_atr) or proximity_atr < 0:
        raise ValueError("Zone proximity ATR must be finite and non-negative.")
    if any(
        not np.isfinite(value) or value <= 0
        for value in (sl_buffer_atr, min_sl_atr, min_sl_zone_mult, max_zone_atr)
    ):
        raise ValueError("Stop and zone ATR configuration values must be positive.")
    if not np.isfinite(max_limit_atr) or max_limit_atr < 0:
        raise ValueError("Maximum limit distance must be finite and non-negative.")
    if not np.isfinite(min_impulse_atr) or min_impulse_atr <= 0:
        raise ValueError("Minimum impulse ATR must be positive.")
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

    rejections = []
    swings = find_swings(frame, swing_length=swing_length)
    structure = market_structure(frame, swings=swings, atr=a)
    bias = daily_bias(daily_ohlc, swing_length=swing_length)
    range_position = premium_discount(frame, swings=swings)
    order_block_zones = order_blocks(
        frame,
        atr=a,
        lookback=ob_lookback,
        max_atr_width=max_zone_atr,
        diagnostics=rejections,
    )
    fvg_zones = active_fvgs(
        frame, atr=a, max_atr_width=max_zone_atr, diagnostics=rejections
    )
    all_zones = order_block_zones + fvg_zones
    if not all_zones:
        if rejections:
            status = rejections[0]["status"]
            return _diagnostic(
                status,
                "Zones were found but rejected by quality filters.",
                rejections,
            )
        return _diagnostic("no_zones", "No active OB or FVG zones detected.")

    price = float(latest["close"])
    near_zones = []
    for zone in _zone_candidates(order_block_zones, fvg_zones):
        if _exceeds_atr_width(
            zone["top"] - zone["bottom"], float(atr_now), max_zone_atr
        ):
            _record_rejection(
                rejections, "zone_too_wide", "Zone width exceeds MAX_ZONE_ATR."
            )
            continue
        zone_distance = max(zone["bottom"] - price, price - zone["top"], 0.0)
        if zone_distance <= proximity_atr * float(atr_now):
            near_zones.append(zone)
    if not near_zones:
        status = "price_too_far_from_zone" if rejections else "price_too_far_from_zone"
        return _diagnostic(status, "Active zones exist, but price is too far away.", rejections)

    pools = target_pools(frame, swings)
    viable_setups = []
    saw_eligible_setup = False
    saw_score_qualified = False
    saw_target = False
    saw_min_stop_target = False
    saw_current_rr_rejection = False

    for zone in near_zones:
        direction = zone["direction"]
        sweep = _relevant_sweep(direction, zone, structure["sweeps"], float(atr_now))
        if structure["sweeps"] and sweep is None:
            _record_rejection(
                rejections,
                "irrelevant_sweep",
                "A sweep exists, but it is not relevant to the zone.",
            )
        confluence = zone["confluence"]
        if sweep is None and not confluence:
            _record_rejection(
                rejections,
                "no_sweep_or_confluence",
                "Standalone zone has neither a relevant sweep nor OB/FVG confluence.",
            )
            continue
        saw_eligible_setup = True

        if bias is None or bias != direction:
            _record_rejection(
                rejections,
                "htf_bias_mismatch",
                "Daily bias is unavailable or does not match the setup direction.",
            )
            continue

        h4_bos = None
        if sweep is not None:
            h4_bos = sweep.get("bos")
            if h4_bos is None or h4_bos["direction"] != bias:
                _record_rejection(
                    rejections,
                    "missing_h4_bos",
                    "No H4 BOS/MSS in daily-bias direction occurred after the sweep.",
                )
                continue
        elif not confluence:
            continue

        impulse_end = (
            h4_bos["break_position"]
            if h4_bos is not None
            else int(
                zone["break_position"]
                if "break_position" in zone
                else zone["origin"]
            )
        )
        impulse_atr = (
            _impulse_from_origin(frame, zone, float(atr_now), impulse_end)
            if h4_bos is not None
            else float(zone.get("impulse_atr", 0.0))
        )
        if impulse_atr < min_impulse_atr:
            _record_rejection(
                rejections,
                "weak_impulse",
                "Zone-to-confirmation impulse is below {0:.2f} ATR.".format(
                    min_impulse_atr
                ),
            )
            continue

        if range_position is None:
            _record_rejection(
                rejections, "below_min_score", "Premium/discount is unavailable."
            )
            continue
        in_correct_half = (
            range_position["bullish"]
            if direction == "bullish"
            else not range_position["bullish"]
        )
        if not in_correct_half:
            _record_rejection(
                rejections,
                "below_min_score",
                "Setup is not in the required premium/discount half.",
            )
            continue

        sessions = (
            sweep["sessions"]
            if sweep
            else active_sessions(
                _timestamp_at(frame, len(frame) - 1),
                duration=_bar_duration(frame),
            )
        )
        session_bonus = 0
        if sweep and any(session in sessions for session in ("London", "New York")):
            session_bonus = 1
        elif not sweep and any(session in sessions for session in ("London", "New York")):
            session_bonus = 1
        else:
            session_bonus = SESSION_PENALTY

        score = (
            (2 if sweep is not None and h4_bos is not None else 0)
            + (2 if confluence else 0)
            + 1
            + 1
            + session_bonus
        )
        if score < min_score:
            _record_rejection(
                rejections,
                "below_min_score",
                "Setup score {0} is below required score {1}.".format(
                    score, min_score
                ),
            )
            continue
        saw_score_qualified = True

        if zone["bottom"] <= price <= zone["top"]:
            entry_type = "MARKET"
            entry = price
        else:
            gap = max(zone["bottom"] - price, price - zone["top"], 0.0)
            valid_limit_side = (
                direction == "bullish" and price > zone["top"]
            ) or (direction == "bearish" and price < zone["bottom"])
            if gap > max_limit_atr * float(atr_now) or not valid_limit_side:
                _record_rejection(
                    rejections,
                    "price_too_far_from_zone",
                    "Price is outside the zone's valid limit-entry distance.",
                )
                continue
            entry_type = "LIMIT"
            entry = (float(zone["top"]) + float(zone["bottom"])) / 2

        sweep_extreme = None if sweep is None else float(sweep["sweep_extreme"])
        initial_stop, stop, min_risk = _final_stop(
            direction,
            entry,
            float(zone["top"]),
            float(zone["bottom"]),
            float(atr_now),
            sweep_extreme=sweep_extreme,
            sl_buffer_atr=sl_buffer_atr,
            min_sl_atr=min_sl_atr,
            min_sl_zone_mult=min_sl_zone_mult,
        )
        if entry_type == "MARKET":
            initial_current_risk = (
                price - initial_stop
                if direction == "bullish"
                else initial_stop - price
            )
            if (
                initial_current_risk <= 0
                or initial_current_risk
                <= MIN_MARKET_SAFETY_RISK_FRACTION * min_risk
                or np.isclose(
                    initial_current_risk,
                    MIN_MARKET_SAFETY_RISK_FRACTION * min_risk,
                    rtol=1e-9,
                    atol=1e-12,
                )
            ):
                _record_rejection(
                    rejections,
                    "current_rr_below_minimum",
                    "Market price is at or too near the original invalidation level.",
                )
                saw_current_rr_rejection = True
                continue
        entry_limit = (float(zone["top"]) + float(zone["bottom"])) / 2
        rr_entry = entry if entry_type == "MARKET" else entry_limit
        target = _find_target(direction, pools, rr_entry, stop, min_rr)
        if target is None:
            has_directional_target = any(
                pool["direction"] == "bullish" and pool["price"] > rr_entry
                if direction == "bullish"
                else pool["direction"] == "bearish" and pool["price"] < rr_entry
                for pool in pools
            )
            if has_directional_target:
                saw_min_stop_target = True
                _record_rejection(
                    rejections,
                    "no_target_after_min_sl",
                    "No unswept target meets MIN_RR after applying the final stop.",
                )
            else:
                _record_rejection(
                    rejections,
                    "no_unswept_target",
                    "No unswept swing target exists in the setup direction.",
                )
            continue
        saw_target = True

        rr_limit = _risk_reward(direction, entry_limit, stop, target)
        rr_current = _risk_reward(direction, price, stop, target)
        if (entry_type == "LIMIT" and rr_limit < min_rr) or (
            entry_type == "MARKET" and rr_current < min_rr
        ):
            _record_rejection(
                rejections,
                "current_rr_below_minimum",
                "Entry RR is below the configured minimum after stop widening.",
            )
            saw_current_rr_rejection = True
            continue
        if entry_type == "MARKET":
            current_risk = (
                price - stop if direction == "bullish" else stop - price
            )
            if (
                rr_current < min_rr
                or current_risk <= MIN_MARKET_SAFETY_RISK_FRACTION * min_risk
            ):
                _record_rejection(
                    rejections,
                    "current_rr_below_minimum",
                    "Market entry RR failed or price is too close to invalidation.",
                )
                saw_current_rr_rejection = True
                continue
        else:
            if abs(price - entry) > max_limit_atr * float(atr_now):
                _record_rejection(
                    rejections,
                    "price_too_far_from_zone",
                    "Distance from current price to limit exceeds MAX_LIMIT_ATR.",
                )
                continue

        spread = None
        if "spread" in frame.columns and pd.notna(frame["spread"].iloc[-1]):
            spread = float(frame["spread"].iloc[-1])
            if spread > MAX_SPREAD_RISK_FRACTION * abs(entry - stop):
                _record_rejection(
                    rejections,
                    "spread_too_wide",
                    "Spread exceeds {0:.0%} of final risk.".format(
                        MAX_SPREAD_RISK_FRACTION
                    ),
                )
                continue

        decimals = 3 if pip_info(symbol) == 0.01 else 5
        viable_setups.append(
            _round_setup_prices(
                {
                "symbol": symbol,
                "direction": direction,
                "entry_type": entry_type,
                "entry_price": entry,
                "market_price": price,
                "zone_mid": entry_limit,
                "zone_top": zone["top"],
                "zone_bottom": zone["bottom"],
                "zone_source": zone["source"],
                "stop": stop,
                "target": target,
                "rr_limit": rr_limit,
                "rr_current": rr_current,
                "rr_zone_mid": rr_limit,
                "rr_market": rr_current,
                "min_risk": min_risk,
                "atr": float(atr_now),
                "spread": spread,
                "score": score,
                "sweep": sweep,
                "sweep_extreme": sweep_extreme,
                "sessions": sessions,
                "timestamp": _timestamp_at(frame, len(frame) - 1),
                "pip_size": pip_info(symbol),
                "daily_bias": bias,
                "premium_discount": range_position["zone"],
                "h4_bos": h4_bos,
                },
                decimals,
            )
        )

    if not viable_setups:
        if not saw_eligible_setup:
            return _diagnostic(
                "no_sweep_or_confluence",
                "Nearby zones exist, but none has a matching sweep or OB/FVG confluence.",
                rejections,
            )
        if not saw_score_qualified:
            return _diagnostic(
                "below_minimum_score",
                "Eligible setups did not reach the configured minimum score.",
                rejections,
            )
        if saw_current_rr_rejection:
            return _diagnostic(
                "current_rr_below_minimum",
                "Current price or executable-entry RR failed safety filters.",
                rejections,
            )
        if not saw_target:
            if saw_min_stop_target:
                return _diagnostic(
                    "no_target_after_min_sl",
                    "No unswept target meets MIN_RR after applying the final stop.",
                    rejections,
                )
            return _diagnostic(
                "no_unswept_target",
                "No unswept swing pool is available in the setup direction.",
                rejections,
            )
        return _diagnostic(
            "current_rr_below_minimum",
            "All eligible setups have current-price RR below the configured minimum.",
            rejections,
        )

    viable_setups.sort(
        key=lambda setup: (setup["score"], setup["rr_current"]), reverse=True
    )
    return {
        "status": "setup",
        "diagnostic": "Setup passed zone, structure/bias, score, target, and RR filters.",
        "setup": viable_setups[0],
        "rejections": rejections,
    }
