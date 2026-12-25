import json
import os
import smtplib
import ssl
import time
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from smartmoneyconcepts.setup_scanner import (
    COOLDOWN_HOURS,
    MIN_RR,
    MIN_SCORE,
    MAX_LIMIT_ATR,
    MAX_ZONE_ATR,
    MIN_SL_ATR,
    MIN_SL_ZONE_MULT,
    SL_BUFFER_ATR,
    SWING_LENGTH,
    analyze,
)


TWELVE_DATA_URL = "https://api.twelvedata.com/time_series"
FOREX_PAIRS = (
    "EUR/USD",
    "USD/JPY",
    "GBP/USD",
    "USD/CHF",
    "AUD/USD",
    "USD/CAD",
    "NZD/USD",
)
INTERVAL = "4h"
OUTPUT_SIZE = 500
STATE_PATH = Path(".cache/smc-alert-state.json")
TWELVE_DATA_MIN_REQUEST_INTERVAL_SECONDS = 8.0
_last_twelve_data_request = 0.0


def _request_json(url):
    global _last_twelve_data_request
    elapsed = time.monotonic() - _last_twelve_data_request
    if elapsed < TWELVE_DATA_MIN_REQUEST_INTERVAL_SECONDS:
        time.sleep(TWELVE_DATA_MIN_REQUEST_INTERVAL_SECONDS - elapsed)
    _last_twelve_data_request = time.monotonic()

    request = Request(url, headers={"Accept": "application/json"})
    try:
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raise RuntimeError(
            "Twelve Data returned HTTP {0}: {1}".format(error.code, error.reason)
        ) from None
    except URLError as error:
        raise RuntimeError(
            "Could not reach Twelve Data: {0}".format(error.reason)
        ) from None

    if not isinstance(payload, dict):
        raise RuntimeError("Twelve Data returned an unexpected response format.")
    if payload.get("status") == "error" or (
        "code" in payload and "values" not in payload
    ):
        message = payload.get("message", "The API returned an error.")
        raise RuntimeError("Twelve Data error: {0}".format(message))
    return payload


def fetch_closed_bars(symbol, api_key, interval=INTERVAL, now=None):
    params = urlencode(
        {
            "symbol": symbol,
            "interval": interval,
            "outputsize": OUTPUT_SIZE,
            "timezone": "UTC",
            "apikey": api_key,
        }
    )
    payload = _request_json("{0}?{1}".format(TWELVE_DATA_URL, params))
    values = payload.get("values")
    if not isinstance(values, list) or not values:
        raise RuntimeError(
            "Twelve Data returned no candle data for {0}.".format(symbol)
        )

    bars = pd.DataFrame(values)
    bars.columns = [column.lower() for column in bars.columns]
    required = {"datetime", "open", "high", "low", "close"}
    if not required.issubset(bars.columns):
        raise RuntimeError(
            "Twelve Data returned incomplete OHLC data for {0}.".format(symbol)
        )

    bars["datetime"] = pd.to_datetime(bars["datetime"], utc=True, errors="raise")
    for column in ("open", "high", "low", "close"):
        bars[column] = pd.to_numeric(bars[column], errors="raise")

    bars = (
        bars.sort_values("datetime")
        .drop_duplicates(subset="datetime")
        .reset_index(drop=True)
    )
    interval_delta = pd.Timedelta(interval)
    current_time = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if current_time.tzinfo is None:
        current_time = current_time.tz_localize("UTC")
    else:
        current_time = current_time.tz_convert("UTC")

    closed = bars.loc[bars["datetime"] + interval_delta <= current_time].reset_index(
        drop=True
    )
    if closed.empty:
        raise RuntimeError(
            "Twelve Data returned no completed {0} candles for {1}.".format(
                interval, symbol
            )
        )

    timestamps = closed["datetime"].copy()
    ohlc = closed[["open", "high", "low", "close"]].copy()
    return ohlc, timestamps


def load_state(path):
    if not path.exists():
        return {"last_checked": {}, "setup_alerts": {}}

    with path.open("r", encoding="utf-8") as state_file:
        state = json.load(state_file)
    if not isinstance(state, dict) or not isinstance(
        state.get("last_checked"), dict
    ):
        raise RuntimeError("The saved alert state file has an invalid format.")
    if "setup_alerts" not in state:
        state["setup_alerts"] = {}
    if not isinstance(state["setup_alerts"], dict):
        raise RuntimeError("The saved setup cooldown state has an invalid format.")
    return state


def save_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as state_file:
        json.dump(state, state_file, sort_keys=True)
    os.replace(temporary_path, path)


def format_setup_line(setup):
    timestamp = pd.Timestamp(setup["timestamp"]).strftime("%Y-%m-%d %H:%M UTC")
    sessions = ", ".join(setup["sessions"]) or "off-session"
    decimals = 3 if setup["pip_size"] == 0.01 else 5
    return (
        "{0} {1} {2} entry {3:.{decimals}f} ({4}); zone {5} "
        "[{6:.{decimals}f}, {7:.{decimals}f}]; SL {8:.{decimals}f}; "
        "TP {9:.{decimals}f}; RR LIMIT@zone-mid {10:.2f}; "
        "RR MARKET@now {11:.2f}; score {12}; session {13}".format(
                setup["symbol"],
                setup["direction"].title(),
                setup["entry_type"],
                setup["entry_price"],
                timestamp,
                setup["zone_source"],
                setup["zone_bottom"],
                setup["zone_top"],
                setup["stop"],
                setup["target"],
                setup["rr_limit"],
                setup["rr_current"],
                setup["score"],
                sessions,
                decimals=decimals,
            )
    )


def send_email(username, app_password, recipient, events):
    message = EmailMessage()
    message["Subject"] = "Smart Money Concepts: {0} new setup(s)".format(
        len(events)
    )
    message["From"] = username
    message["To"] = recipient

    lines = ["New SMC setups on completed 4-hour candles:", ""]
    lines.extend(format_setup_line(setup) for setup in events)
    lines.extend(
        [
            "",
            "These are technical indicator setups, not trading advice.",
        ]
    )
    message.set_content("\n".join(lines))

    context = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context, timeout=30) as smtp:
        smtp.login(username, app_password.replace(" ", ""))
        refused = smtp.send_message(message)
    if refused:
        raise RuntimeError("Gmail refused one or more alert recipients.")


def run_monitor(
    api_key,
    gmail_username,
    gmail_app_password,
    recipient=None,
    state_path=STATE_PATH,
    interval=INTERVAL,
    swing_length=SWING_LENGTH,
    min_rr=MIN_RR,
    min_score=MIN_SCORE,
    cooldown_hours=COOLDOWN_HOURS,
    sl_buffer_atr=SL_BUFFER_ATR,
    min_sl_atr=MIN_SL_ATR,
    min_sl_zone_mult=MIN_SL_ZONE_MULT,
    max_zone_atr=MAX_ZONE_ATR,
    max_limit_atr=MAX_LIMIT_ATR,
):
    state = load_state(Path(state_path))
    last_checked = state["last_checked"]
    new_events = []
    updated_checkpoints = {}

    for symbol in FOREX_PAIRS:
        ohlc, timestamps = fetch_closed_bars(symbol, api_key, interval=interval)
        ohlc.index = pd.DatetimeIndex(timestamps)
        daily_ohlc, daily_timestamps = fetch_closed_bars(
            symbol, api_key, interval="1day"
        )
        daily_ohlc.index = pd.DatetimeIndex(daily_timestamps)
        latest_timestamp = timestamps.iloc[-1]
        previous_timestamp = last_checked.get(symbol)
        result = analyze(
            ohlc,
            symbol=symbol,
            min_rr=min_rr,
            min_score=min_score,
            swing_length=swing_length,
            daily_ohlc=daily_ohlc,
            sl_buffer_atr=sl_buffer_atr,
            min_sl_atr=min_sl_atr,
            min_sl_zone_mult=min_sl_zone_mult,
            max_zone_atr=max_zone_atr,
            max_limit_atr=max_limit_atr,
        )
        print("{0}: {1}".format(symbol, result["diagnostic"]))
        for rejection in result.get("rejections", []):
            print(
                "{0} rejected ({1}): {2}".format(
                    symbol, rejection["status"], rejection["diagnostic"]
                )
            )

        setup = result.get("setup")
        if setup is not None and previous_timestamp is not None:
            previous_timestamp = pd.Timestamp(previous_timestamp)
            if previous_timestamp.tzinfo is None:
                previous_timestamp = previous_timestamp.tz_localize("UTC")
            else:
                previous_timestamp = previous_timestamp.tz_convert("UTC")

            timestamp = setup.get("timestamp")
            setup_timestamp = pd.Timestamp(
                latest_timestamp if timestamp is None else timestamp
            )
            if setup_timestamp.tzinfo is None:
                setup_timestamp = setup_timestamp.tz_localize("UTC")
            else:
                setup_timestamp = setup_timestamp.tz_convert("UTC")
            if previous_timestamp < setup_timestamp <= latest_timestamp:
                new_events.append(setup)

        updated_checkpoints[symbol] = latest_timestamp.isoformat()

    now = datetime.now(timezone.utc)
    eligible_events, suppressed = filter_setup_cooldowns(
        new_events,
        state,
        cooldown_hours=cooldown_hours,
        now=now,
    )
    for setup in suppressed:
        print(
            "{0} rejected (duplicate_suppressed): setup key is inside cooldown.".format(
                setup["symbol"]
            )
        )

    if eligible_events:
        send_email(
            gmail_username,
            gmail_app_password,
            recipient or gmail_username,
            eligible_events,
        )
        for setup in eligible_events:
            state["setup_alerts"][setup_dedup_key(setup)] = now.isoformat()

    last_checked.update(updated_checkpoints)
    state["last_checked"] = last_checked
    save_state(Path(state_path), state)
    return eligible_events


def setup_dedup_key(setup):
    pip_size = float(setup["pip_size"])

    def pips(value):
        return int(round(float(value) / pip_size))

    key_parts = (
        str(setup["symbol"]).upper(),
        setup["direction"],
        pips(setup["zone_bottom"]),
        pips(setup["zone_top"]),
        pips(setup["target"]),
        pips(setup.get("zone_mid", setup["entry_price"])),
    )
    return "|".join(str(part) for part in key_parts)


def filter_setup_cooldowns(events, state, cooldown_hours=COOLDOWN_HOURS, now=None):
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    alerts = state.setdefault("setup_alerts", {})
    cutoff = now - timedelta(hours=cooldown_hours)
    eligible = []
    suppressed = []

    for setup in events:
        key = setup_dedup_key(setup)
        previous_alert = alerts.get(key)
        if previous_alert is not None:
            previous_time = pd.Timestamp(previous_alert).to_pydatetime()
            if previous_time.tzinfo is None:
                previous_time = previous_time.replace(tzinfo=timezone.utc)
            if previous_time >= cutoff:
                suppressed.append(setup)
                continue
        eligible.append(setup)

    return eligible, suppressed


def _required_environment(name):
    value = os.getenv(name)
    if not value:
        raise RuntimeError("Missing required GitHub Actions secret: {0}".format(name))
    return value


def main():
    gmail_username = _required_environment("GMAIL_USERNAME")
    gmail_app_password = _required_environment("GMAIL_APP_PASSWORD")

    if os.getenv("SMC_SEND_TEST_EMAIL", "").lower() == "true":
        send_email(
            gmail_username,
            gmail_app_password,
            os.getenv("ALERT_EMAIL_TO") or gmail_username,
            [
                {
                    "symbol": "TEST",
                    "direction": "bullish",
                    "entry_type": "market entry",
                    "entry_price": 1.0,
                    "zone_top": 1.0,
                    "zone_bottom": 1.0,
                    "zone_source": "TEST",
                    "stop": 0.9,
                    "target": 1.2,
                    "rr_limit": 2.0,
                    "rr_current": 2.0,
                    "score": 1,
                    "sessions": [],
                    "timestamp": pd.Timestamp.now(tz="UTC"),
                    "pip_size": 0.0001,
                }
            ],
        )
        print("Test email sent.")
        return

    api_key = _required_environment("TWELVE_DATA_API_KEY")
    interval = os.getenv("SMC_INTERVAL", INTERVAL)
    swing_length = int(os.getenv("SMC_SWING_LENGTH", str(SWING_LENGTH)))
    min_rr = float(os.getenv("SMC_MIN_RR", str(MIN_RR)))
    min_score = int(os.getenv("SMC_MIN_SCORE", str(MIN_SCORE)))
    cooldown_hours = float(os.getenv("SMC_COOLDOWN_HOURS", str(COOLDOWN_HOURS)))
    sl_buffer_atr = float(os.getenv("SMC_SL_BUFFER_ATR", str(SL_BUFFER_ATR)))
    min_sl_atr = float(os.getenv("SMC_MIN_SL_ATR", str(MIN_SL_ATR)))
    min_sl_zone_mult = float(
        os.getenv("SMC_MIN_SL_ZONE_MULT", str(MIN_SL_ZONE_MULT))
    )
    max_zone_atr = float(os.getenv("SMC_MAX_ZONE_ATR", str(MAX_ZONE_ATR)))
    max_limit_atr = float(os.getenv("SMC_MAX_LIMIT_ATR", str(MAX_LIMIT_ATR)))
    events = run_monitor(
        api_key=api_key,
        gmail_username=gmail_username,
        gmail_app_password=gmail_app_password,
        recipient=os.getenv("ALERT_EMAIL_TO") or gmail_username,
        interval=interval,
        swing_length=swing_length,
        min_rr=min_rr,
        min_score=min_score,
        cooldown_hours=cooldown_hours,
        sl_buffer_atr=sl_buffer_atr,
        min_sl_atr=min_sl_atr,
        min_sl_zone_mult=min_sl_zone_mult,
        max_zone_atr=max_zone_atr,
        max_limit_atr=max_limit_atr,
    )
    print("Completed scan: {0} new setup(s).".format(len(events)))


if __name__ == "__main__":
    main()
