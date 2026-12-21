import json
import os
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from smartmoneyconcepts.setup_scanner import (
    MIN_RR,
    MIN_SCORE,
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


def _request_json(url):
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
        return {"last_checked": {}}

    with path.open("r", encoding="utf-8") as state_file:
        state = json.load(state_file)
    if not isinstance(state, dict) or not isinstance(
        state.get("last_checked"), dict
    ):
        raise RuntimeError("The saved alert state file has an invalid format.")
    return state


def save_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as state_file:
        json.dump(state, state_file, sort_keys=True)
    os.replace(temporary_path, path)


def send_email(username, app_password, recipient, events):
    message = EmailMessage()
    message["Subject"] = "Smart Money Concepts: {0} new setup(s)".format(
        len(events)
    )
    message["From"] = username
    message["To"] = recipient

    lines = ["New SMC setups on completed 4-hour candles:", ""]
    for setup in events:
        timestamp = pd.Timestamp(setup["timestamp"]).strftime("%Y-%m-%d %H:%M UTC")
        zone_rr = (
            "n/a"
            if setup["rr_zone_mid"] is None
            else "{0:.2f}".format(setup["rr_zone_mid"])
        )
        sessions = ", ".join(setup["sessions"]) or "off-session"
        lines.append(
            "{0} {1} {2} at {3} ({4}); zone: {5} [{6}, {7}]; "
            "stop: {8}; target: {9}; RR current/zone-mid: {10:.2f}/{11}; "
            "score: {12}; session: {13}".format(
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
                setup["rr_market"],
                zone_rr,
                setup["score"],
                sessions,
            )
        )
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
    min_score=1,
):
    state = load_state(Path(state_path))
    last_checked = state["last_checked"]
    new_events = []
    updated_checkpoints = {}

    for symbol in FOREX_PAIRS:
        ohlc, timestamps = fetch_closed_bars(symbol, api_key, interval=interval)
        ohlc.index = pd.DatetimeIndex(timestamps)
        latest_timestamp = timestamps.iloc[-1]
        previous_timestamp = last_checked.get(symbol)
        result = analyze(
            ohlc,
            symbol=symbol,
            min_rr=min_rr,
            min_score=min_score,
            swing_length=swing_length,
        )
        print("{0}: {1}".format(symbol, result["diagnostic"]))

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

    if new_events:
        send_email(
            gmail_username,
            gmail_app_password,
            recipient or gmail_username,
            new_events,
        )

    last_checked.update(updated_checkpoints)
    state["last_checked"] = last_checked
    save_state(Path(state_path), state)
    return new_events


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
                    "rr_zone_mid": 2.0,
                    "rr_market": 2.0,
                    "score": 1,
                    "sessions": [],
                    "timestamp": pd.Timestamp.now(tz="UTC"),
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
    events = run_monitor(
        api_key=api_key,
        gmail_username=gmail_username,
        gmail_app_password=gmail_app_password,
        recipient=os.getenv("ALERT_EMAIL_TO") or gmail_username,
        interval=interval,
        swing_length=swing_length,
        min_rr=min_rr,
        min_score=min_score,
    )
    print("Completed scan: {0} new setup(s).".format(len(events)))


if __name__ == "__main__":
    main()
