#!/usr/bin/env python3

"""Fetch historical daily weather for London (2022) from the Open-Meteo Archive API.

The tool fetches and caches the raw JSON response, parses the parallel daily
arrays into reports, and prints one of three reports selected via ``--action``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from datetime import date, datetime

import requests

API_URL = "https://archive-api.open-meteo.com/v1/archive"

API_PARAMS = {
    "latitude": 51.5072,
    "longitude": -0.1276,
    "start_date": "2022-01-01",
    "end_date": "2022-12-31",
    "daily": "temperature_2m_max,precipitation_sum,weather_code",
    "timezone": "UTC",
}

TIMEOUT = 15
DEFAULT_CACHE_FILE = "weather.json"
TARGET_YEAR = 2022


@dataclass(frozen=True)
class DailyRecord:
    date: date
    temperature_max: float | None
    precipitation: float | None
    weather_code: int | None

# HACK: using global logger variable just to simplify life here instead of passing it into every function.
# Global here should be safe.
logger = logging.getLogger("weather")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)

    try:
        weather_data = get_weather_data(args.cache, args.refresh)
        records = filter_year(parse_daily_records(weather_data))
        report = try_create_report(args.action, records)

        if report:
            print(report)

    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)

        return 1

    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarise 2022 London weather from the Open-Meteo Archive API.",
    )

    parser.add_argument(
        "--action",
        required=True,
        choices=["report", "rainfall", "weather-codes"],
        help="Which report to print.",
    )

    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Logs granularity.",
    )

    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Ignore the cache and fetch fresh data.",
    )

    parser.add_argument(
        "--cache",
        default=DEFAULT_CACHE_FILE,
        help=f"Cache file path (default: {DEFAULT_CACHE_FILE}).",
    )

    return parser.parse_args(argv)


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        logger.addHandler(handler)

    logger.propagate = False


def get_weather_data(cache_path: str, refresh: bool) -> dict:
    logger.info("cache path: %s", cache_path)

    if not refresh and os.path.exists(cache_path):
        weather_data = try_load_cache_from_file(cache_path)
        logger.info("loaded weather_data from cache")

        return weather_data

    weather_data = try_fetch_weather()
    try_save_cache_to_file(cache_path, weather_data)
    logger.info("fetched weather_data from API and wrote cache")

    return weather_data


def try_load_cache_from_file(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)

    except json.JSONDecodeError as exc:
        raise Exception(f"cache file is not valid JSON: {path}") from exc
    except OSError as exc:
        raise Exception(f"cannot read cache file {path}: {exc}") from exc


def try_fetch_weather() -> dict:
    response = None

    for attempt in (1, 2):
        try:
            response = requests.get(API_URL, params=API_PARAMS, timeout=TIMEOUT)
        except requests.Timeout:
            if attempt == 1:
                logger.info("request timed out after %ss, retrying once", TIMEOUT)

                continue

            raise Exception(f"request timed out after {TIMEOUT}s (retried once)") from None
        except requests.RequestException as exc:
            raise Exception(f"network error: {exc}") from exc

        break

    if response is None:
        raise Exception("no response received from the API")

    if response.status_code != 200:
        raise Exception(f"API returned HTTP {response.status_code}")

    try:
        return response.json()
    except ValueError as exc:
        raise Exception("API returned a non-JSON response") from exc


def try_save_cache_to_file(path: str, data: dict) -> None:
    directory = os.path.dirname(path)

    if directory:
        os.makedirs(directory, exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file)

    except OSError as exc:
        raise Exception(f"cannot write cache file {path}: {exc}") from exc


def filter_year(records: list[DailyRecord], year: int = TARGET_YEAR) -> list[DailyRecord]:
    return [record for record in records if record.date.year == year]


def parse_daily_records(data: object) -> list[DailyRecord]:
    if not isinstance(data, dict):
        return []

    daily_records = data.get("daily")

    if not isinstance(daily_records, dict):
        return []

    time_arr = daily_records.get("time")

    if not isinstance(time_arr, list):
        return []

    precip_arr = daily_records.get("precipitation_sum")
    temp_arr = daily_records.get("temperature_2m_max")
    code_arr = daily_records.get("weather_code")

    records: list[DailyRecord] = []

    for index, time_value in enumerate(time_arr):
        record_date = try_parse_date(time_value)

        if record_date is None:
            logger.info("skipped malformed record at index %d: invalid date %r",index, time_value)

            continue

        records.append(
            DailyRecord(
                date=record_date,
                temperature_max=try_parse_float(try_get_array_item(temp_arr, index)),
                precipitation=try_parse_precipitation(try_get_array_item(precip_arr, index)),
                weather_code=try_parse_int(try_get_array_item(code_arr, index)),
            )
        )

    logger.info("processed %d records", len(records))

    return records


def try_parse_date(value: object) -> date | None:
    if not isinstance(value, str):
        return None

    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return None


def try_parse_float(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None

    if isinstance(value, (int, float)):
        return float(value)

    return None


def try_parse_precipitation(value: object) -> float | None:
    parsed = try_parse_float(value)

    if parsed is not None and parsed < 0:
        return None

    return parsed


def try_parse_int(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None

    if isinstance(value, int):
        return value

    if isinstance(value, float) and value.is_integer():
        return int(value)

    return None


def try_get_array_item(arr: object, index: int) -> object:
    if isinstance(arr, list) and index < len(arr):
        return arr[index]

    return None


def try_create_report(action: str, records: list[DailyRecord]) -> str:
    if action == "report":
        return create_summary_report(records)

    if action == "rainfall":
        return create_rainfall_report(records)

    if action == "weather-codes":
        return create_weather_codes_report(records)

    raise Exception(f"unknown action: {action}")


def create_summary_report(records: list[DailyRecord]) -> str:
    total = len(records)
    valid_precip = [record for record in records if record.precipitation is not None]
    dry_records_count = sum(1 for record in valid_precip if record.precipitation == 0)
    rainy_records_count = sum(1 for record in valid_precip if record.precipitation > 0)
    denominator = dry_records_count + rainy_records_count
    rainy_ratio = round(rainy_records_count / denominator * 100) if denominator else 0

    return f"Total: {total} | Dry: {dry_records_count} | Rainy: {rainy_records_count} | Rainy-day ratio: {rainy_ratio}%"


def create_rainfall_report(records: list[DailyRecord]) -> str:
    if not records:
        average = 0.0
    else:
        total_precip = sum(r.precipitation if r.precipitation is not None else 0.0 for r in records)
        average = total_precip / len(records)

    return f"Average rainfall per day: {average:.2f} mm"


def create_weather_codes_report(records: list[DailyRecord]) -> str:
    counts: dict[str, int] = {}

    for record in records:
        label = str(record.weather_code) if record.weather_code is not None else "unknown"
        counts[label] = counts.get(label, 0) + 1

    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))

    return "\n".join(f"{label} — {count}" for label, count in ordered)


if __name__ == "__main__":
    main()
