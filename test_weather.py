from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date
from unittest.mock import MagicMock, patch

import requests

import weather
from weather import DailyRecord


SAMPLE_DATA = {
    "daily": {
        "time": ["2022-01-01", "2022-01-02", "2022-01-03", "2022-01-04"],
        "temperature_2m_max": [10.0, 11.0, 12.0, 9.5],
        "precipitation_sum": [0.0, 1.4, 0.0, None],
        "weather_code": [0, 3, 61, None],
    }
}


class TestCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache_path = os.path.join(self.tmp.name, "weather.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_successful_fetch_writes_cache(self):
        with patch("weather.requests.get", return_value=ok_response(SAMPLE_DATA)):
            data = weather.get_weather_data(self.cache_path, refresh=False)

        self.assertEqual(data, SAMPLE_DATA)
        self.assertTrue(os.path.exists(self.cache_path))

        with open(self.cache_path, encoding="utf-8") as fh:
            self.assertEqual(json.load(fh), SAMPLE_DATA)

    def test_cache_reuse_does_not_call_api(self):
        with open(self.cache_path, "w", encoding="utf-8") as fh:
            json.dump(SAMPLE_DATA, fh)

        with patch("weather.requests.get") as mock_get:
            data = weather.get_weather_data(self.cache_path, refresh=False)

        self.assertEqual(data, SAMPLE_DATA)
        mock_get.assert_not_called()

    def test_refresh_ignores_cache_and_fetches(self):
        with open(self.cache_path, "w", encoding="utf-8") as fh:
            json.dump({"old": True}, fh)

        new_data = {"daily": {"time": ["2022-06-01"], "precipitation_sum": [2.0]}}

        with patch("weather.requests.get", return_value=ok_response(new_data)) as mock_get:
            data = weather.get_weather_data(self.cache_path, refresh=True)

        self.assertEqual(data, new_data)
        mock_get.assert_called_once()

        with open(self.cache_path, encoding="utf-8") as fh:
            self.assertEqual(json.load(fh), new_data)

    def test_invalid_cached_json_raises(self):
        with open(self.cache_path, "w", encoding="utf-8") as fh:
            fh.write("{not valid json")

        with patch("weather.requests.get") as mock_get:
            with self.assertRaises(Exception):
                weather.get_weather_data(self.cache_path, refresh=False)

        mock_get.assert_not_called()


class TestFetchWeather(unittest.TestCase):
    def test_successful_fetch(self):
        with patch("weather.requests.get", return_value=ok_response(SAMPLE_DATA)) as mock_get:
            data = weather.try_fetch_weather()

        self.assertEqual(data, SAMPLE_DATA)
        mock_get.assert_called_once()
        _, kwargs = mock_get.call_args
        self.assertEqual(kwargs["timeout"], weather.TIMEOUT)

    def test_timeout_then_successful_retry(self):
        with patch("weather.requests.get", side_effect=[requests.Timeout("boom"), ok_response(SAMPLE_DATA)]) as mock_get:
            data = weather.try_fetch_weather()

        self.assertEqual(data, SAMPLE_DATA)
        self.assertEqual(mock_get.call_count, 2)

    def test_non_200_response_raises(self):
        response = MagicMock()
        response.status_code = 503

        with patch("weather.requests.get", return_value=response):
            with self.assertRaises(Exception):
                weather.try_fetch_weather()

    def test_non_json_response_raises(self):
        response = MagicMock()
        response.status_code = 200
        response.json.side_effect = ValueError("not json")

        with patch("weather.requests.get", return_value=response):
            with self.assertRaises(Exception):
                weather.try_fetch_weather()


class TestParseDailyRecords(unittest.TestCase):
    def test_parses_parallel_arrays(self):
        records = weather.parse_daily_records(SAMPLE_DATA)
        self.assertEqual(len(records), 4)
        self.assertEqual(records[0].date, date(2022, 1, 1))
        self.assertEqual(records[0].precipitation, 0.0)
        self.assertEqual(records[1].precipitation, 1.4)
        self.assertEqual(records[3].precipitation, None)
        self.assertEqual(records[3].weather_code, None)

    def test_missing_daily_returns_empty(self):
        self.assertEqual(weather.parse_daily_records({}), [])
        self.assertEqual(weather.parse_daily_records({"daily": None}), [])

    def test_missing_time_array_returns_empty(self):
        data = {"daily": {"precipitation_sum": [0.0]}}
        self.assertEqual(weather.parse_daily_records(data), [])

    def test_mismatched_array_lengths(self):
        data = {
            "daily": {
                "time": ["2022-01-01", "2022-01-02", "2022-01-03"],
                "precipitation_sum": [0.0, 1.0],
                "weather_code": [0],
            }
        }

        records = weather.parse_daily_records(data)
        self.assertEqual(len(records), 3)
        self.assertEqual(records[0].precipitation, 0.0)
        self.assertEqual(records[2].precipitation, None)
        self.assertEqual(records[2].weather_code, None)

    def test_invalid_date_is_skipped(self):
        data = {
            "daily": {
                "time": ["2022-01-01", "not-a-date", "2022-01-03"],
                "precipitation_sum": [0.0, 1.0, 2.0],
            }
        }

        records = weather.parse_daily_records(data)
        self.assertEqual([r.date for r in records], [date(2022, 1, 1), date(2022, 1, 3)])

    def test_negative_precipitation_treated_as_missing(self):
        data = {"daily": {"time": ["2022-01-01"], "precipitation_sum": [-1.0]}}
        records = weather.parse_daily_records(data)
        self.assertEqual(records[0].precipitation, None)

    def test_non_dict_input_returns_empty(self):
        self.assertEqual(weather.parse_daily_records([]), [])
        self.assertEqual(weather.parse_daily_records("oops"), [])

    def test_filter_year(self):
        records = [
            DailyRecord(date(2022, 1, 1), 1.0, 0.0, 0),
            DailyRecord(date(2021, 12, 31), 1.0, 0.0, 0),
            DailyRecord(date(2022, 12, 31), 1.0, 0.0, 0),
        ]

        kept = weather.filter_year(records, 2022)
        self.assertEqual(len(kept), 2)


class TestReports(unittest.TestCase):
    def test_report_summary(self):
        output = weather.create_summary_report(make_records())
        self.assertEqual(output,"Total: 4 | Dry: 2 | Rainy: 1 | Rainy-day ratio: 33%")

    def test_report_summary_empty(self):
        self.assertEqual(weather.create_summary_report([]), "Total: 0 | Dry: 0 | Rainy: 0 | Rainy-day ratio: 0%")

    def test_report_rainfall(self):
        # (0.0 + 1.4 + 0.0 + 0.0) / 4 = 0.35
        self.assertEqual(weather.create_rainfall_report(make_records()), "Average rainfall per day: 0.35 mm")

    def test_report_rainfall_empty(self):
        self.assertEqual(weather.create_rainfall_report([]), "Average rainfall per day: 0.00 mm")

    def test_report_weather_codes(self):
        output = weather.create_weather_codes_report(make_records())
        self.assertEqual(output,"0 — 1\n3 — 1\n61 — 1\nunknown — 1")

    def test_report_weather_codes_sorting(self):
        records = [
            DailyRecord(date(2022, 1, 1), 0.0, 0.0, 3),
            DailyRecord(date(2022, 1, 2), 0.0, 0.0, 3),
            DailyRecord(date(2022, 1, 3), 0.0, 0.0, 0),
            DailyRecord(date(2022, 1, 4), 0.0, 0.0, 0),
            DailyRecord(date(2022, 1, 5), 0.0, 0.0, 61),
            DailyRecord(date(2022, 1, 6), 0.0, 0.0, None),
        ]

        output = weather.create_weather_codes_report(records)
        self.assertEqual(output,"0 — 2\n3 — 2\n61 — 1\nunknown — 1")


def make_records():
    return [
        DailyRecord(date(2022, 1, 1), 10.0, 0.0, 0),
        DailyRecord(date(2022, 1, 2), 11.0, 1.4, 3),
        DailyRecord(date(2022, 1, 3), 12.0, 0.0, 61),
        DailyRecord(date(2022, 1, 4), 9.5, None, None),
    ]


class TestMain(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache_path = os.path.join(self.tmp.name, "weather.json")

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, argv):
        buf = io.StringIO()

        with redirect_stdout(buf):
            code = weather.main(argv)

        return code, buf.getvalue()

    def test_main_report_from_cache(self):
        with open(self.cache_path, "w", encoding="utf-8") as fh:
            json.dump(SAMPLE_DATA, fh)

        code, out = self._run(["--action", "report", "--cache", self.cache_path])
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(),"Total: 4 | Dry: 2 | Rainy: 1 | Rainy-day ratio: 33%")

    def test_main_fetches_when_no_cache(self):
        with patch("weather.requests.get", return_value=ok_response(SAMPLE_DATA)):
            code, out = self._run(["--action", "rainfall", "--cache", self.cache_path])

        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "Average rainfall per day: 0.35 mm")
        self.assertTrue(os.path.exists(self.cache_path))

    def test_main_invalid_cache_exits_nonzero(self):
        with open(self.cache_path, "w", encoding="utf-8") as fh:
            fh.write("not json")

        code, out = self._run(["--action", "report", "--cache", self.cache_path])
        self.assertNotEqual(code, 0)

    def test_main_non_200_exits_nonzero(self):
        response = MagicMock()
        response.status_code = 500

        with patch("weather.requests.get", return_value=response):
            code, _ = self._run(["--action", "report", "--cache", self.cache_path, "--refresh"])

        self.assertNotEqual(code, 0)

    def test_main_weather_codes(self):
        with open(self.cache_path, "w", encoding="utf-8") as fh:
            json.dump(SAMPLE_DATA, fh)

        code, out = self._run(["--action", "weather-codes", "--cache", self.cache_path])
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(),"0 — 1\n3 — 1\n61 — 1\nunknown — 1")



def ok_response(payload):
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = payload

    return response


if __name__ == "__main__":
    unittest.main()
