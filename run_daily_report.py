"""Headless daily Weather + News report runner for GitHub Actions and CLI."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from agent import AgentError, evaluate_weather_safety, generate_weather_recommendations
from email_service import (
    EmailError,
    build_email_subject,
    format_weather_report_html,
    format_weather_report_text,
    send_weather_report,
    validate_email_address,
)
from news_service import NewsError, fetch_all_news
from weather import WeatherError, fetch_weather, search_locations

IST_TIMEZONE = ZoneInfo("Asia/Kolkata")
DEFAULT_REPORT_CITY = "Coimbatore"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("weathermate.daily")


def _mask_email(address: str) -> str:
    """Mask an email address before logging so credentials are never exposed."""
    local, _, domain = address.partition("@")
    if not local or not domain:
        return "[invalid-email]"
    prefix = local[:2] if len(local) > 2 else local[0]
    return f"{prefix}***@{domain}"


def _resolve_location(city: str | None = None) -> dict[str, Any]:
    """Resolve target location from --city argument, env vars, or Open-Meteo Geocoding."""
    explicit_city = (city or "").strip()
    if explicit_city:
        matches = search_locations(explicit_city, count=1)
        if not matches:
            raise WeatherError(
                f"No Open-Meteo geocoding match found for city '{explicit_city}'."
            )
        return matches[0]

    lat_raw = (os.getenv("REPORT_LATITUDE") or "").strip()
    lon_raw = (os.getenv("REPORT_LONGITUDE") or "").strip()
    loc_name = (os.getenv("REPORT_LOCATION_NAME") or "").strip()

    if lat_raw and lon_raw:
        try:
            lat = float(lat_raw)
            lon = float(lon_raw)
        except ValueError as exc:
            raise WeatherError("REPORT_LATITUDE and REPORT_LONGITUDE must be valid numbers.") from exc
        return {
            "display_name": loc_name or f"Coordinates ({lat:.4f}, {lon:.4f})",
            "latitude": lat,
            "longitude": lon,
        }

    fallback_city = (
        os.getenv("DEFAULT_WEATHER_CITY")
        or os.getenv("REPORT_CITY")
        or DEFAULT_REPORT_CITY
    ).strip()
    matches = search_locations(fallback_city, count=1)
    if not matches:
        raise WeatherError(f"No Open-Meteo geocoding match found for city '{fallback_city}'.")
    return matches[0]


def _validate_required_env(*, dry_run: bool) -> str:
    """Validate required credentials from environment without exposing secrets."""
    groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not groq_key or groq_key == "your_groq_api_key":
        raise AgentError("Missing or placeholder GROQ_API_KEY.")

    gmail_addr = (os.getenv("GMAIL_ADDRESS") or "").strip()
    gmail_pw = (os.getenv("GMAIL_APP_PASSWORD") or "").strip()
    recipient_raw = (os.getenv("RECIPIENT_EMAIL") or gmail_addr).strip()

    if not dry_run:
        if not gmail_addr or gmail_addr == "your_gmail_address":
            raise EmailError("Missing or placeholder GMAIL_ADDRESS.")
        if not gmail_pw or gmail_pw == "your_gmail_app_password":
            raise EmailError("Missing or placeholder GMAIL_APP_PASSWORD.")

    if not recipient_raw or recipient_raw == "your_gmail_address":
        if dry_run:
            return "dry-run@example.com"
        raise EmailError("Missing recipient email (set RECIPIENT_EMAIL or GMAIL_ADDRESS).")

    return validate_email_address(recipient_raw)


def run_daily_report(*, city: str | None = None, dry_run: bool = False) -> int:
    """Execute the full Weather + News pipeline once and exit with status code."""
    load_dotenv()
    now_ist = datetime.now(IST_TIMEZONE)
    logger.info("Starting WeatherMate AI daily report at %s", now_ist.strftime("%Y-%m-%d %H:%M:%S %Z"))

    try:
        recipient = _validate_required_env(dry_run=dry_run)
        location = _resolve_location(city=city)
        logger.info("Resolved location: %s", location["display_name"])

        weather_data = fetch_weather(location["latitude"], location["longitude"])
        logger.info(
            "Weather fetched: %s, %s %s",
            weather_data.get("condition"),
            weather_data.get("temperature"),
            weather_data.get("temperature_unit", "°C"),
        )

        safety_warnings = evaluate_weather_safety(weather_data)
        logger.info("Deterministic safety checks completed (%d alert(s)).", len(safety_warnings))

        recommendations = generate_weather_recommendations(
            location["display_name"],
            weather_data,
            safety_warnings=safety_warnings,
        )
        logger.info("Groq AI analysis generated using model %s.", recommendations.get("model_used"))

        news_data = fetch_all_news(limit_per_category=2)
        intl_count = len(news_data.get("international") or [])
        india_count = len(news_data.get("india") or [])
        logger.info(
            "News fetched: %d International, %d Indian article(s).",
            intl_count,
            india_count,
        )
        if intl_count == 0 or india_count == 0:
            raise NewsError(
                f"Incomplete news retrieval (international={intl_count}, india={india_count})."
            )

        subject = build_email_subject(location["display_name"], weather_data, safety_warnings)
        text_report = format_weather_report_text(
            location["display_name"], weather_data, safety_warnings, recommendations, news_data
        )
        html_report = format_weather_report_html(
            location["display_name"], weather_data, safety_warnings, recommendations, news_data
        )

        if dry_run:
            logger.info(
                "Dry-run mode enabled: skipping SMTP send to %s. Subject: %s (text=%d chars, html=%d chars)",
                _mask_email(recipient),
                subject,
                len(text_report),
                len(html_report),
            )
            return 0

        send_weather_report(
            recipient,
            location["display_name"],
            weather_data,
            safety_warnings,
            recommendations,
            news_data=news_data,
        )
        logger.info("Weather & News digest sent successfully to %s.", _mask_email(recipient))
        return 0
    except (WeatherError, AgentError, NewsError, EmailError) as exc:
        logger.error("Critical report failure: %s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected failure during daily report execution: %s", exc)
        return 1


def _parse_args() -> argparse.Namespace:
    """Parse CLI flags for headless execution."""
    parser = argparse.ArgumentParser(
        description="Run WeatherMate AI daily Weather + News digest."
    )
    parser.add_argument(
        "--city",
        type=str,
        default=None,
        help="Target city name for weather lookup (overrides DEFAULT_WEATHER_CITY).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate full weather, AI, and news report without sending an email.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    env_dry_run = (os.getenv("DRY_RUN") or "").strip().lower() in ("1", "true", "yes")
    sys.exit(run_daily_report(city=args.city, dry_run=args.dry_run or env_dry_run))
