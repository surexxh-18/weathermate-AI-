"""Open-Meteo weather, geocoding, and reverse-geocoding integrations."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import requests

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
DEFAULT_TIMEOUT_SECONDS = 10

WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


class WeatherError(Exception):
    """Raised when location lookup or weather retrieval fails."""


def describe_weather_code(code: int | None) -> str:
    """Return a human-readable condition label for a WMO weather code."""
    if code is None:
        return "Unavailable"
    return WMO_WEATHER_CODES.get(code, f"Weather code {code}")


def _validate_coordinates(latitude: float, longitude: float) -> tuple[float, float]:
    """Validate and coerce geographic coordinates."""
    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError) as exc:
        raise WeatherError("Coordinates must be valid numbers.") from exc

    if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
        raise WeatherError("Coordinates are out of valid geographic range.")
    return lat, lon


def _get_json(
    url: str,
    *,
    params: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    service_name: str,
) -> dict[str, Any]:
    """Execute a GET request with timeout and uniform error handling."""
    try:
        response = requests.get(url, params=params, headers=headers, timeout=timeout)
        response.raise_for_status()
    except requests.Timeout as exc:
        raise WeatherError(f"{service_name} request timed out after {timeout}s.") from exc
    except requests.RequestException as exc:
        raise WeatherError(f"{service_name} request failed: {exc}") from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise WeatherError(f"{service_name} returned invalid JSON.") from exc

    if not isinstance(payload, dict):
        raise WeatherError(f"{service_name} returned an unexpected response format.")
    return payload


def _format_location_parts(*parts: str | None) -> str:
    """Join unique, non-empty location parts into a readable label."""
    seen: list[str] = []
    for part in parts:
        cleaned = (part or "").strip()
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return ", ".join(seen)


def search_locations(
    city_name: str,
    *,
    count: int = 5,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Search matching cities using the Open-Meteo Geocoding API."""
    query = (city_name or "").strip()
    if not query:
        raise WeatherError("Please enter a city name.")

    payload = _get_json(
        OPEN_METEO_GEOCODING_URL,
        params={
            "name": query,
            "count": count,
            "language": "en",
            "format": "json",
        },
        timeout=timeout,
        service_name="Open-Meteo Geocoding",
    )

    raw_results = payload.get("results") or []
    locations: list[dict[str, Any]] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        lat = item.get("latitude")
        lon = item.get("longitude")
        if lat is None or lon is None:
            continue

        display_name = _format_location_parts(
            item.get("name"),
            item.get("admin1"),
            item.get("country"),
        )
        locations.append(
            {
                "name": item.get("name") or query,
                "admin1": item.get("admin1") or "",
                "country": item.get("country") or "",
                "latitude": float(lat),
                "longitude": float(lon),
                "timezone": item.get("timezone") or "auto",
                "display_name": display_name or f"{lat:.4f}, {lon:.4f}",
            }
        )
    return locations


def reverse_geocode(
    latitude: float,
    longitude: float,
    *,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Convert coordinates into a readable place name using Nominatim."""
    lat, lon = _validate_coordinates(latitude, longitude)

    payload = _get_json(
        NOMINATIM_REVERSE_URL,
        params={
            "lat": lat,
            "lon": lon,
            "format": "jsonv2",
            "zoom": 10,
            "accept-language": "en",
        },
        headers={"User-Agent": "WeatherMate-AI/1.0 (personal-weather-assistant)"},
        timeout=timeout,
        service_name="Reverse Geocoding",
    )

    if payload.get("error"):
        raise WeatherError(f"Reverse geocoding could not resolve coordinates: {payload['error']}")

    address = payload.get("address") or {}
    locality = (
        address.get("city")
        or address.get("town")
        or address.get("village")
        or address.get("municipality")
        or address.get("suburb")
        or address.get("county")
    )
    region = address.get("state") or address.get("region")
    country = address.get("country")

    display_name = _format_location_parts(locality, region, country)
    if not display_name:
        display_name = (payload.get("display_name") or "").strip()
    if not display_name:
        raise WeatherError("Reverse geocoding returned no readable location name.")

    return {
        "name": locality or display_name,
        "admin1": region or "",
        "country": country or "",
        "latitude": lat,
        "longitude": lon,
        "display_name": display_name,
    }


def _find_current_hour_index(hourly_times: list[str], current_time: str | None) -> int | None:
    """Find the index in hourly_times matching current_time's hour."""
    if not hourly_times:
        return None
    if not current_time:
        return 0

    target_hour = f"{current_time[:13]}:00" if len(current_time) >= 13 else current_time
    if target_hour in hourly_times:
        return hourly_times.index(target_hour)

    try:
        current_dt = datetime.fromisoformat(current_time)
    except ValueError:
        return 0

    best_idx = 0
    best_diff: float | None = None
    for idx, ts in enumerate(hourly_times):
        try:
            dt = datetime.fromisoformat(ts)
        except ValueError:
            continue
        diff = abs((dt - current_dt).total_seconds())
        if best_diff is None or diff < best_diff:
            best_diff = diff
            best_idx = idx
    return best_idx


def _safe_hourly_value(series: Any, index: int | None) -> float | int | None:
    """Safely extract a value from an hourly forecast list."""
    if index is None or not isinstance(series, list) or not (0 <= index < len(series)):
        return None
    return series[index]


def fetch_weather(
    latitude: float,
    longitude: float,
    *,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Retrieve current and hourly weather metrics from Open-Meteo Forecast API."""
    lat, lon = _validate_coordinates(latitude, longitude)

    payload = _get_json(
        OPEN_METEO_FORECAST_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "current": (
                "temperature_2m,relative_humidity_2m,apparent_temperature,"
                "weather_code,wind_speed_10m"
            ),
            "hourly": "temperature_2m,precipitation_probability,uv_index",
            "timezone": "auto",
            "forecast_days": 1,
        },
        timeout=timeout,
        service_name="Open-Meteo Weather",
    )

    if payload.get("error"):
        reason = payload.get("reason") or "Unknown API error."
        raise WeatherError(f"Open-Meteo Weather error: {reason}")

    current = payload.get("current")
    if not isinstance(current, dict):
        raise WeatherError("Open-Meteo response is missing current weather data.")

    current_units = payload.get("current_units") or {}
    hourly = payload.get("hourly") or {}
    hourly_units = payload.get("hourly_units") or {}

    hourly_times = hourly.get("time") if isinstance(hourly.get("time"), list) else []
    current_time = current.get("time")
    hour_idx = _find_current_hour_index(hourly_times, current_time)

    weather_code_raw = current.get("weather_code")
    weather_code = int(weather_code_raw) if weather_code_raw is not None else None

    precip_prob = _safe_hourly_value(hourly.get("precipitation_probability"), hour_idx)
    uv_index = _safe_hourly_value(hourly.get("uv_index"), hour_idx)

    hourly_preview: list[dict[str, Any]] = []
    start_idx = hour_idx if hour_idx is not None else 0
    for idx in range(start_idx, min(start_idx + 8, len(hourly_times))):
        hourly_preview.append(
            {
                "time": hourly_times[idx],
                "temperature": _safe_hourly_value(hourly.get("temperature_2m"), idx),
                "precipitation_probability": _safe_hourly_value(
                    hourly.get("precipitation_probability"), idx
                ),
                "uv_index": _safe_hourly_value(hourly.get("uv_index"), idx),
            }
        )

    return {
        "latitude": float(payload.get("latitude", lat)),
        "longitude": float(payload.get("longitude", lon)),
        "timezone": payload.get("timezone") or "UTC",
        "timezone_abbreviation": payload.get("timezone_abbreviation") or "",
        "observation_time": current_time,
        "temperature": current.get("temperature_2m"),
        "temperature_unit": current_units.get("temperature_2m") or "°C",
        "feels_like": current.get("apparent_temperature"),
        "feels_like_unit": current_units.get("apparent_temperature") or "°C",
        "weather_code": weather_code,
        "condition": describe_weather_code(weather_code),
        "humidity": current.get("relative_humidity_2m"),
        "humidity_unit": current_units.get("relative_humidity_2m") or "%",
        "wind_speed": current.get("wind_speed_10m"),
        "wind_speed_unit": current_units.get("wind_speed_10m") or "km/h",
        "precipitation_probability": precip_prob,
        "precipitation_probability_unit": hourly_units.get("precipitation_probability") or "%",
        "uv_index": uv_index,
        "uv_index_unit": hourly_units.get("uv_index") or "UV",
        "hourly_preview": hourly_preview,
    }
