"""Groq AI weather recommendation agent and deterministic weather safety checks."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    RateLimitError,
)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_GROQ_TIMEOUT_SECONDS = 25.0

SEVERE_WEATHER_CODES: dict[int, str] = {
    65: "Heavy rain reported",
    67: "Heavy freezing rain reported",
    75: "Heavy snowfall reported",
    82: "Violent rain showers reported",
    86: "Heavy snow showers reported",
    95: "Thunderstorm activity reported",
    96: "Thunderstorm with slight hail reported",
    99: "Thunderstorm with heavy hail reported",
}

REQUIRED_AGENT_KEYS = (
    "weather_summary",
    "rain_preparation",
    "sun_protection",
    "weather_warnings",
    "general_preparation_advice",
)


class AgentError(Exception):
    """Raised when Groq configuration, API calls, or response validation fails."""


@dataclass(frozen=True)
class SafetyThresholds:
    """Configurable thresholds for deterministic Python weather safety checks."""

    heavy_rain_probability_pct: float = 70.0
    strong_wind_kmh: float = 40.0
    high_uv_index: float = 6.0
    extreme_high_temp_c: float = 35.0
    extreme_low_temp_c: float = 0.0

    @classmethod
    def from_env(cls) -> "SafetyThresholds":
        """Load optional threshold overrides from environment variables."""
        load_dotenv()

        def _float_env(name: str, default: float) -> float:
            raw = os.getenv(name)
            if raw is None or not raw.strip():
                return default
            try:
                return float(raw)
            except ValueError:
                return default

        return cls(
            heavy_rain_probability_pct=_float_env("SAFETY_RAIN_THRESHOLD", 70.0),
            strong_wind_kmh=_float_env("SAFETY_WIND_THRESHOLD", 40.0),
            high_uv_index=_float_env("SAFETY_UV_THRESHOLD", 6.0),
            extreme_high_temp_c=_float_env("SAFETY_HIGH_TEMP_THRESHOLD", 35.0),
            extreme_low_temp_c=_float_env("SAFETY_LOW_TEMP_THRESHOLD", 0.0),
        )


def evaluate_weather_safety(
    weather_data: dict[str, Any],
    thresholds: SafetyThresholds | None = None,
) -> list[dict[str, str]]:
    """Independently evaluate serious weather conditions using deterministic Python rules."""
    cfg = thresholds or SafetyThresholds.from_env()
    warnings: list[dict[str, str]] = []

    precip = weather_data.get("precipitation_probability")
    if isinstance(precip, (int, float)) and precip >= cfg.heavy_rain_probability_pct:
        warnings.append(
            {
                "category": "rain",
                "severity": "critical",
                "title": "Heavy rain risk",
                "message": (
                    f"Precipitation probability is {precip:.0f}% "
                    f"(threshold: {cfg.heavy_rain_probability_pct:.0f}%). "
                    "Carry waterproof gear, allow extra travel time, and watch for slick roads."
                ),
            }
        )

    wind = weather_data.get("wind_speed")
    wind_unit = weather_data.get("wind_speed_unit", "km/h")
    if isinstance(wind, (int, float)) and wind >= cfg.strong_wind_kmh:
        warnings.append(
            {
                "category": "wind",
                "severity": "critical",
                "title": "Strong wind advisory",
                "message": (
                    f"Wind speed is {wind:.1f} {wind_unit} "
                    f"(threshold: {cfg.strong_wind_kmh:.1f} {wind_unit}). "
                    "Avoid exposed areas, secure loose items, and use caution outdoors."
                ),
            }
        )

    uv = weather_data.get("uv_index")
    if isinstance(uv, (int, float)) and uv >= cfg.high_uv_index:
        uv_level = "Extreme" if uv >= 11 else "Very high" if uv >= 8 else "High"
        warnings.append(
            {
                "category": "uv",
                "severity": "critical",
                "title": f"{uv_level} UV exposure",
                "message": (
                    f"UV index is {uv:.1f} (threshold: {cfg.high_uv_index:.1f}). "
                    "Use SPF 30+ sunscreen, UV-blocking sunglasses, and seek shade during peak sun."
                ),
            }
        )

    temp = weather_data.get("temperature")
    feels_like = weather_data.get("feels_like")
    temp_unit = weather_data.get("temperature_unit", "°C")

    high_candidates = [v for v in (temp, feels_like) if isinstance(v, (int, float))]
    if high_candidates and max(high_candidates) >= cfg.extreme_high_temp_c:
        peak = max(high_candidates)
        warnings.append(
            {
                "category": "heat",
                "severity": "critical",
                "title": "Extreme heat warning",
                "message": (
                    f"Temperature/feels-like reached {peak:.1f}{temp_unit} "
                    f"(threshold: {cfg.extreme_high_temp_c:.1f}{temp_unit}). "
                    "Stay hydrated, limit strenuous outdoor activity, and seek cool shade."
                ),
            }
        )

    if high_candidates and min(high_candidates) <= cfg.extreme_low_temp_c:
        low = min(high_candidates)
        warnings.append(
            {
                "category": "cold",
                "severity": "critical",
                "title": "Extreme cold / freezing warning",
                "message": (
                    f"Temperature/feels-like dropped to {low:.1f}{temp_unit} "
                    f"(threshold: {cfg.extreme_low_temp_c:.1f}{temp_unit}). "
                    "Wear insulated layers, protect extremities, and watch for icy surfaces."
                ),
            }
        )

    weather_code = weather_data.get("weather_code")
    if isinstance(weather_code, int) and weather_code in SEVERE_WEATHER_CODES:
        warnings.append(
            {
                "category": "severe_condition",
                "severity": "critical",
                "title": "Severe weather condition",
                "message": (
                    f"{SEVERE_WEATHER_CODES[weather_code]} (WMO code {weather_code}). "
                    "Postpone non-essential outdoor exposure until conditions improve."
                ),
            }
        )

    return warnings


def _format_metric(value: Any, unit: str = "") -> str:
    """Format a weather measurement without inventing missing data."""
    if value is None:
        return "Unavailable"
    if unit:
        return f"{value} {unit}".strip()
    return str(value)


def _load_groq_config() -> tuple[str, str]:
    """Read and validate Groq credentials and model name from environment."""
    load_dotenv()

    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not api_key or api_key == "your_groq_api_key":
        raise AgentError(
            "Missing or placeholder GROQ_API_KEY. Set a valid GROQ_API_KEY in .env or environment variables."
        )

    model = (os.getenv("GROQ_MODEL") or "").strip()
    if not model or model == "your_supported_model":
        model = DEFAULT_GROQ_MODEL

    return api_key, model


def _normalize_list_field(value: Any, field_name: str) -> list[str]:
    """Validate and normalize a list-of-strings field from AI JSON output."""
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise AgentError(f"Groq response field '{field_name}' was empty.")
        return [cleaned]
    if isinstance(value, list):
        items = [str(item).strip() for item in value if str(item).strip()]
        if not items:
            raise AgentError(f"Groq response field '{field_name}' contained no items.")
        return items
    raise AgentError(f"Groq response field '{field_name}' has invalid type.")


def _normalize_text_field(value: Any, field_name: str) -> str:
    """Validate and normalize a text field from AI JSON output."""
    if isinstance(value, list):
        joined = " ".join(str(item).strip() for item in value if str(item).strip())
        if not joined:
            raise AgentError(f"Groq response field '{field_name}' was empty.")
        return joined
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise AgentError(f"Groq response field '{field_name}' was empty.")
        return cleaned
    raise AgentError(f"Groq response field '{field_name}' has invalid type.")


def validate_agent_response(raw_content: str) -> dict[str, Any]:
    """Parse and validate structured JSON returned by Groq."""
    if not raw_content or not raw_content.strip():
        raise AgentError("Groq returned an empty response.")

    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise AgentError(f"Groq returned malformed JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise AgentError("Groq response JSON must be an object.")

    missing = [key for key in REQUIRED_AGENT_KEYS if key not in parsed]
    if missing:
        raise AgentError(
            f"Groq response JSON is missing required fields: {', '.join(missing)}."
        )

    return {
        "weather_summary": _normalize_text_field(
            parsed["weather_summary"], "weather_summary"
        ),
        "rain_preparation": _normalize_text_field(
            parsed["rain_preparation"], "rain_preparation"
        ),
        "sun_protection": _normalize_text_field(
            parsed["sun_protection"], "sun_protection"
        ),
        "weather_warnings": _normalize_list_field(
            parsed["weather_warnings"], "weather_warnings"
        ),
        "general_preparation_advice": _normalize_text_field(
            parsed["general_preparation_advice"], "general_preparation_advice"
        ),
    }


def generate_weather_recommendations(
    location_name: str,
    weather_data: dict[str, Any],
    *,
    safety_warnings: list[dict[str, str]] | None = None,
    timeout: float = DEFAULT_GROQ_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Call Groq AI with verified weather data and return validated recommendations."""
    api_key, model = _load_groq_config()
    deterministic_warnings = (
        safety_warnings
        if safety_warnings is not None
        else evaluate_weather_safety(weather_data)
    )

    weather_snapshot = {
        "location": location_name,
        "observation_time": weather_data.get("observation_time") or "Unavailable",
        "timezone": weather_data.get("timezone") or "Unavailable",
        "temperature": _format_metric(
            weather_data.get("temperature"), weather_data.get("temperature_unit", "°C")
        ),
        "feels_like_temperature": _format_metric(
            weather_data.get("feels_like"), weather_data.get("feels_like_unit", "°C")
        ),
        "condition": weather_data.get("condition") or "Unavailable",
        "humidity": _format_metric(
            weather_data.get("humidity"), weather_data.get("humidity_unit", "%")
        ),
        "wind_speed": _format_metric(
            weather_data.get("wind_speed"), weather_data.get("wind_speed_unit", "km/h")
        ),
        "precipitation_probability": _format_metric(
            weather_data.get("precipitation_probability"),
            weather_data.get("precipitation_probability_unit", "%"),
        ),
        "uv_index": _format_metric(weather_data.get("uv_index")),
        "deterministic_safety_warnings": [
            f"{w['title']}: {w['message']}" for w in deterministic_warnings
        ],
    }

    system_prompt = (
        "You are WeatherMate AI, a concise personal weather analyst. "
        "Base every statement strictly on the provided weather measurements. "
        "Never invent, alter, or guess missing weather values—if a metric is 'Unavailable', "
        "acknowledge that it is unavailable rather than fabricating a number. "
        "Never contradict, remove, or downplay any deterministic_safety_warnings provided in the input. "
        "Do NOT include clothing recommendations, travel guidance, cycling, walking, or transportation advice. "
        "Return ONLY a valid JSON object with these exact keys:\n"
        "- weather_summary: concise 1-2 sentence overview of current weather conditions\n"
        "- rain_preparation: concise paragraph string focused on rain probability and weather readiness\n"
        "- sun_protection: concise paragraph string focused on UV index and sun exposure\n"
        "- weather_warnings: array of 1-4 concise strings (include 'No severe weather warnings.' if safe and no deterministic warnings exist)\n"
        "- general_preparation_advice: concise weather-readiness paragraph string (without clothing or travel advice)"
    )

    user_prompt = (
        "Analyze the following verified real-time weather data and generate practical preparation advice:\n"
        f"{json.dumps(weather_snapshot, indent=2)}"
    )

    client = Groq(api_key=api_key, timeout=timeout)
    try:
        completion = client.chat.completions.create(
            model=model,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
    except AuthenticationError as exc:
        raise AgentError(
            "Groq authentication failed. Verify that GROQ_API_KEY is valid."
        ) from exc
    except RateLimitError as exc:
        raise AgentError(
            "Groq rate limit or quota exceeded. Please wait and try again."
        ) from exc
    except APITimeoutError as exc:
        raise AgentError(f"Groq API request timed out after {timeout}s.") from exc
    except APIConnectionError as exc:
        raise AgentError(f"Could not connect to Groq API: {exc}") from exc
    except APIStatusError as exc:
        raise AgentError(
            f"Groq API returned HTTP {exc.status_code}: {exc.message}"
        ) from exc
    except APIError as exc:
        raise AgentError(f"Groq API error: {exc}") from exc

    choices = getattr(completion, "choices", None) or []
    if not choices or not getattr(choices[0], "message", None):
        raise AgentError("Groq returned no completion choices.")

    raw_content = choices[0].message.content or ""
    validated = validate_agent_response(raw_content)
    validated["model_used"] = model
    return validated
