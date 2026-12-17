"""Gmail SMTP email validation, Weather + News report formatting, and delivery."""

from __future__ import annotations

import os
import re
import smtplib
import ssl
from email.message import EmailMessage
from html import escape
from typing import Any

from dotenv import load_dotenv

GMAIL_SMTP_HOST = "smtp.gmail.com"
GMAIL_SMTP_PORT = 587
DEFAULT_SMTP_TIMEOUT_SECONDS = 15

EMAIL_REGEX = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$"
)


class EmailError(Exception):
    """Raised when email validation, configuration, or SMTP delivery fails."""


def validate_email_address(email: str) -> str:
    """Validate and normalize a recipient email address."""
    cleaned = (email or "").strip()
    if not cleaned or len(cleaned) > 254 or not EMAIL_REGEX.match(cleaned):
        raise EmailError("Please enter a valid recipient email address.")
    return cleaned


def _load_gmail_credentials() -> tuple[str, str]:
    """Read Gmail SMTP credentials from environment variables without exposing secrets."""
    load_dotenv()

    sender = (os.getenv("GMAIL_ADDRESS") or "").strip()
    app_password = (os.getenv("GMAIL_APP_PASSWORD") or "").strip()

    if not sender or sender == "your_gmail_address":
        raise EmailError(
            "Missing GMAIL_ADDRESS. Set your Gmail address in .env or environment variables."
        )
    if not EMAIL_REGEX.match(sender):
        raise EmailError("Configured GMAIL_ADDRESS is not a valid email address.")
    if not app_password or app_password == "your_gmail_app_password":
        raise EmailError(
            "Missing GMAIL_APP_PASSWORD. Set your Gmail App Password in .env or environment variables."
        )

    return sender, app_password


def _fmt_metric(value: Any, unit: str = "") -> str:
    """Format a weather metric cleanly for the report."""
    if value is None:
        return "N/A"
    return f"{value} {unit}".strip() if unit else str(value)


def _short_location(location_name: str) -> str:
    """Extract a concise city label for email subjects."""
    cleaned = (location_name or "").strip()
    if not cleaned:
        return "Your Location"
    return cleaned.split(",")[0].strip() or cleaned


def _condition_emoji(weather_data: dict[str, Any]) -> str:
    """Choose a weather condition emoji from WMO code or condition text."""
    code = weather_data.get("weather_code")
    condition = (weather_data.get("condition") or "").lower()

    if code in (95, 96, 99) or "thunderstorm" in condition:
        return "⛈️"
    if code in (71, 73, 75, 77, 85, 86) or "snow" in condition:
        return "❄️"
    if code in (51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82) or any(
        w in condition for w in ("rain", "drizzle", "shower")
    ):
        return "🌧️"
    if code in (45, 48) or "fog" in condition:
        return "🌫️"
    if code == 3 or "overcast" in condition:
        return "☁️"
    if code == 2 or "partly cloudy" in condition:
        return "⛅"
    if code in (0, 1) or "clear" in condition:
        return "☀️"
    return "🌤️"


def _warning_emoji(title_or_msg: str, category: str | None = None) -> str:
    """Select an appropriate warning emoji based on category or text."""
    if category == "rain":
        return "🌧️"
    if category == "wind":
        return "🌬️"
    if category == "uv":
        return "☀️"
    if category == "heat":
        return "🔥"
    if category == "cold":
        return "❄️"
    if category == "severe_condition":
        return "⛈️" if "thunder" in title_or_msg.lower() else "⚠️"

    lowered = (title_or_msg or "").lower()
    if "thunder" in lowered or "storm" in lowered:
        return "⛈️"
    if "rain" in lowered or "shower" in lowered or "drizzle" in lowered:
        return "🌧️"
    if "wind" in lowered or "gust" in lowered:
        return "🌬️"
    if "heat" in lowered or "hot" in lowered:
        return "🔥"
    if "cold" in lowered or "freez" in lowered or "snow" in lowered or "ice" in lowered:
        return "❄️"
    if "uv" in lowered or "sun" in lowered:
        return "☀️"
    return "⚠️"


def build_email_subject(
    location_name: str,
    weather_data: dict[str, Any],
    safety_warnings: list[dict[str, str]],
) -> str:
    """Generate a dynamic, weather-accurate email subject line."""
    city = _short_location(location_name)
    categories = {w.get("category") for w in safety_warnings}
    code = weather_data.get("weather_code")
    condition = (weather_data.get("condition") or "").lower()
    precip = weather_data.get("precipitation_probability")
    temp = weather_data.get("temperature")
    wind = weather_data.get("wind_speed")
    uv = weather_data.get("uv_index")

    if code in (95, 96, 99) or "thunderstorm" in condition:
        return f"⛈️ Storm Alert – Weather & News Digest ({city})"
    if (
        "rain" in categories
        or (isinstance(precip, (int, float)) and precip >= 60)
        or any(w in condition for w in ("rain", "drizzle", "shower"))
    ):
        return f"🌧️ Rain Alert – Weather & News Digest ({city})"
    if "heat" in categories or (isinstance(temp, (int, float)) and temp >= 35):
        return f"🔥 Heat Alert – Weather & News Digest ({city})"
    if (
        "cold" in categories
        or (isinstance(temp, (int, float)) and temp <= 10)
        or "snow" in condition
    ):
        return f"❄️ Cold Weather – Weather & News Digest ({city})"
    if "wind" in categories or (isinstance(wind, (int, float)) and wind >= 35):
        return f"🌬️ Wind Alert – Weather & News Digest ({city})"
    if "uv" in categories or (isinstance(uv, (int, float)) and uv >= 6):
        return f"☀️ High UV Alert – Weather & News Digest ({city})"
    if code in (2, 3, 45, 48) or any(w in condition for w in ("cloud", "overcast", "fog")):
        return f"⛅ WeatherMate AI – Daily Weather & News Digest ({city})"
    return f"☀️ WeatherMate AI – Daily Weather & News Digest ({city})"


def _collect_warnings(
    safety_warnings: list[dict[str, str]],
    recommendations: dict[str, Any] | None,
) -> list[tuple[str, str, bool]]:
    """Collect authoritative Python warnings first, then applicable AI warnings."""
    items: list[tuple[str, str, bool]] = []
    for w in safety_warnings:
        emoji = _warning_emoji(w.get("title", ""), category=w.get("category"))
        items.append((emoji, f"{w['title']}: {w['message']}", True))

    if recommendations:
        for ai_warn in recommendations.get("weather_warnings", []):
            cleaned = str(ai_warn).strip()
            if not cleaned:
                continue
            lowered = cleaned.lower()
            if "no severe weather warning" in lowered or "no critical" in lowered:
                continue
            items.append((_warning_emoji(cleaned), cleaned, False))

    return items


def _append_news_text_section(
    lines: list[str],
    heading: str,
    articles: list[dict[str, str]],
) -> None:
    """Append a formatted news section to plain-text email output."""
    lines.extend(["", heading, "-" * len(heading)])
    if not articles:
        lines.append("  No articles available from configured feeds.")
        return

    for idx, article in enumerate(articles, start=1):
        lines.append(f"  {idx}. {article.get('title', 'Untitled')}")
        lines.append(f"     Summary: {article.get('summary', 'Unavailable')}")
        lines.append(
            f"     Source: {article.get('source', 'Unknown')} | "
            f"Published: {article.get('published', 'N/A')}"
        )
        lines.append(f"     URL: {article.get('url', '')}")


def format_weather_report_text(
    location_name: str,
    weather_data: dict[str, Any],
    safety_warnings: list[dict[str, str]],
    recommendations: dict[str, Any] | None = None,
    news_data: dict[str, Any] | None = None,
) -> str:
    """Build an emoji-enhanced plain-text Weather + News report."""
    cond_emoji = _condition_emoji(weather_data)
    subject_line = build_email_subject(location_name, weather_data, safety_warnings)

    lines: list[str] = [
        subject_line,
        "=" * len(subject_line),
        f"📍 Location: {location_name}",
        f"🌐 Coordinates: {weather_data.get('latitude', 'N/A')}, {weather_data.get('longitude', 'N/A')}",
        f"🕒 Observed: {weather_data.get('observation_time') or 'N/A'} ({weather_data.get('timezone') or 'UTC'})",
        "",
        "🌤️ TODAY'S WEATHER",
        "-" * 22,
        f"{cond_emoji} Condition: {weather_data.get('condition') or 'N/A'}",
        f"🌡️ Temperature: {_fmt_metric(weather_data.get('temperature'), weather_data.get('temperature_unit', '°C'))}",
        f"🥶 Feels Like: {_fmt_metric(weather_data.get('feels_like'), weather_data.get('feels_like_unit', '°C'))}",
        f"💧 Humidity: {_fmt_metric(weather_data.get('humidity'), weather_data.get('humidity_unit', '%'))}",
        f"🌬️ Wind Speed: {_fmt_metric(weather_data.get('wind_speed'), weather_data.get('wind_speed_unit', 'km/h'))}",
        (
            "🌧️ Rain Probability: "
            f"{_fmt_metric(weather_data.get('precipitation_probability'), weather_data.get('precipitation_probability_unit', '%'))}"
        ),
        f"☀️ UV Index: {_fmt_metric(weather_data.get('uv_index'))}",
    ]

    warnings = _collect_warnings(safety_warnings, recommendations)
    lines.extend(["", "⚠️ WEATHER WARNINGS", "-" * 22])
    if warnings:
        for emoji, text, is_critical in warnings:
            prefix = "[CRITICAL SAFETY ALERT] " if is_critical else ""
            lines.append(f"  {emoji} {prefix}{text}")
    else:
        lines.append("  ✅ No weather warnings or critical safety thresholds triggered.")

    lines.extend(["", "💡 AI WEATHER ANALYSIS", "-" * 24])
    if recommendations:
        lines.append(
            f"  🌤️ Summary: {recommendations.get('weather_summary', 'N/A')}"
        )
        lines.append(
            f"  ☔ Rain prep: {recommendations.get('rain_preparation', 'N/A')}"
        )
        lines.append(
            f"  🧴 Sun protection: {recommendations.get('sun_protection', 'N/A')}"
        )
        lines.append(
            f"  ✨ Preparation advice: {recommendations.get('general_preparation_advice', 'N/A')}"
        )
    else:
        lines.append("  AI weather analysis was not available when this report was generated.")

    if news_data is not None:
        _append_news_text_section(
            lines,
            "🌍 INTERNATIONAL NEWS (TOP 2)",
            news_data.get("international") or [],
        )
        _append_news_text_section(
            lines,
            "🇮🇳 INDIAN NEWS (TOP 2)",
            news_data.get("india") or [],
        )

    lines.extend(["", "— Sent by WeatherMate AI (Open-Meteo • Groq AI • Live RSS News)"])
    return "\n".join(lines)


def _metric_card_html(emoji: str, label: str, value: str) -> str:
    """Render a single inline-styled metric card cell."""
    return f"""
    <td width="50%" valign="top" style="padding: 5px;">
      <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="border-collapse: collapse; background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;">
        <tr>
          <td style="padding: 10px 12px;">
            <div style="font-size: 12px; color: #64748b; margin-bottom: 3px;">{escape(emoji)} {escape(label)}</div>
            <div style="font-size: 16px; font-weight: 700; color: #0f172a;">{escape(value)}</div>
          </td>
        </tr>
      </table>
    </td>
    """


def _render_news_cards_html(articles: list[dict[str, str]]) -> str:
    """Render clean email-safe cards for news articles."""
    if not articles:
        return (
            '<p style="margin: 0; font-size: 14px; color: #64748b;">'
            "No articles available from configured feeds.</p>"
        )

    cards = []
    for article in articles:
        title = escape(article.get("title") or "Untitled")
        summary = escape(article.get("summary") or "Summary unavailable.")
        source = escape(article.get("source") or "Unknown")
        published = escape(article.get("published") or "Date unavailable")
        url = escape(article.get("url") or "#")
        cards.append(
            f"""
            <tr>
              <td style="padding: 12px 14px; background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;">
                <div style="font-size: 15px; font-weight: 700; line-height: 1.35; margin-bottom: 5px;">
                  <a href="{url}" style="color: #1d4ed8; text-decoration: none;">{title}</a>
                </div>
                <div style="font-size: 13px; color: #334155; line-height: 1.45; margin-bottom: 6px;">
                  {summary}
                </div>
                <div style="font-size: 12px; color: #64748b;">
                  📰 {source} &bull; 🕒 {published} &bull;
                  <a href="{url}" style="color: #1d4ed8; text-decoration: underline;">Read full article</a>
                </div>
              </td>
            </tr>
            <tr><td style="height: 8px; font-size: 0; line-height: 0;">&nbsp;</td></tr>
            """
        )

    return (
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
        'style="border-collapse: collapse;">'
        + "".join(cards)
        + "</table>"
    )


def format_weather_report_html(
    location_name: str,
    weather_data: dict[str, Any],
    safety_warnings: list[dict[str, str]],
    recommendations: dict[str, Any] | None = None,
    news_data: dict[str, Any] | None = None,
) -> str:
    """Build a mobile-responsive, Gmail-compatible HTML Weather + News report."""
    cond_emoji = _condition_emoji(weather_data)
    condition_str = str(weather_data.get("condition") or "N/A")
    temp_str = _fmt_metric(
        weather_data.get("temperature"), weather_data.get("temperature_unit", "°C")
    )
    feels_str = _fmt_metric(
        weather_data.get("feels_like"), weather_data.get("feels_like_unit", "°C")
    )
    humidity_str = _fmt_metric(
        weather_data.get("humidity"), weather_data.get("humidity_unit", "%")
    )
    wind_str = _fmt_metric(
        weather_data.get("wind_speed"), weather_data.get("wind_speed_unit", "km/h")
    )
    rain_str = _fmt_metric(
        weather_data.get("precipitation_probability"),
        weather_data.get("precipitation_probability_unit", "%"),
    )
    uv_str = _fmt_metric(weather_data.get("uv_index"))
    obs_time = str(weather_data.get("observation_time") or "N/A")
    tz_name = str(weather_data.get("timezone") or "UTC")

    warnings = _collect_warnings(safety_warnings, recommendations)
    if warnings:
        warning_rows = []
        for emoji, text, is_critical in warnings:
            row_bg = "#fef2f2" if is_critical else "#fffbeb"
            row_border = "#fecaca" if is_critical else "#fde68a"
            text_color = "#991b1b" if is_critical else "#92400e"
            badge = (
                '<span style="display: inline-block; background-color: #dc2626; color: #ffffff; '
                'font-size: 10px; font-weight: 700; padding: 2px 6px; border-radius: 4px; '
                'margin-right: 6px; vertical-align: middle;">SAFETY ALERT</span>'
                if is_critical
                else ""
            )
            warning_rows.append(
                f"""
                <tr>
                  <td style="padding: 10px 12px; background-color: {row_bg}; border: 1px solid {row_border}; border-radius: 8px; font-size: 14px; color: {text_color}; line-height: 1.45;">
                    <span style="font-size: 16px; margin-right: 6px;">{escape(emoji)}</span>
                    {badge}{escape(text)}
                  </td>
                </tr>
                <tr><td style="height: 6px; font-size: 0; line-height: 0;">&nbsp;</td></tr>
                """
            )
        warnings_block = (
            '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
            'style="border-collapse: collapse;">'
            + "".join(warning_rows)
            + "</table>"
        )
    else:
        warnings_block = """
        <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="border-collapse: collapse;">
          <tr>
            <td style="padding: 10px 12px; background-color: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 8px; font-size: 14px; color: #166534;">
              ✅ No weather warnings or critical safety thresholds triggered.
            </td>
          </tr>
        </table>
        """

    if recommendations:
        ai_block = f"""
        <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="border-collapse: collapse; background-color: #eff6ff; border: 1px solid #bfdbfe; border-radius: 10px;">
          <tr>
            <td style="padding: 14px; font-size: 14px; color: #1e3a8a; line-height: 1.55;">
              <p style="margin: 0 0 8px 0;"><strong>🌤️ Summary:</strong> {escape(str(recommendations.get("weather_summary", "N/A")))}</p>
              <p style="margin: 0 0 8px 0;"><strong>☔ Rain preparation:</strong> {escape(str(recommendations.get("rain_preparation", "N/A")))}</p>
              <p style="margin: 0 0 8px 0;"><strong>🧴 Sun protection:</strong> {escape(str(recommendations.get("sun_protection", "N/A")))}</p>
              <p style="margin: 0;"><strong>✨ Preparation advice:</strong> {escape(str(recommendations.get("general_preparation_advice", "N/A")))}</p>
            </td>
          </tr>
        </table>
        """
    else:
        ai_block = (
            '<p style="margin: 0; font-size: 14px; color: #475569;">'
            "AI weather analysis was not available when this report was generated.</p>"
        )

    news_sections = ""
    if news_data is not None:
        intl_html = _render_news_cards_html(news_data.get("international") or [])
        india_html = _render_news_cards_html(news_data.get("india") or [])
        news_sections = f"""
        <!-- International News -->
        <tr>
          <td style="padding: 14px 20px 6px 20px;">
            <h2 style="margin: 0 0 10px 0; font-size: 17px; color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px;">
              🌍 International News (Top 2)
            </h2>
            {intl_html}
          </td>
        </tr>

        <!-- Indian News -->
        <tr>
          <td style="padding: 10px 20px 16px 20px;">
            <h2 style="margin: 0 0 10px 0; font-size: 17px; color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px;">
              🇮🇳 Indian News (Top 2)
            </h2>
            {india_html}
          </td>
        </tr>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>WeatherMate AI Digest</title>
  </head>
  <body style="margin: 0; padding: 0; background-color: #f1f5f9; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif; color: #1e293b;">
    <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="border-collapse: collapse; background-color: #f1f5f9; padding: 20px 10px;">
      <tr>
        <td align="center" style="padding: 16px 8px;">
          <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="max-width: 640px; border-collapse: collapse; background-color: #ffffff; border-radius: 14px; overflow: hidden; border: 1px solid #e2e8f0;">
            <!-- Header -->
            <tr>
              <td style="background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 100%); background-color: #1d4ed8; padding: 22px 20px; color: #ffffff;">
                <div style="font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase; color: #bfdbfe; font-weight: 700; margin-bottom: 4px;">
                  WeatherMate AI
                </div>
                <h1 style="margin: 0 0 6px 0; font-size: 22px; line-height: 1.3; color: #ffffff;">
                  {escape(cond_emoji)} Daily Weather &amp; News Digest
                </h1>
                <div style="font-size: 14px; color: #e2e8f0; line-height: 1.4;">
                  📍 {escape(location_name)}<br />
                  🕒 Observed {escape(obs_time)} ({escape(tz_name)})
                </div>
              </td>
            </tr>

            <!-- Today's Weather -->
            <tr>
              <td style="padding: 18px 20px 8px 20px;">
                <h2 style="margin: 0 0 10px 0; font-size: 17px; color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px;">
                  🌤️ Today's Weather &mdash; {escape(cond_emoji)} {escape(condition_str)}
                </h2>
                <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="border-collapse: collapse;">
                  <tr>
                    {_metric_card_html("🌡️", "Temperature", temp_str)}
                    {_metric_card_html("🥶", "Feels Like", feels_str)}
                  </tr>
                  <tr>
                    {_metric_card_html("💧", "Humidity", humidity_str)}
                    {_metric_card_html("🌬️", "Wind Speed", wind_str)}
                  </tr>
                  <tr>
                    {_metric_card_html("🌧️", "Rain Probability", rain_str)}
                    {_metric_card_html("☀️", "UV Index", uv_str)}
                  </tr>
                </table>
                <div style="margin-top: 6px; padding: 8px 12px; background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; font-size: 13px; color: #334155;">
                  📍 <strong>Location:</strong> {escape(location_name)}
                </div>
              </td>
            </tr>

            <!-- Weather Warnings -->
            <tr>
              <td style="padding: 14px 20px 6px 20px;">
                <h2 style="margin: 0 0 10px 0; font-size: 17px; color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px;">
                  ⚠️ Weather Warnings
                </h2>
                {warnings_block}
              </td>
            </tr>

            <!-- AI Weather Analysis -->
            <tr>
              <td style="padding: 14px 20px 10px 20px;">
                <h2 style="margin: 0 0 10px 0; font-size: 17px; color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px;">
                  💡 AI Weather Analysis
                </h2>
                {ai_block}
              </td>
            </tr>

            {news_sections}

            <!-- Footer -->
            <tr>
              <td style="background-color: #f8fafc; border-top: 1px solid #e2e8f0; padding: 14px 20px; font-size: 12px; color: #64748b; text-align: center; line-height: 1.5;">
                Generated by <strong>WeatherMate AI</strong> &bull; Open-Meteo Weather &bull;
                Python Safety Checks &bull; Groq AI &bull; Live RSS News
              </td>
            </tr>
          </table>
        </td>
      </tr>
    </table>
  </body>
</html>
"""


def send_weather_report(
    recipient_email: str,
    location_name: str,
    weather_data: dict[str, Any],
    safety_warnings: list[dict[str, str]],
    recommendations: dict[str, Any] | None = None,
    news_data: dict[str, Any] | None = None,
    *,
    timeout: int = DEFAULT_SMTP_TIMEOUT_SECONDS,
) -> str:
    """Send the formatted Weather + News report via Gmail SMTP (STARTTLS)."""
    recipient = validate_email_address(recipient_email)
    sender, app_password = _load_gmail_credentials()

    subject = build_email_subject(location_name, weather_data, safety_warnings)
    text_body = format_weather_report_text(
        location_name, weather_data, safety_warnings, recommendations, news_data
    )
    html_body = format_weather_report_html(
        location_name, weather_data, safety_warnings, recommendations, news_data
    )

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")

    context = ssl.create_default_context()
    try:
        with smtplib.SMTP(GMAIL_SMTP_HOST, GMAIL_SMTP_PORT, timeout=timeout) as server:
            server.ehlo()
            server.starttls(context=context)
            server.ehlo()
            server.login(sender, app_password)
            server.send_message(msg)
    except smtplib.SMTPAuthenticationError as exc:
        raise EmailError(
            "Gmail SMTP authentication failed. Verify GMAIL_ADDRESS and your 16-character GMAIL_APP_PASSWORD."
        ) from exc
    except smtplib.SMTPConnectError as exc:
        raise EmailError("Could not connect to Gmail SMTP server (smtp.gmail.com:587).") from exc
    except smtplib.SMTPException as exc:
        raise EmailError(f"SMTP error while sending email: {exc}") from exc
    except (TimeoutError, OSError) as exc:
        raise EmailError(f"Network error while sending email: {exc}") from exc

    return f"Weather report sent successfully to {recipient}."
