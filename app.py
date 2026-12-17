"""WeatherMate AI - Personal Weather Preparation Assistant (Streamlit UI)."""

from __future__ import annotations

import os
from datetime import datetime, time
from typing import Any
from zoneinfo import ZoneInfo

import streamlit as st
from dotenv import load_dotenv

from agent import (
    DEFAULT_GROQ_MODEL,
    AgentError,
    SafetyThresholds,
    evaluate_weather_safety,
    generate_weather_recommendations,
)
from email_service import EmailError, send_weather_report
from news_service import NewsError, fetch_all_news
from schedule_database import list_execution_history, list_schedules
from scheduler_service import (
    COMMON_TIMEZONES,
    DEFAULT_TIMEZONE,
    SchedulerError,
    create_daily_schedule,
    create_one_time_schedule,
    delete_schedule,
    disable_schedule,
    get_scheduler,
    pause_schedule,
    resume_schedule,
)
from weather import WeatherError, fetch_weather, reverse_geocode, search_locations

load_dotenv()

st.set_page_config(
    page_title="WeatherMate AI",
    page_icon=":material/partly_cloudy_day:",
    layout="wide",
)


@st.cache_resource
def _init_background_scheduler():
    """Start the singleton APScheduler instance once per Streamlit process."""
    return get_scheduler()


_init_background_scheduler()

_GEO_HTML = """
<div class="geo-wrap">
  <button id="detect-btn" type="button" class="geo-btn">
    <span id="btn-label">Detect my location (Browser GPS)</span>
  </button>
  <div id="geo-status" class="geo-status" aria-live="polite"></div>
</div>
"""

_GEO_CSS = """
.geo-wrap {
  display: flex;
  flex-direction: column;
  gap: 0.45rem;
  font-family: var(--st-font, sans-serif);
}
.geo-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.4rem;
  padding: 0.5rem 0.9rem;
  border-radius: var(--st-button-radius, 0.5rem);
  border: 1px solid var(--st-widget-border-color, #d0d7de);
  background: var(--st-primary-color, #ff4b4b);
  color: #ffffff;
  font-family: var(--st-font, sans-serif);
  font-size: var(--st-base-font-size, 0.95rem);
  font-weight: 600;
  cursor: pointer;
  width: 100%;
  transition: opacity 0.15s ease;
}
.geo-btn:hover:not(:disabled) {
  opacity: 0.9;
}
.geo-btn:disabled {
  opacity: 0.65;
  cursor: wait;
}
.geo-status {
  font-size: 0.85rem;
  color: var(--st-text-color, #31333f);
  min-height: 1.1rem;
}
"""

_GEO_JS = """
export default function (component) {
  const { parentElement, setTriggerValue } = component;
  const btn = parentElement.querySelector("#detect-btn");
  const label = parentElement.querySelector("#btn-label");
  const statusEl = parentElement.querySelector("#geo-status");
  if (!btn || !label || !statusEl) return;

  btn.onclick = () => {
    if (!navigator.geolocation) {
      const msg = "Browser geolocation is not supported in this browser.";
      statusEl.textContent = msg;
      setTriggerValue("geo_result", {
        status: "error",
        code: "UNSUPPORTED",
        message: msg,
        requestId: Date.now(),
      });
      return;
    }

    btn.disabled = true;
    label.textContent = "Detecting GPS coordinates...";
    statusEl.textContent = "Waiting for browser location permission...";

    navigator.geolocation.getCurrentPosition(
      (position) => {
        btn.disabled = false;
        label.textContent = "Detect my location (Browser GPS)";
        statusEl.textContent = "Coordinates received. Loading weather...";
        setTriggerValue("geo_result", {
          status: "success",
          latitude: position.coords.latitude,
          longitude: position.coords.longitude,
          accuracy: position.coords.accuracy,
          requestId: Date.now(),
        });
      },
      (err) => {
        btn.disabled = false;
        label.textContent = "Detect my location (Browser GPS)";
        let message = "Unable to detect browser location.";
        if (err.code === 1) {
          message = "GPS permission was denied. Allow location access or enter a city manually.";
        } else if (err.code === 2) {
          message = "Location information is currently unavailable.";
        } else if (err.code === 3) {
          message = "GPS request timed out. Try again or enter a city manually.";
        } else if (err.message) {
          message = err.message;
        }
        statusEl.textContent = message;
        setTriggerValue("geo_result", {
          status: "error",
          code: String(err.code ?? "UNKNOWN"),
          message: message,
          requestId: Date.now(),
        });
      },
      {
        enableHighAccuracy: true,
        timeout: 10000,
        maximumAge: 60000,
      }
    );
  };
}
"""

_GEOLOCATION_COMPONENT = st.components.v2.component(
    "weathermate_browser_geolocation",
    html=_GEO_HTML,
    css=_GEO_CSS,
    js=_GEO_JS,
)


def _init_session_state() -> None:
    """Initialize all Streamlit session state keys in one clear place."""
    defaults: dict[str, Any] = {
        "selected_location": None,
        "location_source": None,
        "location_warning": None,
        "location_error": None,
        "city_candidates": [],
        "weather_data": None,
        "weather_error": None,
        "ai_recommendations": None,
        "ai_error": None,
        "last_geo_request_id": None,
        "email_status": None,
        "sched_location_candidates": [],
        "sched_selected_location": None,
        "sched_location_error": None,
        "sched_feedback": None,
        "confirm_disable_id": None,
        "confirm_delete_id": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _fmt_metric_value(value: Any, unit: str = "") -> str:
    """Format a metric value safely without fabricating missing numbers."""
    if value is None:
        return "N/A"
    return f"{value} {unit}".strip() if unit else str(value)


def _is_env_configured(var_name: str, placeholder: str) -> bool:
    """Check whether an environment variable is set to a non-placeholder value."""
    val = (os.getenv(var_name) or "").strip()
    return bool(val and val != placeholder)


@st.cache_data(ttl="10m", show_spinner=False)
def _load_cached_news() -> tuple[dict[str, Any] | None, str | None]:
    """Fetch and cache top International and Indian news articles."""
    try:
        return fetch_all_news(limit_per_category=2), None
    except NewsError as exc:
        return None, str(exc)


def _render_news_column(title: str, articles: list[dict[str, str]]) -> None:
    """Render a category of news articles in clean Streamlit cards."""
    st.markdown(f"**{title}**")
    if not articles:
        st.info("No articles available from configured feeds.")
        return

    for article in articles:
        with st.container(border=True):
            st.markdown(f"**[{article['title']}]({article['url']})**")
            st.write(article["summary"])
            st.caption(
                f"Source: {article['source']} • Published: {article['published']}"
            )
            st.caption(f"URL: {article['url']}")


def _format_iso_timestamp(iso_value: str | None) -> str:
    """Format an ISO 8601 timestamp cleanly for table and status display."""
    if not iso_value:
        return "—"
    try:
        dt = datetime.fromisoformat(iso_value)
        return dt.strftime("%Y-%m-%d %H:%M (%Z)") if dt.tzinfo else dt.strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return str(iso_value)


def _render_email_scheduler() -> None:
    """Render the Email Scheduler creation, management, and execution history UI."""
    st.subheader(":material/schedule_send: Email scheduler", anchor=False)
    st.info(
        "Scheduled reports run in-process while WeatherMate AI stays open. "
        "If the computer shuts down or the Streamlit process stops, scheduled emails cannot run during downtime.",
        icon=":material/info:",
    )

    if st.session_state.sched_selected_location is None and st.session_state.selected_location is not None:
        st.session_state.sched_selected_location = st.session_state.selected_location

    # Create Schedule
    with st.container(border=True):
        st.markdown("**:material/add_alarm: Create a weather report schedule**")
        sched_mode = (
            st.segmented_control(
                "Schedule mode",
                options=["One-Time", "Daily"],
                default="One-Time",
                key="sched_mode_select",
            )
            or "One-Time"
        )

        # Location search for scheduler
        with st.form("sched_city_search_form", border=False):
            col_search, col_btn = st.columns([3, 1], vertical_alignment="bottom")
            with col_search:
                sched_city_query = st.text_input(
                    "Search location for scheduled report",
                    placeholder="Enter a city (e.g., Bengaluru, London, Tokyo)",
                    key="sched_city_query",
                )
            with col_btn:
                sched_city_submit = st.form_submit_button(
                    "Find city", icon=":material/search:"
                )

        if sched_city_submit:
            st.session_state.sched_location_error = None
            with st.spinner("Searching matching locations..."):
                try:
                    matches = search_locations(sched_city_query)
                    st.session_state.sched_location_candidates = matches
                    if not matches:
                        st.session_state.sched_location_error = (
                            f"No matching locations found for '{sched_city_query.strip()}'."
                        )
                except WeatherError as exc:
                    st.session_state.sched_location_candidates = []
                    st.session_state.sched_location_error = str(exc)

        if st.session_state.sched_location_error:
            st.error(st.session_state.sched_location_error, icon=":material/error:")

        sched_candidates: list[dict[str, Any]] = st.session_state.sched_location_candidates
        if sched_candidates:
            cand_labels = [
                f"{item['display_name']} ({item['latitude']:.2f}, {item['longitude']:.2f})"
                for item in sched_candidates
            ]
            col_pick, col_apply = st.columns([3, 1], vertical_alignment="bottom")
            with col_pick:
                pick_idx = st.selectbox(
                    "Select matching location",
                    options=range(len(sched_candidates)),
                    format_func=lambda idx: cand_labels[idx],
                    key="sched_city_idx",
                )
            with col_apply:
                if st.button("Select for schedule", icon=":material/check_circle:"):
                    st.session_state.sched_selected_location = sched_candidates[pick_idx]

        sched_loc = st.session_state.sched_selected_location
        if sched_loc:
            st.success(
                f"Schedule location: **{sched_loc['display_name']}** "
                f"({sched_loc['latitude']:.4f}, {sched_loc['longitude']:.4f})",
                icon=":material/location_on:",
            )
        else:
            st.warning(
                "Search and select a location above (or detect one on the Weather dashboard) before saving a schedule.",
                icon=":material/warning:",
            )

        with st.form("create_schedule_form", border=False):
            sched_recipient = st.text_input(
                "Recipient email address",
                placeholder="recipient@example.com",
                key="sched_recipient_input",
            )
            if sched_mode == "One-Time":
                col_date, col_time, col_tz = st.columns(3)
                with col_date:
                    sched_date = st.date_input(
                        "Date",
                        value=datetime.now(ZoneInfo(DEFAULT_TIMEZONE)).date(),
                        key="sched_date_input",
                    )
                with col_time:
                    sched_time = st.time_input(
                        "Time",
                        value=time(7, 30),
                        step=60,
                        key="sched_one_time_input",
                    )
                with col_tz:
                    sched_timezone = st.selectbox(
                        "Timezone",
                        options=list(COMMON_TIMEZONES),
                        index=0,
                        key="sched_tz_one_time",
                    )
            else:
                sched_date = None
                col_time, col_tz = st.columns(2)
                with col_time:
                    sched_time = st.time_input(
                        "Preferred sending time",
                        value=time(7, 0),
                        step=60,
                        key="sched_daily_time_input",
                    )
                with col_tz:
                    sched_timezone = st.selectbox(
                        "Timezone",
                        options=list(COMMON_TIMEZONES),
                        index=0,
                        key="sched_tz_daily",
                    )
                st.caption("Repeat frequency: Every day")

            save_clicked = st.form_submit_button(
                "Save schedule",
                icon=":material/save:",
                type="primary",
            )

        if save_clicked:
            try:
                if sched_mode == "One-Time":
                    saved = create_one_time_schedule(
                        recipient_email=sched_recipient,
                        location=sched_loc,
                        run_date=sched_date,
                        run_time=sched_time,
                        timezone_name=sched_timezone,
                    )
                else:
                    saved = create_daily_schedule(
                        recipient_email=sched_recipient,
                        location=sched_loc,
                        run_time=sched_time,
                        timezone_name=sched_timezone,
                    )
                st.session_state.sched_feedback = (
                    "success",
                    f"Saved {sched_mode} schedule `{saved['schedule_id']}`. "
                    f"Next execution: {_format_iso_timestamp(saved['next_execution'])}",
                )
            except SchedulerError as exc:
                st.session_state.sched_feedback = ("error", str(exc))

    if st.session_state.sched_feedback:
        fb_kind, fb_msg = st.session_state.sched_feedback
        if fb_kind == "success":
            st.success(fb_msg, icon=":material/check_circle:")
        else:
            st.error(fb_msg, icon=":material/error:")

    # Existing Schedules & Controls
    with st.container(border=True):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown("**:material/event_repeat: Saved schedules**")
            if st.button("Refresh", icon=":material/refresh:", key="refresh_schedules_btn"):
                st.rerun()

        schedules = list_schedules()
        if not schedules:
            st.info("No schedules saved yet. Create a One-Time or Daily schedule above.")
        else:
            table_rows = [
                {
                    "Schedule ID": s["schedule_id"],
                    "Recipient": s["recipient_email"],
                    "Location": s["location_name"],
                    "Type": "One-Time" if s["schedule_type"] == "one_time" else "Daily",
                    "Scheduled": (
                        f"{s['scheduled_date']} {s['scheduled_time']}"
                        if s["schedule_type"] == "one_time"
                        else f"Every day at {s['scheduled_time']}"
                    ),
                    "Timezone": s["timezone"],
                    "Status": s["status"],
                    "Next execution": _format_iso_timestamp(s.get("next_execution")),
                    "Last execution": _format_iso_timestamp(s.get("last_execution")),
                    "Last delivery result": s.get("last_delivery_result") or "—",
                }
                for s in schedules
            ]
            st.dataframe(table_rows, hide_index=True)

            schedule_map = {s["schedule_id"]: s for s in schedules}
            selected_id = st.selectbox(
                "Select schedule to manage",
                options=list(schedule_map.keys()),
                format_func=lambda sid: (
                    f"{sid} — {schedule_map[sid]['recipient_email']} "
                    f"({schedule_map[sid]['location_name']}) [{schedule_map[sid]['status']}]"
                ),
                key="manage_schedule_select",
            )
            current_sched = schedule_map[selected_id]
            cur_status = current_sched["status"]

            with st.container(horizontal=True):
                if st.button(
                    "Pause",
                    icon=":material/pause:",
                    disabled=(cur_status != "Scheduled"),
                    key="pause_sched_btn",
                ):
                    try:
                        pause_schedule(selected_id)
                        st.session_state.confirm_disable_id = None
                        st.session_state.confirm_delete_id = None
                        st.session_state.sched_feedback = (
                            "success",
                            f"Schedule `{selected_id}` paused. Configuration preserved.",
                        )
                        st.rerun()
                    except SchedulerError as exc:
                        st.session_state.sched_feedback = ("error", str(exc))
                        st.rerun()

                if st.button(
                    "Resume",
                    icon=":material/play_arrow:",
                    disabled=(cur_status != "Paused"),
                    key="resume_sched_btn",
                ):
                    try:
                        resumed = resume_schedule(selected_id)
                        st.session_state.confirm_disable_id = None
                        st.session_state.confirm_delete_id = None
                        st.session_state.sched_feedback = (
                            "success",
                            f"Schedule `{selected_id}` resumed. Next execution: "
                            f"{_format_iso_timestamp(resumed['next_execution'])}",
                        )
                        st.rerun()
                    except SchedulerError as exc:
                        st.session_state.sched_feedback = ("error", str(exc))
                        st.rerun()

                if st.button(
                    "Disable",
                    icon=":material/block:",
                    disabled=(cur_status == "Disabled"),
                    key="disable_sched_btn",
                ):
                    st.session_state.confirm_disable_id = selected_id
                    st.session_state.confirm_delete_id = None

                if st.button(
                    "Delete",
                    icon=":material/delete:",
                    key="delete_sched_btn",
                ):
                    st.session_state.confirm_delete_id = selected_id
                    st.session_state.confirm_disable_id = None

            if st.session_state.confirm_disable_id == selected_id:
                st.warning(
                    f"Permanently disable `{selected_id}`? History will be preserved, "
                    "and this schedule cannot be resumed once disabled.",
                    icon=":material/warning:",
                )
                with st.container(horizontal=True):
                    if st.button(
                        "Confirm disable",
                        type="primary",
                        key="confirm_disable_btn",
                    ):
                        try:
                            disable_schedule(selected_id)
                            st.session_state.confirm_disable_id = None
                            st.session_state.sched_feedback = (
                                "success",
                                f"Schedule `{selected_id}` permanently disabled.",
                            )
                            st.rerun()
                        except SchedulerError as exc:
                            st.session_state.sched_feedback = ("error", str(exc))
                            st.rerun()
                    if st.button("Cancel", key="cancel_disable_btn"):
                        st.session_state.confirm_disable_id = None
                        st.rerun()

            if st.session_state.confirm_delete_id == selected_id:
                st.warning(
                    f"Permanently delete `{selected_id}` and its execution history?",
                    icon=":material/warning:",
                )
                with st.container(horizontal=True):
                    if st.button(
                        "Confirm delete",
                        type="primary",
                        key="confirm_delete_btn",
                    ):
                        delete_schedule(selected_id)
                        st.session_state.confirm_delete_id = None
                        st.session_state.sched_feedback = (
                            "success",
                            f"Schedule `{selected_id}` deleted.",
                        )
                        st.rerun()
                    if st.button("Cancel", key="cancel_delete_btn"):
                        st.session_state.confirm_delete_id = None
                        st.rerun()

    # Execution History
    with st.container(border=True):
        st.markdown("**:material/history: Scheduled execution history**")
        history = list_execution_history(limit=100)
        if not history:
            st.info("No scheduled executions recorded yet.")
        else:
            history_rows = [
                {
                    "Execution time": _format_iso_timestamp(h.get("executed_at")),
                    "Schedule ID": h["schedule_id"],
                    "Recipient": h["recipient_email"],
                    "Weather location": h["location_name"],
                    "Result": h["status"],
                    "Weather summary": h.get("weather_summary") or "—",
                    "Error details": h.get("error_details") or "—",
                }
                for h in history
            ]
            st.dataframe(history_rows, hide_index=True)


def _load_weather_and_ai(
    location: dict[str, Any],
    source_label: str,
    thresholds: SafetyThresholds,
    *,
    location_warning: str | None = None,
) -> None:
    """Fetch real weather data for a location and run Groq AI analysis."""
    st.session_state.selected_location = location
    st.session_state.location_source = source_label
    st.session_state.location_warning = location_warning
    st.session_state.location_error = None
    st.session_state.weather_error = None
    st.session_state.ai_error = None
    st.session_state.email_status = None

    with st.spinner("Retrieving real-time weather data from Open-Meteo..."):
        try:
            weather_data = fetch_weather(location["latitude"], location["longitude"])
        except WeatherError as exc:
            st.session_state.weather_data = None
            st.session_state.ai_recommendations = None
            st.session_state.weather_error = str(exc)
            return

    st.session_state.weather_data = weather_data
    safety_warnings = evaluate_weather_safety(weather_data, thresholds=thresholds)

    with st.spinner("Analyzing weather conditions with Groq AI..."):
        try:
            recs = generate_weather_recommendations(
                location["display_name"],
                weather_data,
                safety_warnings=safety_warnings,
            )
            st.session_state.ai_recommendations = recs
        except AgentError as exc:
            st.session_state.ai_recommendations = None
            st.session_state.ai_error = str(exc)


_init_session_state()

# Sidebar: Configuration status & configurable safety thresholds
with st.sidebar:
    st.header("Configuration", anchor=False)
    groq_ok = _is_env_configured("GROQ_API_KEY", "your_groq_api_key")
    gmail_addr_ok = _is_env_configured("GMAIL_ADDRESS", "your_gmail_address")
    gmail_pw_ok = _is_env_configured("GMAIL_APP_PASSWORD", "your_gmail_app_password")
    configured_model = (os.getenv("GROQ_MODEL") or "").strip()
    if not configured_model or configured_model == "your_supported_model":
        configured_model = f"{DEFAULT_GROQ_MODEL} (default)"

    st.caption(f"Groq API key: {'Configured' if groq_ok else 'Missing'}")
    st.caption(f"Groq model: {configured_model}")
    st.caption(
        f"Gmail SMTP: {'Configured' if (gmail_addr_ok and gmail_pw_ok) else 'Missing'}"
    )

    st.divider()
    st.subheader("Safety thresholds", anchor=False)
    base_thresholds = SafetyThresholds.from_env()
    rain_thresh = st.number_input(
        "Heavy rain probability (%)",
        min_value=10.0,
        max_value=100.0,
        value=float(base_thresholds.heavy_rain_probability_pct),
        step=5.0,
        key="thresh_rain",
    )
    wind_thresh = st.number_input(
        "Strong wind speed (km/h)",
        min_value=10.0,
        max_value=150.0,
        value=float(base_thresholds.strong_wind_kmh),
        step=5.0,
        key="thresh_wind",
    )
    uv_thresh = st.number_input(
        "High UV index",
        min_value=1.0,
        max_value=15.0,
        value=float(base_thresholds.high_uv_index),
        step=0.5,
        key="thresh_uv",
    )
    high_temp_thresh = st.number_input(
        "Extreme high temp (°C)",
        min_value=20.0,
        max_value=55.0,
        value=float(base_thresholds.extreme_high_temp_c),
        step=1.0,
        key="thresh_high_temp",
    )
    low_temp_thresh = st.number_input(
        "Extreme low temp (°C)",
        min_value=-40.0,
        max_value=15.0,
        value=float(base_thresholds.extreme_low_temp_c),
        step=1.0,
        key="thresh_low_temp",
    )

active_thresholds = SafetyThresholds(
    heavy_rain_probability_pct=rain_thresh,
    strong_wind_kmh=wind_thresh,
    high_uv_index=uv_thresh,
    extreme_high_temp_c=high_temp_thresh,
    extreme_low_temp_c=low_temp_thresh,
)

# Header
st.title("WeatherMate AI", anchor=False)
st.caption(
    "Personal weather & news assistant powered by Open-Meteo real-time forecasts, "
    "deterministic Python safety checks, Groq AI analysis, live RSS news, and Gmail SMTP reporting."
)

active_view = (
    st.segmented_control(
        "Workspace section",
        options=["Weather dashboard", "Email scheduler"],
        default="Weather dashboard",
        label_visibility="collapsed",
        key="active_view",
    )
    or "Weather dashboard"
)

if active_view == "Email scheduler":
    _render_email_scheduler()
    st.stop()

# Location Section
with st.container(border=True):
    st.subheader(":material/location_on: Location", anchor=False)
    col_gps, col_manual = st.columns([1, 1.4], gap="large")

    with col_gps:
        st.markdown("**Automatic GPS detection**")
        geo_mount = _GEOLOCATION_COMPONENT(
            key="browser_geolocation",
            data={},
            on_geo_result_change=lambda: None,
        )
        geo_payload = getattr(geo_mount, "geo_result", None)
        if isinstance(geo_payload, dict):
            req_id = geo_payload.get("requestId")
            if req_id is not None and req_id != st.session_state.last_geo_request_id:
                st.session_state.last_geo_request_id = req_id
                if geo_payload.get("status") == "success":
                    lat = float(geo_payload["latitude"])
                    lon = float(geo_payload["longitude"])
                    loc_warning: str | None = None
                    with st.spinner("Resolving GPS coordinates to place name..."):
                        try:
                            resolved = reverse_geocode(lat, lon)
                        except WeatherError as exc:
                            resolved = {
                                "name": f"{lat:.4f}, {lon:.4f}",
                                "admin1": "",
                                "country": "",
                                "latitude": lat,
                                "longitude": lon,
                                "display_name": f"GPS Coordinates ({lat:.4f}, {lon:.4f})",
                            }
                            loc_warning = (
                                f"GPS coordinates detected, but reverse geocoding failed: {exc}"
                            )
                    _load_weather_and_ai(
                        resolved,
                        "Browser GPS",
                        active_thresholds,
                        location_warning=loc_warning,
                    )
                else:
                    st.session_state.location_error = geo_payload.get(
                        "message", "Unable to detect location via browser GPS."
                    )

    with col_manual:
        st.markdown("**Manual city search**")
        with st.form("manual_location_form", border=False):
            city_input = st.text_input(
                "City name",
                placeholder="Enter a city (e.g., Bengaluru, London, Tokyo)",
                label_visibility="collapsed",
            )
            search_submitted = st.form_submit_button(
                "Search city",
                icon=":material/search:",
            )

        if search_submitted:
            st.session_state.location_error = None
            with st.spinner("Searching matching locations..."):
                try:
                    matches = search_locations(city_input)
                    st.session_state.city_candidates = matches
                    if not matches:
                        st.session_state.location_error = (
                            f"No matching locations found for '{city_input.strip()}'."
                        )
                except WeatherError as exc:
                    st.session_state.city_candidates = []
                    st.session_state.location_error = str(exc)

        candidates: list[dict[str, Any]] = st.session_state.city_candidates
        if candidates:
            labels = [
                f"{item['display_name']} ({item['latitude']:.2f}, {item['longitude']:.2f})"
                for item in candidates
            ]
            selected_idx = st.selectbox(
                "Select matching location",
                options=range(len(candidates)),
                format_func=lambda idx: labels[idx],
                key="selected_city_idx",
            )
            if st.button(
                "Use selected location",
                icon=":material/check_circle:",
                type="primary",
            ):
                chosen = candidates[selected_idx]
                _load_weather_and_ai(chosen, "Manual search", active_thresholds)

    if st.session_state.location_error:
        st.error(st.session_state.location_error, icon=":material/error:")
    if st.session_state.location_warning:
        st.warning(st.session_state.location_warning, icon=":material/warning:")

    active_loc = st.session_state.selected_location
    if active_loc:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.success(
                f"Selected location: **{active_loc['display_name']}** "
                f"({active_loc['latitude']:.4f}, {active_loc['longitude']:.4f}) "
                f"via {st.session_state.location_source}",
                icon=":material/my_location:",
            )
            if st.button("Refresh weather", icon=":material/refresh:"):
                _load_weather_and_ai(
                    active_loc,
                    st.session_state.location_source or "Selected location",
                    active_thresholds,
                    location_warning=st.session_state.location_warning,
                )

# Empty State when no location is active
if not st.session_state.selected_location and not st.session_state.weather_error:
    st.info(
        "Detect your location with browser GPS or search for a city above to load "
        "real-time weather conditions and AI preparation advice.",
        icon=":material/info:",
    )
    st.stop()

if st.session_state.weather_error:
    st.error(
        f"Weather retrieval failed: {st.session_state.weather_error}",
        icon=":material/cloud_off:",
    )
    st.stop()

weather_data: dict[str, Any] = st.session_state.weather_data
active_loc = st.session_state.selected_location

# Weather Dashboard
st.subheader(":material/thermostat: Current weather", anchor=False)
st.caption(
    f"Observed at {weather_data.get('observation_time') or 'N/A'} "
    f"({weather_data.get('timezone') or 'UTC'})"
)

with st.container(horizontal=True):
    st.metric(
        "Temperature",
        _fmt_metric_value(
            weather_data.get("temperature"), weather_data.get("temperature_unit", "°C")
        ),
        border=True,
    )
    st.metric(
        "Feels like",
        _fmt_metric_value(
            weather_data.get("feels_like"), weather_data.get("feels_like_unit", "°C")
        ),
        border=True,
    )
    st.metric(
        "Condition",
        weather_data.get("condition") or "N/A",
        border=True,
    )
    st.metric(
        "Humidity",
        _fmt_metric_value(
            weather_data.get("humidity"), weather_data.get("humidity_unit", "%")
        ),
        border=True,
    )

with st.container(horizontal=True):
    st.metric(
        "Wind speed",
        _fmt_metric_value(
            weather_data.get("wind_speed"), weather_data.get("wind_speed_unit", "km/h")
        ),
        border=True,
    )
    st.metric(
        "Rain probability",
        _fmt_metric_value(
            weather_data.get("precipitation_probability"),
            weather_data.get("precipitation_probability_unit", "%"),
        ),
        border=True,
    )
    st.metric(
        "UV index",
        _fmt_metric_value(weather_data.get("uv_index")),
        border=True,
    )

hourly_preview = weather_data.get("hourly_preview") or []
if hourly_preview:
    hourly_expander = st.expander("Upcoming hourly forecast", icon=":material/schedule:")
    with hourly_expander:
        st.dataframe(
            hourly_preview,
            hide_index=True,
            column_config={
                "time": "Local time",
                "temperature": st.column_config.NumberColumn(
                    f"Temp ({weather_data.get('temperature_unit', '°C')})", format="%.1f"
                ),
                "precipitation_probability": st.column_config.NumberColumn(
                    "Rain prob (%)", format="%d%%"
                ),
                "uv_index": st.column_config.NumberColumn("UV index", format="%.1f"),
            },
        )

# Independent Deterministic Safety Checks
safety_warnings = evaluate_weather_safety(weather_data, thresholds=active_thresholds)
st.subheader(":material/shield: Safety checks", anchor=False)
if safety_warnings:
    for warning in safety_warnings:
        st.error(
            f"**{warning['title']}**: {warning['message']}",
            icon=":material/warning:",
        )
else:
    st.success(
        "No critical weather safety thresholds exceeded.",
        icon=":material/verified_user:",
    )

# Groq AI Recommendations
st.subheader(":material/psychology: AI preparation recommendations", anchor=False)
recommendations = st.session_state.ai_recommendations

if st.session_state.ai_error:
    st.error(
        f"Groq AI analysis failed: {st.session_state.ai_error}",
        icon=":material/error:",
    )
    if st.button("Retry AI analysis", icon=":material/refresh:"):
        with st.spinner("Retrying Groq AI weather analysis..."):
            try:
                st.session_state.ai_recommendations = generate_weather_recommendations(
                    active_loc["display_name"],
                    weather_data,
                    safety_warnings=safety_warnings,
                )
                st.session_state.ai_error = None
                st.rerun()
            except AgentError as exc:
                st.session_state.ai_error = str(exc)
                st.rerun()
elif recommendations:
    st.caption(f"Generated using Groq model: `{recommendations.get('model_used', 'configured')}`")

    with st.container(border=True):
        st.markdown("**:material/partly_cloudy_day: Weather summary**")
        st.write(recommendations["weather_summary"])

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        with st.container(border=True):
            st.markdown("**:material/umbrella: Rain preparation**")
            st.write(recommendations["rain_preparation"])

        with st.container(border=True):
            st.markdown("**:material/wb_sunny: Sun protection**")
            st.write(recommendations["sun_protection"])

    with col_right:
        with st.container(border=True):
            st.markdown("**:material/report: AI weather warnings**")
            for item in recommendations["weather_warnings"]:
                st.markdown(f"- {item}")

        with st.container(border=True):
            st.markdown("**:material/tips_and_updates: General weather advice**")
            st.write(recommendations["general_preparation_advice"])

# International & Indian News Section
with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
    st.subheader(":material/newspaper: Today's top news", anchor=False)
    if st.button("Refresh news", icon=":material/refresh:", key="refresh_news_btn"):
        _load_cached_news.clear()
        st.rerun()

with st.spinner("Fetching latest International and Indian news..."):
    news_data, news_error = _load_cached_news()

if news_error:
    st.error(f"News retrieval failed: {news_error}", icon=":material/error:")
    news_payload_for_email: dict[str, Any] | None = {
        "international": [],
        "india": [],
        "errors": [news_error],
    }
elif news_data:
    if news_data.get("errors"):
        st.caption(f"Note: Some fallback feeds were used ({len(news_data['errors'])} feed warning(s)).")
    col_intl, col_india = st.columns(2, gap="medium")
    with col_intl:
        _render_news_column("🌍 International News", news_data.get("international") or [])
    with col_india:
        _render_news_column("🇮🇳 Indian News", news_data.get("india") or [])
    news_payload_for_email = news_data
else:
    news_payload_for_email = None

# Email Section (Explicit send only)
st.subheader(":material/mail: Email weather & news report", anchor=False)
with st.container(border=True):
    st.caption(
        "Reports are only sent when you explicitly click Send report."
    )
    with st.form("email_report_form", border=False):
        recipient_email = st.text_input(
            "Recipient email address",
            placeholder="recipient@example.com",
        )
        send_clicked = st.form_submit_button(
            "Send weather report",
            icon=":material/send:",
            type="primary",
        )

    if send_clicked:
        with st.spinner("Sending weather & news report via Gmail SMTP..."):
            try:
                status_msg = send_weather_report(
                    recipient_email,
                    active_loc["display_name"],
                    weather_data,
                    safety_warnings,
                    recommendations,
                    news_data=news_payload_for_email,
                )
                st.session_state.email_status = ("success", status_msg)
            except EmailError as exc:
                st.session_state.email_status = ("error", str(exc))

    if st.session_state.email_status:
        kind, msg = st.session_state.email_status
        if kind == "success":
            st.success(msg, icon=":material/mark_email_read:")
        else:
            st.error(msg, icon=":material/error:")
