"""APScheduler-backed email scheduling service with SQLite persistence."""

from __future__ import annotations

import os
import threading
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from apscheduler.jobstores.base import JobLookupError
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger

from agent import AgentError, evaluate_weather_safety, generate_weather_recommendations
from email_service import EmailError, send_weather_report, validate_email_address
from news_service import NewsError, fetch_all_news
from schedule_database import (
    DEFAULT_DB_PATH,
    claim_execution_slot,
    delete_schedule_record,
    finalize_execution,
    generate_schedule_id,
    get_schedule,
    init_db,
    insert_schedule,
    list_execution_history,
    list_schedules,
    mark_smtp_attempted,
    update_schedule,
)
from weather import WeatherError, fetch_weather

DEFAULT_TIMEZONE = "Asia/Kolkata"
DEFAULT_JOBSTORE_PATH = str(Path(__file__).resolve().parent / "apscheduler_jobs.db")
MISFIRE_GRACE_SECONDS = 300

COMMON_TIMEZONES: tuple[str, ...] = (
    "Asia/Kolkata",
    "UTC",
    "America/New_York",
    "America/Chicago",
    "America/Denver",
    "America/Los_Angeles",
    "Europe/London",
    "Europe/Berlin",
    "Asia/Dubai",
    "Asia/Singapore",
    "Asia/Tokyo",
    "Australia/Sydney",
)

_SCHEDULER_LOCK = threading.RLock()
_SCHEDULERS: dict[tuple[str, str], BackgroundScheduler] = {}


class SchedulerError(Exception):
    """Raised when schedule validation, control, or initialization fails."""


def validate_timezone(timezone_name: str) -> ZoneInfo:
    """Validate an IANA timezone name and return its ZoneInfo object."""
    cleaned = (timezone_name or "").strip()
    if not cleaned:
        raise SchedulerError("Timezone is required.")
    try:
        return ZoneInfo(cleaned)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise SchedulerError(f"Unsupported timezone: {cleaned}") from exc


def parse_time_str(time_str: str) -> time:
    """Parse an HH:MM string into a datetime.time object."""
    try:
        parts = time_str.strip().split(":")
        return time(hour=int(parts[0]), minute=int(parts[1]))
    except (AttributeError, ValueError, IndexError) as exc:
        raise SchedulerError(f"Invalid time format '{time_str}'. Expected HH:MM.") from exc


def compute_one_time_execution(
    run_date: date,
    run_time: time,
    timezone_name: str,
    *,
    now: datetime | None = None,
) -> datetime:
    """Build a future timezone-aware datetime for a one-time schedule."""
    tz = validate_timezone(timezone_name)
    current_now = now.astimezone(tz) if now is not None else datetime.now(tz)
    target_dt = datetime(
        run_date.year,
        run_date.month,
        run_date.day,
        run_time.hour,
        run_time.minute,
        0,
        tzinfo=tz,
    )
    if target_dt <= current_now:
        raise SchedulerError(
            "Scheduled date and time must be in the future for the selected timezone."
        )
    return target_dt


def compute_next_daily_execution(
    run_time: time,
    timezone_name: str,
    *,
    now: datetime | None = None,
) -> datetime:
    """Compute the next valid future execution datetime for a daily schedule."""
    tz = validate_timezone(timezone_name)
    current_now = now.astimezone(tz) if now is not None else datetime.now(tz)
    candidate = datetime(
        current_now.year,
        current_now.month,
        current_now.day,
        run_time.hour,
        run_time.minute,
        0,
        tzinfo=tz,
    )
    if candidate <= current_now:
        candidate = candidate + timedelta(days=1)
    return candidate


def _sanitize_error_message(message: str) -> str:
    """Ensure no configured secret values appear in recorded error details."""
    sanitized = str(message)
    for env_key in ("GROQ_API_KEY", "GMAIL_APP_PASSWORD"):
        secret = (os.getenv(env_key) or "").strip()
        if secret and secret in sanitized:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized


def _remove_job_if_present(scheduler: BackgroundScheduler, job_id: str) -> None:
    """Safely remove an APScheduler job if it exists."""
    try:
        scheduler.remove_job(job_id)
    except JobLookupError:
        pass


def _register_apscheduler_job(
    scheduler: BackgroundScheduler,
    schedule: dict[str, Any],
    *,
    db_path: str,
) -> None:
    """Register or replace an APScheduler job for a Scheduled record."""
    schedule_id = schedule["schedule_id"]
    tz = validate_timezone(schedule["timezone"])
    parsed_time = parse_time_str(schedule["scheduled_time"])

    if schedule["schedule_type"] == "one_time":
        scheduled_date = date.fromisoformat(schedule["scheduled_date"])
        run_dt = datetime(
            scheduled_date.year,
            scheduled_date.month,
            scheduled_date.day,
            parsed_time.hour,
            parsed_time.minute,
            0,
            tzinfo=tz,
        )
        trigger = DateTrigger(run_date=run_dt, timezone=tz)
    else:
        trigger = CronTrigger(
            hour=parsed_time.hour,
            minute=parsed_time.minute,
            second=0,
            timezone=tz,
        )

    scheduler.add_job(
        execute_scheduled_report,
        trigger=trigger,
        id=schedule_id,
        args=[schedule_id, os.path.abspath(db_path)],
        replace_existing=True,
        misfire_grace_time=MISFIRE_GRACE_SECONDS,
        coalesce=True,
        max_instances=1,
    )


def reconcile_schedules(
    scheduler: BackgroundScheduler,
    *,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """Synchronize persisted SQLite schedules with APScheduler jobs on startup."""
    init_db(db_path)

    # Mark any interrupted InProgress records from an unexpected shutdown as Failed.
    for entry in list_execution_history(limit=200, db_path=db_path):
        if entry["status"] == "InProgress":
            note = (
                "Execution interrupted during SMTP submission; automatic retry blocked to avoid duplicate email."
                if entry["smtp_attempted"]
                else "Execution interrupted before completion."
            )
            finalize_execution(
                entry["execution_id"],
                status="Failed",
                weather_summary=entry.get("weather_summary"),
                error_details=note,
                db_path=db_path,
            )

    schedules = list_schedules(db_path=db_path)
    known_ids = {row["schedule_id"] for row in schedules}

    for job in list(scheduler.get_jobs()):
        if job.id not in known_ids:
            _remove_job_if_present(scheduler, job.id)

    for row in schedules:
        schedule_id = row["schedule_id"]
        status = row["status"]
        tz = validate_timezone(row["timezone"])
        now_in_tz = datetime.now(tz)

        if status != "Scheduled":
            _remove_job_if_present(scheduler, schedule_id)
            if row.get("next_execution") is not None:
                update_schedule(schedule_id, db_path=db_path, next_execution=None)
            continue

        if row["schedule_type"] == "one_time":
            if row.get("completed_at"):
                update_schedule(
                    schedule_id,
                    db_path=db_path,
                    status="Completed",
                    next_execution=None,
                )
                _remove_job_if_present(scheduler, schedule_id)
                continue

            parsed_time = parse_time_str(row["scheduled_time"])
            scheduled_date = date.fromisoformat(row["scheduled_date"])
            target_dt = datetime(
                scheduled_date.year,
                scheduled_date.month,
                scheduled_date.day,
                parsed_time.hour,
                parsed_time.minute,
                0,
                tzinfo=tz,
            )
            elapsed = (now_in_tz - target_dt).total_seconds()
            if elapsed > MISFIRE_GRACE_SECONDS:
                _remove_job_if_present(scheduler, schedule_id)
                update_schedule(
                    schedule_id,
                    db_path=db_path,
                    status="Failed",
                    next_execution=None,
                    last_delivery_result="Missed scheduled execution while application was stopped.",
                )
            else:
                _register_apscheduler_job(scheduler, row, db_path=db_path)
                update_schedule(
                    schedule_id,
                    db_path=db_path,
                    next_execution=target_dt.isoformat(),
                )
        else:
            parsed_time = parse_time_str(row["scheduled_time"])
            next_dt = compute_next_daily_execution(
                parsed_time, row["timezone"], now=now_in_tz
            )
            _register_apscheduler_job(scheduler, row, db_path=db_path)
            update_schedule(
                schedule_id,
                db_path=db_path,
                next_execution=next_dt.isoformat(),
            )


def get_scheduler(
    *,
    db_path: str = DEFAULT_DB_PATH,
    jobstore_path: str = DEFAULT_JOBSTORE_PATH,
) -> BackgroundScheduler:
    """Return the singleton running BackgroundScheduler for the given SQLite stores."""
    resolved_db = os.path.abspath(db_path)
    resolved_jobstore = os.path.abspath(jobstore_path)
    key = (resolved_db, resolved_jobstore)

    with _SCHEDULER_LOCK:
        existing = _SCHEDULERS.get(key)
        if existing is not None and existing.running:
            return existing

        init_db(resolved_db)
        jobstores = {
            "default": SQLAlchemyJobStore(url=f"sqlite:///{resolved_jobstore}")
        }
        scheduler = BackgroundScheduler(
            jobstores=jobstores,
            timezone=ZoneInfo(DEFAULT_TIMEZONE),
            job_defaults={
                "coalesce": True,
                "max_instances": 1,
                "misfire_grace_time": MISFIRE_GRACE_SECONDS,
            },
        )
        scheduler.start()
        reconcile_schedules(scheduler, db_path=resolved_db)
        _SCHEDULERS[key] = scheduler
        return scheduler


def shutdown_scheduler(
    *,
    db_path: str = DEFAULT_DB_PATH,
    jobstore_path: str = DEFAULT_JOBSTORE_PATH,
) -> None:
    """Shutdown a registered scheduler instance and dispose its SQLAlchemy engine."""
    key = (os.path.abspath(db_path), os.path.abspath(jobstore_path))
    with _SCHEDULER_LOCK:
        scheduler = _SCHEDULERS.pop(key, None)
        if scheduler is not None:
            if scheduler.running:
                scheduler.shutdown(wait=True)
            for store in scheduler._jobstores.values():  # noqa: SLF001
                engine = getattr(store, "engine", None)
                if engine is not None:
                    engine.dispose()


def execute_scheduled_report(
    schedule_id: str, db_path: str = DEFAULT_DB_PATH
) -> dict[str, Any]:
    """Execute a scheduled weather report end-to-end with duplicate protection."""
    resolved_db = os.path.abspath(db_path)
    schedule = get_schedule(schedule_id, db_path=resolved_db)
    if schedule is None:
        return {"executed": False, "reason": "Schedule not found."}

    if schedule["status"] != "Scheduled":
        return {
            "executed": False,
            "reason": f"Schedule status is '{schedule['status']}', skipping execution.",
        }

    if schedule["schedule_type"] == "one_time" and schedule.get("completed_at"):
        update_schedule(
            schedule_id, db_path=resolved_db, status="Completed", next_execution=None
        )
        return {"executed": False, "reason": "One-time schedule already completed."}

    tz = validate_timezone(schedule["timezone"])
    local_now = datetime.now(tz)
    now_iso = local_now.isoformat()

    slot_key = (
        "one_time"
        if schedule["schedule_type"] == "one_time"
        else f"daily:{local_now.strftime('%Y-%m-%d')}:{schedule['scheduled_time']}"
    )

    execution_id = claim_execution_slot(
        schedule_id=schedule_id,
        slot_key=slot_key,
        executed_at=now_iso,
        recipient_email=schedule["recipient_email"],
        location_name=schedule["location_name"],
        db_path=resolved_db,
    )
    if execution_id is None:
        return {
            "executed": False,
            "reason": "Execution slot already completed or SMTP submission was already attempted.",
        }

    weather_summary: str | None = None
    try:
        weather_data = fetch_weather(schedule["latitude"], schedule["longitude"])
        weather_summary = (
            f"{weather_data.get('condition') or 'N/A'}, "
            f"{weather_data.get('temperature') if weather_data.get('temperature') is not None else 'N/A'} "
            f"{weather_data.get('temperature_unit', '°C')}"
        )
        safety_warnings = evaluate_weather_safety(weather_data)
        recommendations = generate_weather_recommendations(
            schedule["location_name"],
            weather_data,
            safety_warnings=safety_warnings,
        )
        try:
            news_data = fetch_all_news(limit_per_category=2)
        except NewsError as exc:
            news_data = {"international": [], "india": [], "errors": [str(exc)]}

        mark_smtp_attempted(execution_id, db_path=resolved_db)
        send_weather_report(
            schedule["recipient_email"],
            schedule["location_name"],
            weather_data,
            safety_warnings,
            recommendations,
            news_data=news_data,
        )
    except (WeatherError, AgentError, EmailError, Exception) as exc:
        err_msg = _sanitize_error_message(str(exc))
        finalize_execution(
            execution_id,
            status="Failed",
            weather_summary=weather_summary,
            error_details=err_msg,
            db_path=resolved_db,
        )
        if schedule["schedule_type"] == "one_time":
            update_schedule(
                schedule_id,
                db_path=resolved_db,
                status="Failed",
                last_execution=now_iso,
                next_execution=None,
                last_delivery_result=f"Failed: {err_msg}",
            )
        else:
            parsed_time = parse_time_str(schedule["scheduled_time"])
            next_dt = compute_next_daily_execution(
                parsed_time, schedule["timezone"], now=local_now
            )
            update_schedule(
                schedule_id,
                db_path=resolved_db,
                last_execution=now_iso,
                next_execution=next_dt.isoformat(),
                last_delivery_result=f"Failed: {err_msg}",
            )
        return {"executed": True, "status": "Failed", "error": err_msg}

    finalize_execution(
        execution_id,
        status="Success",
        weather_summary=weather_summary,
        error_details=None,
        db_path=resolved_db,
    )
    if schedule["schedule_type"] == "one_time":
        update_schedule(
            schedule_id,
            db_path=resolved_db,
            status="Completed",
            completed_at=now_iso,
            last_execution=now_iso,
            next_execution=None,
            last_delivery_result="Delivered",
        )
        with _SCHEDULER_LOCK:
            for (s_db, _), sched in _SCHEDULERS.items():
                if s_db == resolved_db and sched.running:
                    _remove_job_if_present(sched, schedule_id)
    else:
        parsed_time = parse_time_str(schedule["scheduled_time"])
        next_dt = compute_next_daily_execution(
            parsed_time, schedule["timezone"], now=local_now
        )
        update_schedule(
            schedule_id,
            db_path=resolved_db,
            status="Scheduled",
            last_execution=now_iso,
            next_execution=next_dt.isoformat(),
            last_delivery_result="Delivered",
        )

    return {"executed": True, "status": "Success", "execution_id": execution_id}


def _validate_location_dict(location: dict[str, Any] | None) -> tuple[str, float, float]:
    """Validate selected location dictionary for schedule storage."""
    if not isinstance(location, dict):
        raise SchedulerError("Please select a valid location before saving a schedule.")
    name = (location.get("display_name") or "").strip()
    lat = location.get("latitude")
    lon = location.get("longitude")
    if not name or lat is None or lon is None:
        raise SchedulerError("Selected location is missing name or coordinates.")
    return name, float(lat), float(lon)


def create_one_time_schedule(
    *,
    recipient_email: str,
    location: dict[str, Any] | None,
    run_date: date,
    run_time: time,
    timezone_name: str = DEFAULT_TIMEZONE,
    db_path: str = DEFAULT_DB_PATH,
    jobstore_path: str = DEFAULT_JOBSTORE_PATH,
) -> dict[str, Any]:
    """Validate, persist, and register a one-time weather report schedule."""
    try:
        validated_email = validate_email_address(recipient_email)
    except EmailError as exc:
        raise SchedulerError(str(exc)) from exc

    loc_name, lat, lon = _validate_location_dict(location)
    target_dt = compute_one_time_execution(run_date, run_time, timezone_name)

    scheduler = get_scheduler(db_path=db_path, jobstore_path=jobstore_path)
    schedule_id = generate_schedule_id()
    record = insert_schedule(
        schedule_id=schedule_id,
        recipient_email=validated_email,
        location_name=loc_name,
        latitude=lat,
        longitude=lon,
        schedule_type="one_time",
        scheduled_date=run_date.isoformat(),
        scheduled_time=f"{run_time.hour:02d}:{run_time.minute:02d}",
        timezone_name=timezone_name.strip(),
        status="Scheduled",
        next_execution=target_dt.isoformat(),
        db_path=db_path,
    )
    _register_apscheduler_job(scheduler, record, db_path=db_path)
    return record


def create_daily_schedule(
    *,
    recipient_email: str,
    location: dict[str, Any] | None,
    run_time: time,
    timezone_name: str = DEFAULT_TIMEZONE,
    db_path: str = DEFAULT_DB_PATH,
    jobstore_path: str = DEFAULT_JOBSTORE_PATH,
) -> dict[str, Any]:
    """Validate, persist, and register a daily recurring weather report schedule."""
    try:
        validated_email = validate_email_address(recipient_email)
    except EmailError as exc:
        raise SchedulerError(str(exc)) from exc

    loc_name, lat, lon = _validate_location_dict(location)
    next_dt = compute_next_daily_execution(run_time, timezone_name)

    scheduler = get_scheduler(db_path=db_path, jobstore_path=jobstore_path)
    schedule_id = generate_schedule_id()
    record = insert_schedule(
        schedule_id=schedule_id,
        recipient_email=validated_email,
        location_name=loc_name,
        latitude=lat,
        longitude=lon,
        schedule_type="daily",
        scheduled_date=None,
        scheduled_time=f"{run_time.hour:02d}:{run_time.minute:02d}",
        timezone_name=timezone_name.strip(),
        status="Scheduled",
        next_execution=next_dt.isoformat(),
        db_path=db_path,
    )
    _register_apscheduler_job(scheduler, record, db_path=db_path)
    return record


def pause_schedule(
    schedule_id: str,
    *,
    db_path: str = DEFAULT_DB_PATH,
    jobstore_path: str = DEFAULT_JOBSTORE_PATH,
) -> dict[str, Any]:
    """Temporarily pause an active schedule while preserving its configuration."""
    record = get_schedule(schedule_id, db_path=db_path)
    if record is None:
        raise SchedulerError("Schedule not found.")
    if record["status"] == "Disabled":
        raise SchedulerError("Disabled schedules are permanently deactivated and cannot be paused.")
    if record["status"] == "Completed":
        raise SchedulerError("Completed schedules cannot be paused.")
    if record["status"] == "Paused":
        return record

    scheduler = get_scheduler(db_path=db_path, jobstore_path=jobstore_path)
    _remove_job_if_present(scheduler, schedule_id)
    updated = update_schedule(
        schedule_id, db_path=db_path, status="Paused", next_execution=None
    )
    if updated is None:
        raise SchedulerError("Failed to update schedule state.")
    return updated


def resume_schedule(
    schedule_id: str,
    *,
    db_path: str = DEFAULT_DB_PATH,
    jobstore_path: str = DEFAULT_JOBSTORE_PATH,
) -> dict[str, Any]:
    """Reactivate a paused schedule and compute its next valid execution time."""
    record = get_schedule(schedule_id, db_path=db_path)
    if record is None:
        raise SchedulerError("Schedule not found.")
    if record["status"] == "Disabled":
        raise SchedulerError("Disabled schedules are permanently deactivated and cannot be resumed.")
    if record["status"] == "Completed":
        raise SchedulerError("Completed one-time schedules cannot be resumed.")
    if record["status"] != "Paused":
        raise SchedulerError(f"Only paused schedules can be resumed (current status: {record['status']}).")

    parsed_time = parse_time_str(record["scheduled_time"])
    if record["schedule_type"] == "one_time":
        scheduled_date = date.fromisoformat(record["scheduled_date"])
        next_dt = compute_one_time_execution(
            scheduled_date, parsed_time, record["timezone"]
        )
    else:
        next_dt = compute_next_daily_execution(parsed_time, record["timezone"])

    scheduler = get_scheduler(db_path=db_path, jobstore_path=jobstore_path)
    updated = update_schedule(
        schedule_id,
        db_path=db_path,
        status="Scheduled",
        next_execution=next_dt.isoformat(),
    )
    if updated is None:
        raise SchedulerError("Failed to resume schedule.")
    _register_apscheduler_job(scheduler, updated, db_path=db_path)
    return updated


def disable_schedule(
    schedule_id: str,
    *,
    db_path: str = DEFAULT_DB_PATH,
    jobstore_path: str = DEFAULT_JOBSTORE_PATH,
) -> dict[str, Any]:
    """Permanently deactivate a schedule while preserving its record and history."""
    record = get_schedule(schedule_id, db_path=db_path)
    if record is None:
        raise SchedulerError("Schedule not found.")
    if record["status"] == "Disabled":
        return record

    scheduler = get_scheduler(db_path=db_path, jobstore_path=jobstore_path)
    _remove_job_if_present(scheduler, schedule_id)
    updated = update_schedule(
        schedule_id, db_path=db_path, status="Disabled", next_execution=None
    )
    if updated is None:
        raise SchedulerError("Failed to disable schedule.")
    return updated


def delete_schedule(
    schedule_id: str,
    *,
    db_path: str = DEFAULT_DB_PATH,
    jobstore_path: str = DEFAULT_JOBSTORE_PATH,
) -> bool:
    """Permanently remove a schedule and its associated execution history."""
    scheduler = get_scheduler(db_path=db_path, jobstore_path=jobstore_path)
    _remove_job_if_present(scheduler, schedule_id)
    return delete_schedule_record(schedule_id, db_path=db_path)
