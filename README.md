# WeatherMate AI

WeatherMate AI is an AI-powered personal Weather & News assistant built with Python and Streamlit. It detects your location via Browser GPS (with manual city search fallback), fetches real-time weather from Open-Meteo, runs deterministic Python safety checks, generates concise Groq AI weather analysis, retrieves top International and Indian news from live RSS feeds, and sends formatted HTML + plain-text reports via Gmail SMTP (on-demand, via the local scheduler, or automatically on GitHub Actions).

## Project Structure

```text
WeatherMate-AI/
├── .github/
│   └── workflows/
│       └── weather-news.yml # GitHub Actions scheduled + manual workflow
├── app.py                   # Streamlit UI, CCv2 Browser Geolocation, News & Scheduler
├── weather.py               # Open-Meteo forecast, geocoding, and Nominatim reverse geocoding
├── news_service.py          # Live International and Indian RSS news fetcher
├── agent.py                 # Groq AI weather analyst and deterministic safety checks
├── email_service.py         # Email validation, Weather + News HTML/text formatting, Gmail SMTP
├── run_daily_report.py      # Headless GitHub Actions / CLI daily Weather + News script
├── schedule_database.py     # SQLite persistence for schedules and execution history
├── scheduler_service.py     # APScheduler background scheduling and report execution
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template
├── .gitignore               # Git ignore rules
└── README.md                # Setup, configuration, and usage guide
```

## Prerequisites

- Python 3.10+
- A [Groq API key](https://console.groq.com/)
- A Gmail address and a 16-character [Gmail App Password](https://myaccount.google.com/apppasswords) (requires 2-Step Verification enabled on the Google account)

## Installation

1. Navigate to the project folder:

   ```bash
   cd WeatherMate-AI
   ```

2. Create and activate a virtual environment (recommended):

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Environment Configuration

1. Copy `.env.example` to `.env`:

   ```bash
   cp .env.example .env
   ```

2. Edit `.env` with your credentials:

   ```env
   GROQ_API_KEY=your_groq_api_key
   GROQ_MODEL=openai/gpt-oss-120b
   GMAIL_ADDRESS=your_gmail_address
   GMAIL_APP_PASSWORD=your_gmail_app_password
   ```

   Optional safety threshold overrides (defaults shown):

   ```env
   SAFETY_RAIN_THRESHOLD=70
   SAFETY_WIND_THRESHOLD=40
   SAFETY_UV_THRESHOLD=6
   SAFETY_HIGH_TEMP_THRESHOLD=35
   SAFETY_LOW_TEMP_THRESHOLD=0
   ```

## Running the Application

Start the Streamlit dashboard from inside `WeatherMate-AI/`:

```bash
streamlit run app.py
```

Open the local URL shown in the terminal (typically `http://localhost:8501`).

## Features & Safety Design

- **Browser GPS + Manual Fallback**: Uses the browser `navigator.geolocation` API via a Streamlit Custom Component v2 (`st.components.v2.component`), with Open-Meteo Geocoding city search as a fallback.
- **Real-Time Weather**: Retrieves temperature, feels-like temperature, WMO weather condition, relative humidity, wind speed, precipitation probability, and UV index with automatic timezone alignment.
- **Independent Python Safety Checks**: Evaluates heavy rain, strong wind, high UV, extreme heat/cold, and severe WMO conditions deterministically in Python—AI cannot suppress or downgrade these alerts.
- **Structured Groq AI Weather Analysis**: Validates structured JSON weather summary, rain preparation, sun protection, weather warnings, and weather-readiness advice.
- **Live International & Indian News**: Fetches the top 2 International news articles (BBC World / NPR World / Al Jazeera fallback) and top 2 Indian news articles (The Hindu / NDTV India / Indian Express fallback) with headline, short summary, source, published timestamp (`Asia/Kolkata`), and article URL.
- **Explicit & Automated Email Delivery**: Sends emoji-enhanced HTML and plain-text Weather + News reports via `smtp.gmail.com:587` (`STARTTLS`).
- **Scheduled Email Automation**: Supports One-Time and Daily recurring weather + news reports persisted in SQLite (`schedules.db` + `apscheduler_jobs.db`) with Pause, Resume, Disable (with confirmation), Delete (with confirmation), and execution history tracking.

## GitHub Actions Daily Automation (Cloud Scheduling)

Unlike the in-process Streamlit scheduler, `.github/workflows/weather-news.yml` runs headlessly on GitHub's Ubuntu runners using `python run_daily_report.py`—so daily reports continue even when your computer is turned off.

1. **Configure GitHub Repository Secrets** (`Settings` → `Secrets and variables` → `Actions` → `New repository secret`):
   - `GROQ_API_KEY`: Your Groq API key.
   - `GMAIL_ADDRESS`: Your sender Gmail address (also used as recipient unless `RECIPIENT_EMAIL` is set).
   - `GMAIL_APP_PASSWORD`: Your 16-character Gmail App Password.
2. **Schedule Timing (`Asia/Kolkata` vs UTC)**:
   - GitHub Actions `cron` uses **UTC**. `Asia/Kolkata` (IST) is `UTC+05:30`.
   - The default `cron: "30 1 * * *"` runs daily at **07:00 AM IST** (`01:30 UTC`).
   - To change the time, edit the `cron` expression in `.github/workflows/weather-news.yml` (subtract 5 hours 30 minutes from your desired IST time).
3. **Manual Execution (`workflow_dispatch`)**:
   - Open your repository's **Actions** tab on GitHub → select **WeatherMate AI Daily Weather & News Report** → click **Run workflow**.
4. **Local Headless Dry-Run Test** (verifies weather, Groq, and news without sending an email):
   ```bash
   python run_daily_report.py --dry-run
   ```

## Scheduled Email Automation

Switch to **Email scheduler** at the top of the dashboard to manage automated reports:

1. **Create a schedule**: Choose **One-Time** (date, time, timezone) or **Daily** (preferred time, timezone; defaults to `Asia/Kolkata`), select a location, enter a recipient email, and click **Save schedule**. Saving never sends an email immediately.
2. **Manage saved schedules**:
   - **Pause**: Temporarily stops future runs while keeping all schedule details intact.
   - **Resume**: Reactivates a paused schedule and calculates its next valid execution time.
   - **Disable**: Permanently deactivates a schedule (requires confirmation) while preserving its history.
   - **Delete**: Permanently removes a schedule and its history (requires confirmation).
3. **Operational Limitation**: The scheduler runs in-process inside the Streamlit Python process. If the computer shuts down or the `streamlit run app.py` process stops, scheduled emails cannot fire during that downtime. Daily schedules automatically recalculate their next future execution time when the app starts back up.
