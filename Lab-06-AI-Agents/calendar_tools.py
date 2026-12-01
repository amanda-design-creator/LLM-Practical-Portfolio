

# PART D - GOOGLE CALENDAR TOOLS

from pathlib import Path
from datetime import datetime, date, time, timedelta
from zoneinfo import ZoneInfo
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from langchain_core.tools import tool


#google calendar configuration
SCOPES = [
    "https://www.googleapis.com/auth/calendar.events"
]
BASE_DIR = Path(__file__).resolve().parent
CREDENTIALS_FILE = BASE_DIR / "credentials.json"
TOKEN_FILE = BASE_DIR / "token.json"
TIMEZONE = ZoneInfo("Asia/Colombo")


#google calendar authenticataion
def get_calendar_service():
    """
    Authenticate with Google Calendar using OAuth 2.0
    and return the Google Calendar API service.
    """
    credentials = None

    if not CREDENTIALS_FILE.exists():
        raise FileNotFoundError(
            f"Credentials file not found: {CREDENTIALS_FILE}"
        )

    if TOKEN_FILE.exists():
        credentials = Credentials.from_authorized_user_file(
            TOKEN_FILE,
            SCOPES
        )

    if (
        credentials
        and credentials.expired
        and credentials.refresh_token
    ):
        credentials.refresh(Request())

    if not credentials or not credentials.valid:
        flow = InstalledAppFlow.from_client_secrets_file(
            CREDENTIALS_FILE,
            SCOPES
        )

        credentials = flow.run_local_server(port=0)

    TOKEN_FILE.write_text(
        credentials.to_json(),
        encoding="utf-8"
    )

    service = build(
        "calendar",
        "v3",
        credentials=credentials
    )

    return service


#common function - reteive events for a day
def get_events_for_date(target_date):
    """
    Retrieve Google Calendar events for a specific date.
    Parameters:
        target_date: Python date object.
    Returns:
        List of calendar events.
    """

    if not isinstance(target_date, date):
        raise ValueError("A valid date is required.")
    service = get_calendar_service()
    start_of_day = datetime.combine(
        target_date,
        time.min,
        tzinfo=TIMEZONE
    )

    end_of_day = datetime.combine(
        target_date + timedelta(days=1),
        time.min,
        tzinfo=TIMEZONE
    )

    events_result = service.events().list(
        calendarId="primary",
        timeMin=start_of_day.isoformat(),
        timeMax=end_of_day.isoformat(),
        singleEvents=True,
        orderBy="startTime",
        maxResults=100
    ).execute()

    return events_result.get("items", [])


#common function- formats calendar event

def format_calendar_events(events, target_date):
    """
    Format calendar events into readable text.
    """
    formatted_date = target_date.strftime("%d %B %Y")

    if not events:
        return (
            f"You have no scheduled events for "
            f"{formatted_date}."
        )
    output = [
        f"Calendar Schedule - {formatted_date}",
        ""
    ]

    for event in events:
        title = event.get(
            "summary",
            "Untitled event"
        )

        start = event.get("start", {})
        end = event.get("end", {})

        if "dateTime" in start:
            start_time = datetime.fromisoformat(
                start["dateTime"]
            ).astimezone(TIMEZONE)

            end_time = datetime.fromisoformat(
                end["dateTime"]
            ).astimezone(TIMEZONE)

            event_time = (
                f"{start_time.strftime('%I:%M %p')} - "
                f"{end_time.strftime('%I:%M %p')}"
            )

        else:
            event_time = "All-day event"
        output.append(
            f"- {title} | {event_time}"
        )
        location = event.get("location")

        if location:
            output.append(
                f"  Location: {location}"
            )

        description = event.get("description")

        if description:
            output.append(
                f"  Description: {description}"
            )
        output.append("")
    return "\n".join(output)


#tool 1 - check todays schedule
@tool
def check_today_schedule() -> str:
    """
    Retrieve today's events from the user's primary
    Google Calendar using the Asia/Colombo timezone.
    """

    try:
        today = datetime.now(TIMEZONE).date()
        events = get_events_for_date(today)
        return format_calendar_events(
            events,
            today
        )

    except Exception as error:
        return f"Calendar schedule error: {error}"


#tool 2- check schedule for specific date
@tool
def check_schedule_for_date(target_date: str) -> str:
    """
    Retrieve calendar events for a specific date.

    Parameter:
        target_date:
            Date in YYYY-MM-DD format.

    Example:
        2026-12-02
    """

    try:
        parsed_date = date.fromisoformat(target_date)
        events = get_events_for_date(parsed_date)
        return format_calendar_events(
            events,
            parsed_date
        )
    except ValueError:
        return (
            "Invalid date format. "
            "Please use YYYY-MM-DD."
        )

    except Exception as error:
        return f"Calendar schedule error: {error}"


#tool3 - create new calendar event
@tool
def create_calendar_event(
    title: str,
    start_datetime: str,
    end_datetime: str,
    description: str = "",
    location: str = ""
) -> str:
    """
    Create a new event in the user's primary Google Calendar.

    Parameters:

        title:
            Event title.

        start_datetime:
            Start date and time.
            Format: YYYY-MM-DDTHH:MM:SS

        end_datetime:
            End date and time.
            Format: YYYY-MM-DDTHH:MM:SS

        description:
            Optional event description.

        location:
            Optional physical or online location.

    Times without timezone information use Asia/Colombo.
    """

    try:
        if not title or not title.strip():
            return "Event title cannot be empty."
        start = datetime.fromisoformat(start_datetime)
        end = datetime.fromisoformat(end_datetime)

        if start.tzinfo is None:
            start = start.replace(tzinfo=TIMEZONE)

        if end.tzinfo is None:
            end = end.replace(tzinfo=TIMEZONE)

        if end <= start:
            return (
                "The event end time must be "
                "after the start time."
            )

        service = get_calendar_service()

        event = {
            "summary": title.strip(),
            "description": description,
            "location": location,

            "start": {
                "dateTime": start.isoformat()
            },

            "end": {
                "dateTime": end.isoformat()
            }
        }

        created_event = service.events().insert(
            calendarId="primary",
            body=event
        ).execute()

        event_title = created_event.get(
            "summary",
            title
        )

        event_start = created_event["start"].get(
            "dateTime"
        )

        event_end = created_event["end"].get(
            "dateTime"
        )

        event_id = created_event.get("id")

        return (
            "Calendar event created successfully!\n"
            f"Title: {event_title}\n"
            f"Start: {event_start}\n"
            f"End: {event_end}\n"
            f"Location: {location or 'Not specified'}\n"
            f"Description: {description or 'Not specified'}\n"
            f"Event ID: {event_id}"
        )

    except ValueError:
        return (
            "Invalid date or time format. "
            "Use YYYY-MM-DDTHH:MM:SS."
        )

    except Exception as error:
        return (
            f"Calendar event creation error: {error}"
        )

