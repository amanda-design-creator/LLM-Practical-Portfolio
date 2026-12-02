# PART D - GOOGLE CALENDAR TOOLS

#libraries for handling file paths, dates, times and timezone conversion
from pathlib import Path
from datetime import datetime, date, time, timedelta
from zoneinfo import ZoneInfo

#google authentication libraries for OAuth 2.0
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request

#the Google Calendar API client used to communicate with Calendar
from googleapiclient.discovery import build

#the LangChain tool decorator to make functions available to the AI agent
from langchain_core.tools import tool


#google calendar configuration

#define the permission scope required to create and manage calendar events
SCOPES = [
    "https://www.googleapis.com/auth/calendar.events"
]
#identify the folder containing this Python file
BASE_DIR = Path(__file__).resolve().parent

#define the locations of the Google OAuth credentials and saved access token
CREDENTIALS_FILE = BASE_DIR / "credentials.json"
TOKEN_FILE = BASE_DIR / "token.json"

#set the timezone to Sri Lankan Standard Time. this ensures that calendar dates and times are handled using Asia/Colombo
TIMEZONE = ZoneInfo("Asia/Colombo")


#google calendar authenticataion
#defines a function that authenticates the user with Google Calendar and returns a service object for making API requests
def get_calendar_service():
    """
    Authenticate with Google Calendar using OAuth 2.0
    and return the Google Calendar API service.
    """
    credentials = None

    #check whether the Google OAuth credentials file exists. This file is required to begin the authentication process
    if not CREDENTIALS_FILE.exists():
        raise FileNotFoundError(
            f"Credentials file not found: {CREDENTIALS_FILE}"
        )

    #load previously saved user credentials if a token file exists.This avoids requiring the user to authenticate every time
    if TOKEN_FILE.exists():
        credentials = Credentials.from_authorized_user_file(
            TOKEN_FILE,
            SCOPES
        )

    #refresh the access token if it has expired and a refresh token is available
    if (
        credentials
        and credentials.expired
        and credentials.refresh_token
    ):
        credentials.refresh(Request())

    #start a new OAuth authentication process if valid credentials are not already available
    if not credentials or not credentials.valid:
        flow = InstalledAppFlow.from_client_secrets_file(
            CREDENTIALS_FILE,
            SCOPES
        )

        #open a local authentication server so the user can sign in to their Google account and grant permission
        credentials = flow.run_local_server(port=0)

    # Save the latest credentials to the token file.This allows them to be reused during future executions
    TOKEN_FILE.write_text(
        credentials.to_json(),
        encoding="utf-8"
    )

    #builds the Google Calendar API service using the authenticated credentials
    service = build(
        "calendar",
        "v3",
        credentials=credentials
    )

    #returns the service object so other functions can access Google Calendar
    return service


#common function - reteive events for a day
# Define a reusable function that retrieves all calendar events scheduled for a particular date
def get_events_for_date(target_date):
    """
    Retrieve Google Calendar events for a specific date.
    Parameters:
        target_date: Python date object.
    Returns:
        List of calendar events.
    """

    #validates the input to ensure that a proper date object is provided
    if not isinstance(target_date, date):
        raise ValueError("A valid date is required.")

    #authenticates with Google Calendar and obtain the API service
    service = get_calendar_service()

    #defines the beginning of the requested day in Sri Lankan time
    start_of_day = datetime.combine(
        target_date,
        time.min,
        tzinfo=TIMEZONE
    )

    #defines the beginning of the following day
    #this creates an exclusive end boundary for retrieving that day's events
    end_of_day = datetime.combine(
        target_date + timedelta(days=1),
        time.min,
        tzinfo=TIMEZONE
    )

    #requests calendar events that fall within the specified date range
    events_result = service.events().list(
        calendarId="primary",
        timeMin=start_of_day.isoformat(),
        timeMax=end_of_day.isoformat(),
        singleEvents=True,
        orderBy="startTime",
        maxResults=100
    ).execute()

    #returns the retrieved events.
    #returns an empty list if no events are found
    return events_result.get("items", [])


#common function- formats calendar event

#defines a reusable function that converts the retrieved calendar events into readable text for the AI agent and user
def format_calendar_events(events, target_date):
    """
    Format calendar events into readable text.
    """
    #converts the requested date into a readable format
    formatted_date = target_date.strftime("%d %B %Y")

    #checks whether the requested date contains any scheduled events
    if not events:
        return (
            f"You have no scheduled events for "
            f"{formatted_date}."
        )
    #initialises the output with the requested date as the schedule heading
    output = [
        f"Calendar Schedule - {formatted_date}",
        ""
    ]

    #processes each retrieved event individually
    for event in events:

        #retrieves the event title
        title = event.get(
            "summary",
            "Untitled event"
        )

        #extracts the start and end information from the event
        start = event.get("start", {})
        end = event.get("end", {})

        #checks whether the event has specific start and end times
        if "dateTime" in start:

            #converts the event's start time into the Sri Lankan timezone
            start_time = datetime.fromisoformat(
                start["dateTime"]
            ).astimezone(TIMEZONE)

            #converts the event's end time into the Sri Lankan timezone
            end_time = datetime.fromisoformat(
                end["dateTime"]
            ).astimezone(TIMEZONE)

            #formats the event's start and end times for display
            event_time = (
                f"{start_time.strftime('%I:%M %p')} - "
                f"{end_time.strftime('%I:%M %p')}"
            )

        else:
            #identify events that do not have specific times as all-day events
            event_time = "All-day event"

        #adds the event title and time to the output
        output.append(
            f"- {title} | {event_time}"
        )

        #retrieves the event location if one has been provided
        location = event.get("location")

        if location:
            #includes the location in the formatted output
            output.append(
                f"  Location: {location}"
            )

        #retrieves the event description if one is available
        description = event.get("description")

        if description:
            #includes the event description in the formatted output
            output.append(
                f"  Description: {description}"
            )
        #adds an empty line to separate individual events
        output.append("")

    #combines all output lines into one readable text response
    return "\n".join(output)


#tool 1 - check todays schedule
#registees a LangChain tool that retrieves events scheduled for today
@tool
def check_today_schedule() -> str:
    """
    Retrieve today's events from the user's primary
    Google Calendar using the Asia/Colombo timezone.
    """

    try:
        #retrieves todays date according to Sri Lankan local time
        today = datetime.now(TIMEZONE).date()

        #retrieves all events scheduled for today
        events = get_events_for_date(today)

        #formats the retrieved events into a readable schedule
        return format_calendar_events(
            events,
            today
        )

    except Exception as error:
        #returns an informative error if the calendar cannot be accessed
        return f"Calendar schedule error: {error}"


#tool 2- check schedule for specific date
#registers a tool that allows the agent to retrieve events for a date specified by the user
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
        #converts the supplied date string into a Python date object
        parsed_date = date.fromisoformat(target_date)

        #retrieves events scheduled for the requested date
        events = get_events_for_date(parsed_date)

        #formats the retrieved events into a readable response
        return format_calendar_events(
            events,
            parsed_date
        )
    except ValueError:
        #informs the user if the supplied date is invalid or does not follow the expected format
        return (
            "Invalid date format. "
            "Please use YYYY-MM-DD."
        )

    except Exception as error:
        #handles errors related to Google Calendar access or event retrieval
        return f"Calendar schedule error: {error}"


#tool3 - create new calendar event
#registers a tool that allows the AI agent to create new events in the user's primary Google Calendar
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
        #ensures that the event title is provided and is not empty
        if not title or not title.strip():
            return "Event title cannot be empty."

        #converts the supplied start and end date-time strings into Python datetime objects
        start = datetime.fromisoformat(start_datetime)
        end = datetime.fromisoformat(end_datetime)

        #assigns the Sri Lankan timezone when the supplied start time does not already contain timezone information
        if start.tzinfo is None:
            start = start.replace(tzinfo=TIMEZONE)

        if end.tzinfo is None:
            end = end.replace(tzinfo=TIMEZONE)

        #validates the event duration
        #the end time must be later than the start time
        if end <= start:
            return (
                "The event end time must be "
                "after the start time."
            )

        #authenticates with Google Calendar before creating the event
        service = get_calendar_service()

        #prepare the event details in the format required by the Google Calendar API
        #optional description and location fields are included as well
        event = {
            "summary": title.strip(),
            "description": description,
            "location": location,

            #specifies the event's starting date and time
            "start": {
                "dateTime": start.isoformat()
            },

            #specifies the event's ending date and time
            "end": {
                "dateTime": end.isoformat()
            }
        }

        #sends a request to Google Calendar to create the new event
        created_event = service.events().insert(
            calendarId="primary",
            body=event
        ).execute()

        #retrieves the confirmed event title returned by Google Calendar.
        event_title = created_event.get(
            "summary",
            title
        )

        #retrieves the confirmed start and end date-time values.
        event_start = created_event["start"].get(
            "dateTime"
        )

        event_end = created_event["end"].get(
            "dateTime"
        )

        #retrieves the unique ID assigned to the newly created event
        event_id = created_event.get("id")

        #returns a confirmation containing the created event's details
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
        #handles invalid date or time values supplied by the user
        return (
            "Invalid date or time format. "
            "Use YYYY-MM-DDTHH:MM:SS."
        )

    except Exception as error:
        #reports errors that occur during authentication or while creating the Google Calendar event
        return (
            f"Calendar event creation error: {error}"
        )

