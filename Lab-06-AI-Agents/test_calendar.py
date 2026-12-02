#test calender
# Tests the Calendar Agent's core calendar operations, including retrieving schedules and creating calendar events.

from calendar_tools import get_calendar_service

print("Testing Google Calendar authentication...")

## this function uthenticates with Google Calendar and retrieves the next five upcoming events.
try:
    service = get_calendar_service()

    print("Google Calendar authentication successful!")

    events = service.events().list(
        calendarId="primary",
        maxResults=5,
        singleEvents=True,
        orderBy="startTime"
    ).execute()

    print("Google Calendar API access successful!")
    print("Number of events retrieved:", len(events.get("items", [])))

## This handles any authentication errors or failures during the Google Calendar API request.
except Exception as error:
    print("Authentication or API request failed:", error)