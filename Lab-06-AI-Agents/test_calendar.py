from calendar_tools import get_calendar_service

print("Testing Google Calendar authentication...")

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

except Exception as error:
    print("Authentication or API request failed:", error)