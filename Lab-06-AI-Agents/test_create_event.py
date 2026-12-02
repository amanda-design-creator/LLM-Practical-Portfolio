#test create event
# Tests the Calendar Agent's ability to create Google Calendar events with the specified title, date, time, and other event details.

from calendar_tools import create_calendar_event

print("Testing Google Calendar event creation...\n")

result = create_calendar_event.invoke({
    "title": "Part D - Calendar Tool Test",
    "start_datetime": "2026-12-02T10:00:00",
    "end_datetime": "2026-12-02T10:30:00",
    "description": "Temporary test event created for the PUSL3205 Lab 6 practical."
})

print(result)