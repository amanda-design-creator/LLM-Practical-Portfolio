#Test Schedule
# Tests the Calendar Agent's ability to retrieve and display schedules from Google Calendar for today, tomorrow, and a specified date.

from calendar_tools import check_today_schedule

print("Testing today's Google Calendar schedule...\n")
result = check_today_schedule.invoke({})
print(result)