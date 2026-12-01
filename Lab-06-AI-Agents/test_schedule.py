from calendar_tools import check_today_schedule

print("Testing today's Google Calendar schedule...\n")

result = check_today_schedule.invoke({})

print(result)