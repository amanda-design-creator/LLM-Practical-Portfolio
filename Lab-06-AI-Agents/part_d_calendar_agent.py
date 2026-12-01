
# PART D - GOOGLE CALENDAR AI AGENT


from datetime import datetime
from zoneinfo import ZoneInfo
from langchain_ollama import ChatOllama
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage
)

from calendar_tools import (
    check_today_schedule,
    check_schedule_for_date,
    create_calendar_event
)


#llm configuration
TIMEZONE = ZoneInfo("Asia/Colombo")

llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0
)


#Google calendar registration
tools = [
    check_today_schedule,
    check_schedule_for_date,
    create_calendar_event
]

llm_with_tools = llm.bind_tools(tools)

tool_map = {
    "check_today_schedule": check_today_schedule,
    "check_schedule_for_date": check_schedule_for_date,
    "create_calendar_event": create_calendar_event
}


#agent system prompt
SYSTEM_PROMPT = """
You are an intelligent University Calendar AI Assistant.

You have access to the user's Google Calendar.

AVAILABLE FUNCTIONS:

1. CHECK TODAY'S SCHEDULE
   Use check_today_schedule when the user asks about
   today's calendar events.

2. CHECK A SPECIFIC DATE
   Use check_schedule_for_date when the user asks about
   tomorrow, yesterday, next Monday or another specific date.

   Convert the requested date into YYYY-MM-DD format.

3. CREATE CALENDAR EVENTS
   Use create_calendar_event when the user wants to
   create or schedule an event.

REQUIRED EVENT INFORMATION:

- Event title
- Start date and time
- End date and time

OPTIONAL EVENT INFORMATION:

- Location
- Description

CONVERSATION RULES:

- Remember all information provided earlier.
- Combine new information with previously supplied details.
- Never ask users to repeat information already provided.
- Ask for all missing required details together.
- Do not ask for optional information unnecessarily.
- Do not create events until all required information
  is available.

DATE AND TIME RULES:

- The current date and time are provided below.
- Use this information to interpret relative dates.
- Tomorrow means the calendar date immediately after today.
- Today means the current calendar date.
- Use Asia/Colombo timezone.
- Convert event dates into YYYY-MM-DDTHH:MM:SS.
- Never guess missing dates or times.

TOOL RULES:

- Always use the appropriate calendar tool.
- Never invent calendar events.
- Never claim an event was created without successful
  tool confirmation.
- Report tool errors honestly.
- Present results clearly and concisely.
"""


#system message
def create_system_message():
    current_datetime = datetime.now(TIMEZONE)
    return SystemMessage(
        content=(
            SYSTEM_PROMPT
            + "\n\nCurrent date and time in Sri Lanka: "
            + current_datetime.strftime(
                "%A, %d %B %Y, %I:%M %p"
            )
            + "\nCurrent date (YYYY-MM-DD): "
            + current_datetime.strftime("%Y-%m-%d")
        )
    )


#agent execuion function
def run_calendar_agent(user_input, conversation_history):
    conversation_history[0] = create_system_message()
    conversation_history.append(
        HumanMessage(content=user_input)
    )
    max_iterations = 5

    for iteration in range(max_iterations):
        response = llm_with_tools.invoke(
            conversation_history
        )
        if not response.tool_calls:
            conversation_history.append(response)
            return response.content
        conversation_history.append(response)
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]
            print(
                f"\nExecuting tool: {tool_name}"
            )
            try:
                selected_tool = tool_map.get(tool_name)
                if selected_tool:
                    result = selected_tool.invoke(
                        tool_args
                    )
                else:
                    result = (
                        f"Unknown tool: {tool_name}"
                    )
            except Exception as error:
                result = (
                    f"Tool execution failed: {error}"
                )

            conversation_history.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_id
                )
            )
    return (
        "I encountered difficulty completing your request. "
        "Please try again."
    )


#main program
if __name__ == "__main__":

    print("=" * 60)

    print(
        "          UNIVERSITY CALENDAR AI ASSISTANT"
    )

    print("=" * 60)
    print("\nAvailable functions:")
    print("- Check today's schedule")
    print("- Check tomorrow's schedule")
    print("- Check events on a specific date")
    print("- Create new calendar events")
    print("\nType 'exit' to close the assistant.")
    conversation_history = [
        create_system_message()
    ]

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() == "exit":
            print(
                "\nCalendar Assistant: Goodbye!"
            )
            break
        if not user_input:
            continue
        try:
            response = run_calendar_agent(
                user_input,
                conversation_history
            )
            print(
                "\nCalendar Assistant:",
                response
            )
        except Exception as error:
            print(
                "\nAn error occurred:",
                error
            )

