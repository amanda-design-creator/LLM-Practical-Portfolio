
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
#configuring the language model and sri lankan time zone. The Asia colombo time zone ensure that calendar dates and time follow the local time
TIMEZONE = ZoneInfo("Asia/Colombo")

llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0 #to encourage more consistent response
)


#Google calendar registration
tools = [
    check_today_schedule,
    check_schedule_for_date,
    create_calendar_event
]

#This function is used to register the google calendar tools that the language model can use. 
# This allows the agent to identify and excute the requested tool
llm_with_tools = llm.bind_tools(tools)

tool_map = {
    "check_today_schedule": check_today_schedule,
    "check_schedule_for_date": check_schedule_for_date,
    "create_calendar_event": create_calendar_event
}


#agent system prompt
#this explains when to use each calendar tool and how to handle user requests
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
#this function creates a system message containing the agent instructions and current date and time
#this helps the language model correctly interpret requests such as today and tomorrow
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
#this processes user requests, manage tool execution and maintain conversation history
def run_calendar_agent(user_input, conversation_history):

    #refreshes the system memory so that the agent uses the current date and time
    conversation_history[0] = create_system_message() 

    #adds the users latest message tothe conversation history
    conversation_history.append(
        HumanMessage(content=user_input)
    )
    max_iterations = 5

    for iteration in range(max_iterations):

        #sends the conversation history to the language model and recieve its response
        response = llm_with_tools.invoke(
            conversation_history
        )

        #if no tool is requested, this will return the language models respone to the user
        if not response.tool_calls:
            conversation_history.append(response)
            return response.content

        #stores the assistants response before processing its requested tool calls
        conversation_history.append(response)

        #to process each toolrequested by the language model
        for tool_call in response.tool_calls:

            #extratcs the tool name, inputs arguments and uniques tool call ID
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]
            print(
                f"\nExecuting tool: {tool_name}"
            )
            try:
                #to find the corresponding python function using the tool name
                selected_tool = tool_map.get(tool_name)
                if selected_tool:

                    #executes the selected calendar tool using the arguments provided by the model
                    result = selected_tool.invoke(
                        tool_args
                    )
                else:

                    #returns an error message if the requested tool is not registered
                    result = (
                        f"Unknown tool: {tool_name}"
                    )
            except Exception as error:

                #captures errors that occur during the tool execution
                result = (
                    f"Tool execution failed: {error}"
                )

            #adds the tool result to the conversation history and the tool call ID links the result to the original request
            conversation_history.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_id
                )
            )

    #returns a fallbakc message if the agent cannot complete the request within the maximum number of execution iterations
    return (
        "I encountered difficulty completing your request. "
        "Please try again."
    )


#main program
#this section runs when the python file is executed directly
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

    #initialise the conversation history with the system instrucions
    conversation_history = [
        create_system_message()
    ]

    #keeps the assistant running until the user chooses to wait
    while True:

        #reads the user request and removes unnecessary spaces
        user_input = input("\nYou: ").strip()

        #when the user enters exit, the application will close
        if user_input.lower() == "exit":
            print(
                "\nCalendar Assistant: Goodbye!"
            )
            break

        #ignore empty inputs and waits for the next user request
        if not user_input:
            continue

        #passes the user request and conversation history to the agent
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

