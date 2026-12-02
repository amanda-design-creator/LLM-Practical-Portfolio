
# PART A - MULTI-TOOL AI AGENT

import ast
import datetime
import operator
import os
import platform
import subprocess
import time

import psutil
import pyautogui
import pygetwindow as gw

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)


#initialising LLM
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0 #encourages more consistent and predictable responses
)

#defines the mathematical operations that the calculator is allowed to perform
ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg
}


def evaluate_expression(node):

    #handles the complete mathematical expression by evaluating its main component
    if isinstance(node, ast.Expression):
        return evaluate_expression(node.body)

    #allows numeric values such as integers and decimals
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value

    elif isinstance(node, ast.BinOp):

        #identifies the mathematical operator used in the expression
        operation = ALLOWED_OPERATORS.get(type(node.op))

        if operation:
            #evaluate both sides of the expression before applying the operator
            left = evaluate_expression(node.left)
            right = evaluate_expression(node.right)

            return operation(left, right)

    #handles unary operations, such as negative numbers
    elif isinstance(node, ast.UnaryOp):

        operation = ALLOWED_OPERATORS.get(type(node.op))

        if operation:
            return operation(evaluate_expression(node.operand))
    #rejects expressions containing unsupported values or operations
    raise ValueError("Unsupported mathematical expression")

#calculator
#registers the calculator as a tool that the AI agent can call whenever the user requests a mathematical calculation
@tool
def calculator(expression: str) -> str:
    """
    Safely evaluate a mathematical expression and display it
    in the Windows Calculator application.
    """

    try:
        #converts common mathematical symbols into Python operators so that the expression can be processed consistently
        expression = (
            expression.replace("×", "*")
                      .replace("÷", "/")
                      .replace("^", "**")
        )

        #parse the expression into an Abstract Syntax Tree (AST) and evaluate it using only the approved mathematical operations.
        parsed = ast.parse(expression, mode="eval")
        result = evaluate_expression(parsed)

        #rejects results that are not ordinary numeric values
        if isinstance(result, complex) or not isinstance(result, (int, float)):
            return "Unsupported calculation result."

        print("[EXECUTING] Opening Windows Calculator...")

        #launches the Windows Calculator application
        subprocess.Popen("calc.exe")
        time.sleep(3)

        #finds the Calculator window so that keyboard input can be sent to it
        windows = gw.getWindowsWithTitle("Calculator")

        if windows:

            window = windows[0]

            #restore the Calculator window if it is currently minimised
            if window.isMinimized:
                window.restore()

            #brings the Calculator window to the foreground
            window.activate()
            time.sleep(1)

            #enters the mathematical expression and press Enter
            pyautogui.write(expression, interval=0.1)
            pyautogui.press("enter")

            return f"Calculation: {expression} = {result}. Entered into Windows Calculator."
        
        #returns the calculated result even if the Calculator window could not be located
        return f"Calculation successful: {expression} = {result}. Calculator window was not found."

    except Exception as error:
        #reports errors that occur during calculation or application interaction
        return f"Calculator error: {error}"


#date and time
#registers a tool that retrieves the computer's current date, local time and timezone information
@tool
def get_date_time() -> str:
    """Retrieve the current date, time and day of the week."""

    #retrieves the current local date and time, including timezone information
    now = datetime.datetime.now().astimezone()

    #formats the date, time and timezone into a readable response
    return (
        f"Date: {now.strftime('%A, %d %B %Y')}\n"
        f"Time: {now.strftime('%I:%M:%S %p')}\n"
        f"Timezone: {now.tzname()}"
    )


#notepad
#registers a tool that opens Windows Notepad and enters text supplied by the user
@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and write the supplied text."""

    try:
        print("[EXECUTING] Opening Notepad...")

        #launches the Notepad application
        subprocess.Popen("notepad.exe")
        time.sleep(2)

        #locates the Notepad window so that text can be entered into it
        windows = gw.getWindowsWithTitle("Notepad")

        if windows:
            #brings the first matching Notepad window to the foreground
            windows[0].activate()
            time.sleep(1)

            #selects and clear existing text
            pyautogui.hotkey("ctrl", "a")
            pyautogui.press("backspace")
            time.sleep(0.5)

        #types the text supplied by the user into Notepad
        pyautogui.write(text, interval=0.05)

    except Exception as error:
        #returns an error message if Notepad cannot be opened or the text cannot be entered
        return f"Notepad error: {error}"


#file search
#registers a tool that searches for files by filename or extension within a user-specified directory and its subdirectories
@tool
def search_files(directory: str, query: str) -> str:
    """
    Search for files by filename or extension
    inside a specified directory and its subdirectories.
    """
    #checks whether the directory provided by the user exists
    if not os.path.isdir(directory):
        return f"Directory does not exist: {directory}"

    #requires a search term before starting the search
    if not query.strip():
        return "Please provide a filename or extension to search for."

    print(f"[EXECUTING] Searching {directory} for {query}...")

    #converts the search term to lowercase for case-insensitive matching
    query = query.strip().lower()

    #removes a leading wildcard (*) if the user includes one
    if query.startswith("*"):
        query = query[1:]

    #stores the paths of files that match the search term
    matches = []

    #walks through the specified directory and its subdirectories
    for root, directories, files in os.walk(directory):

        #skips unnecessary or large folders to avoid searching common dependency, version-control and cache directories
        directories[:] = [
            folder for folder in directories
            if folder.lower() not in {"node_modules", ".git", "__pycache__"}
        ]

        #checks each filename against the requested search term
        for filename in files:

            #matches files whose names contain the query or whose extensions end with the query
            if filename.lower().endswith(query) or query in filename.lower():

                #stores the full path of each matching file.
                matches.append(os.path.join(root, filename))

                #limits the number of results to prevent excessively long output
                if len(matches) >= 50:
                    break

        #stops searching once the maximum number of results has been collected
        if len(matches) >= 50:
            break

    #informs the user if no files match the search term
    if not matches:
        return f"No matching files found for '{query}'."

    #returns the number of matching files and their full paths
    return (
        f"Found {len(matches)} matching files:\n"
        + "\n".join(matches)
    )


#file creation
#registesr a tool that creates a new text file using a filename and content supplied by the user
@tool
def create_text_file(directory: str, filename: str, content: str) -> str:
    """Create a text file with the supplied filename and content."""

    try:

        #ensures that the user has provided a filename
        if not filename.strip():
            return "A filename must be provided."

        #prevents directory paths or special directory references from being included in the filename
        if os.path.basename(filename) != filename or filename in {".", ".."}:
            return "Invalid filename. Provide a filename without directory components."

        #restricts file creation to the .txt format
        if not filename.lower().endswith(".txt"):
            return "Only .txt files are supported."

        #confirms that the destination directory exists
        if not os.path.isdir(directory):
            return f"Directory does not exist: {directory}"

        #combines the selected directory and filename into a complete file path
        file_path = os.path.join(directory, filename)

        #prevents accidental replacement of an existing file
        if os.path.exists(file_path):
            return f"File already exists: {file_path}. No changes were made."

        #creates the new text file and write the supplied content. UTF-8 encoding supports a wider range of characters
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(content)
        return f"File successfully created: {file_path}"

    
    except Exception as error:
        #reports any errors that occur during file creation
        return f"File creation error: {error}"


#system information
#registers a tool that retrieves information about the computers operating system, processor, CPU cores and available memory.
@tool
def get_system_info() -> str:
    """Retrieve operating system, processor, CPU and RAM information."""

    try:
        #retrieves the computer's virtual memory information
        memory = psutil.virtual_memory()

        #Collects and format the system specifications into a readable response
        #RAM values are converted from bytes into gigabytes
        return (
            f"Operating System: {platform.system()} {platform.release()}\n"
            f"System Version: {platform.version()}\n"
            f"Processor: {platform.processor()}\n"
            f"Physical CPU Cores: {psutil.cpu_count(logical=False)}\n"
            f"Logical CPU Cores: {psutil.cpu_count(logical=True)}\n"
            f"Total RAM: {memory.total / (1024 ** 3):.2f} GB\n"
            f"Available RAM: {memory.available / (1024 ** 3):.2f} GB"
        )

    except Exception as error:
        #returns an error message if system information cannot be retrieved
        return f"System information error: {error}"


#Register all tools
#to collect all six tools that the AI agent can use
tools = [
    calculator,
    get_date_time,
    open_notepad,
    search_files,
    create_text_file,
    get_system_info
]

#to create a dictionary that maps each tool's name to its function
#this allows the agent to locate and execute a requested tool
tool_map = {
    selected_tool.name: selected_tool
    for selected_tool in tools
}

#binds the registered tools to the language model so it can request their execution when necessary
llm_with_tools = llm.bind_tools(tools)


#agent system prompt
#defines the instructions that guide the agent's behaviour and explain the purpose of each available tool
SYSTEM_PROMPT = """
You are a helpful desktop AI assistant.

You have access to the following tools:

1. calculator - Performs mathematical calculations.
2. get_date_time - Retrieves the current date and time.
3. open_notepad - Opens Notepad and writes text.
4. search_files - Searches for files in a specified directory.
5. create_text_file - Creates a text file with supplied content.
6. get_system_info - Retrieves computer specifications.

RULES:

- Select the appropriate tool whenever a request requires one.
- Never invent tool results.
- Pass accurate arguments to the selected tool.
- For file operations, use the directory explicitly supplied by the user.
- Never assume a directory path.
- Do not create or overwrite files without user authorisation.
- Use the tool results when generating your final response.
- Keep responses clear and concise.
"""


#agent execution loop
#processes the conversation and manage tool execution
#the agent can perform multiple tool calls before returning a final response
def run_agent(conversation, max_steps=5):

    #limits the number of execution cycles to prevent an endless tool-calling loop
    for step in range(max_steps):

        #send the conversation history to the language model
        #the model decides whether to respond directly or request a tool
        response = llm_with_tools.invoke(conversation)

        #stores the model's response to maintain the conversation context
        conversation.append(response)

        #if no tool is requested, return the model's response to the user
        if not response.tool_calls:
            return response.content

        #to process each tool requested by the language model
        for call in response.tool_calls:

            #extracts the selected tool's name and required input arguments
            tool_name = call["name"]
            arguments = call["args"]

            print(f"\n[TOOL SELECTED] {tool_name}")
            print(f"[TOOL ARGUMENTS] {arguments}")

            try:
                #to find the requested tool from the registered tool dictionary
                selected_tool = tool_map[tool_name]

                #executes the selected tool using the arguments provided by the model
                result = selected_tool.invoke(arguments)

            except Exception as error:
                #captures errors such as an unknown tool or a failed execution
                result = f"Tool execution failed: {error}"

            print(f"[TOOL RESULT] {result}")

            #adds the tool's result to the conversation history.
            #the tool call ID links the result to the model's original request
            conversation.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"]
                )
            )

    # Return a fallback response if the maximum number of execution steps is reached
    return "Maximum agent execution steps reached."


#main chat interface
#starts the application and provide a terminal-based interface through which users can interact with the multi-tool agent.
if __name__ == "__main__":

    #enables PyAutoGUI's fail-safe feature
    pyautogui.FAILSAFE = True

    #initialises the conversation with the agent's system instructions
    conversation = [
        SystemMessage(content=SYSTEM_PROMPT)
    ]

    print("\n========================================")
    print("       PART A - MULTI-TOOL AI AGENT")
    print("========================================")
    print("Available tools:")

    #displays the names of all registered tools automatically
    for selected_tool in tools:
        print(f"- {selected_tool.name}")

    print("\nType 'exit' to close the agent.")

    #to keep the agent running until the user chooses to exit
    while True:
        try:
            #reads the user's request and remove unnecessary spaces
            user_input = input("\nYou: ").strip()

            #ends the application when the user enters an exit command
            if user_input.lower() in ["exit", "quit"]:
                print("\nAgent session ended.")
                break

            #ignores empty messages and wait for the next request
            if not user_input:
                continue

            #adds the user's latest message to the conversation history
            conversation.append(
                HumanMessage(content=user_input)
            )

            #passes the conversation to the agent for processing
            answer = run_agent(conversation)
            print(f"\nAgent: {answer}")

        except (KeyboardInterrupt, EOFError):
            #allows the user to stop the application using the keyboard or when the input stream is closed
            print("\nAgent session ended.")
            break
