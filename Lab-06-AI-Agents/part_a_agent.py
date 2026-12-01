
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
    temperature=0
)


# ==========================================================
# TOOL 1 - CALCULATOR
# ==========================================================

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

    if isinstance(node, ast.Expression):
        return evaluate_expression(node.body)

    elif isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value

    elif isinstance(node, ast.BinOp):

        operation = ALLOWED_OPERATORS.get(type(node.op))

        if operation:
            left = evaluate_expression(node.left)
            right = evaluate_expression(node.right)

            return operation(left, right)

    elif isinstance(node, ast.UnaryOp):

        operation = ALLOWED_OPERATORS.get(type(node.op))

        if operation:
            return operation(evaluate_expression(node.operand))

    raise ValueError("Unsupported mathematical expression")

#calculator
@tool
def calculator(expression: str) -> str:
    """
    Safely evaluate a mathematical expression and display it
    in the Windows Calculator application.
    """

    try:
        expression = (
            expression.replace("×", "*")
                      .replace("÷", "/")
                      .replace("^", "**")
        )

        parsed = ast.parse(expression, mode="eval")
        result = evaluate_expression(parsed)

        if isinstance(result, complex) or not isinstance(result, (int, float)):
            return "Unsupported calculation result."

        print("[EXECUTING] Opening Windows Calculator...")

        subprocess.Popen("calc.exe")
        time.sleep(3)

        windows = gw.getWindowsWithTitle("Calculator")

        if windows:

            window = windows[0]

            if window.isMinimized:
                window.restore()

            window.activate()
            time.sleep(1)

            pyautogui.write(expression, interval=0.1)
            pyautogui.press("enter")

            return f"Calculation: {expression} = {result}. Entered into Windows Calculator."

        return f"Calculation successful: {expression} = {result}. Calculator window was not found."

    except Exception as error:
        return f"Calculator error: {error}"


#date and time
@tool
def get_date_time() -> str:
    """Retrieve the current date, time and day of the week."""

    now = datetime.datetime.now().astimezone()

    return (
        f"Date: {now.strftime('%A, %d %B %Y')}\n"
        f"Time: {now.strftime('%I:%M:%S %p')}\n"
        f"Timezone: {now.tzname()}"
    )


#notepad
@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and write the supplied text."""

    try:
        print("[EXECUTING] Opening Notepad...")

        subprocess.Popen("notepad.exe")
        time.sleep(2)

        windows = gw.getWindowsWithTitle("Notepad")

        if windows:
            windows[0].activate()
            time.sleep(1)

            # Select and clear existing text
            pyautogui.hotkey("ctrl", "a")
            pyautogui.press("backspace")
            time.sleep(0.5)

        pyautogui.write(text, interval=0.05)

    except Exception as error:
        return f"Notepad error: {error}"


#file search
@tool
def search_files(directory: str, query: str) -> str:
    """
    Search for files by filename or extension
    inside a specified directory and its subdirectories.
    """

    if not os.path.isdir(directory):
        return f"Directory does not exist: {directory}"

    if not query.strip():
        return "Please provide a filename or extension to search for."

    print(f"[EXECUTING] Searching {directory} for {query}...")

    query = query.strip().lower()

    if query.startswith("*"):
        query = query[1:]

    matches = []

    for root, directories, files in os.walk(directory):

        directories[:] = [
            folder for folder in directories
            if folder.lower() not in {"node_modules", ".git", "__pycache__"}
        ]

        for filename in files:

            if filename.lower().endswith(query) or query in filename.lower():

                matches.append(os.path.join(root, filename))

                if len(matches) >= 50:
                    break

        if len(matches) >= 50:
            break

    if not matches:
        return f"No matching files found for '{query}'."

    return (
        f"Found {len(matches)} matching files:\n"
        + "\n".join(matches)
    )


#file creation
@tool
def create_text_file(directory: str, filename: str, content: str) -> str:
    """Create a text file with the supplied filename and content."""

    try:

        if not filename.strip():
            return "A filename must be provided."

        if os.path.basename(filename) != filename or filename in {".", ".."}:
            return "Invalid filename. Provide a filename without directory components."

        if not filename.lower().endswith(".txt"):
            return "Only .txt files are supported."

        if not os.path.isdir(directory):
            return f"Directory does not exist: {directory}"

        file_path = os.path.join(directory, filename)

        if os.path.exists(file_path):
            return f"File already exists: {file_path}. No changes were made."

        with open(file_path, "w", encoding="utf-8") as file:
            file.write(content)

        return f"File successfully created: {file_path}"

    except Exception as error:
        return f"File creation error: {error}"


#system information
@tool
def get_system_info() -> str:
    """Retrieve operating system, processor, CPU and RAM information."""

    try:

        memory = psutil.virtual_memory()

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
        return f"System information error: {error}"


#Register all tools
tools = [
    calculator,
    get_date_time,
    open_notepad,
    search_files,
    create_text_file,
    get_system_info
]

tool_map = {
    selected_tool.name: selected_tool
    for selected_tool in tools
}

llm_with_tools = llm.bind_tools(tools)


#agent system prompt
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
def run_agent(conversation, max_steps=5):

    for step in range(max_steps):

        response = llm_with_tools.invoke(conversation)
        conversation.append(response)

        if not response.tool_calls:
            return response.content

        for call in response.tool_calls:

            tool_name = call["name"]
            arguments = call["args"]

            print(f"\n[TOOL SELECTED] {tool_name}")
            print(f"[TOOL ARGUMENTS] {arguments}")

            try:

                selected_tool = tool_map[tool_name]

                result = selected_tool.invoke(arguments)

            except Exception as error:

                result = f"Tool execution failed: {error}"

            print(f"[TOOL RESULT] {result}")

            conversation.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"]
                )
            )

    return "Maximum agent execution steps reached."


#main chat interface
if __name__ == "__main__":

    pyautogui.FAILSAFE = True

    conversation = [
        SystemMessage(content=SYSTEM_PROMPT)
    ]

    print("\n========================================")
    print("       PART A - MULTI-TOOL AI AGENT")
    print("========================================")
    print("Available tools:")

    for selected_tool in tools:
        print(f"- {selected_tool.name}")

    print("\nType 'exit' to close the agent.")

    while True:
        try:
            user_input = input("\nYou: ").strip()
            if user_input.lower() in ["exit", "quit"]:
                print("\nAgent session ended.")
                break
            if not user_input:
                continue
            conversation.append(
                HumanMessage(content=user_input)
            )
            answer = run_agent(conversation)
            print(f"\nAgent: {answer}")

        except (KeyboardInterrupt, EOFError):
            print("\nAgent session ended.")
            break
