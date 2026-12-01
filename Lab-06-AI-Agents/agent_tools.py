"""
PUSL 3205 - Part A Exercise: Calculator agent expanded with multiple tools
Tools: calculator, date/time, notepad, file search, file creation, system info
Run in your rag_env:  python agent_tools.py
"""

# ---------- Imports ----------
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
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

# ---------- LLM ----------
llm = ChatOllama(model="llama3.2:3b", temperature=0)


# ---------- Safe math helper ----------
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported expression")


def _clean_expr(expression: str) -> str:
    return expression.replace("x", "*").replace("X", "*").replace("×", "*").replace("÷", "/")


# ---------- Tool 1: Calculator ----------
@tool
def open_calculator(expression: str) -> str:
    """Open the Windows Calculator app and type a math expression into it.
    Use this for ANY calculation. The expression must use only numbers and
    the operators + - * / (for example '7*4' or '25*4')."""
    print("[EXECUTING] Opening Windows Calculator...")
    try:
        result = _safe_eval(ast.parse(_clean_expr(expression), mode="eval"))
    except Exception:
        return f"Could not understand the expression: {expression}"

    subprocess.Popen("calc.exe")
    time.sleep(2)
    windows = gw.getWindowsWithTitle("Calculator")
    if windows:
        try:
            windows[0].activate()
        except Exception:
            pass
        time.sleep(0.5)

    pyautogui.write(_clean_expr(expression), interval=0.15)
    pyautogui.press("enter")
    return f"Entered {expression} into Windows Calculator. The result is {result}."


# ---------- Tool 2: Date and time ----------
@tool
def get_date_time() -> str:
    """Get the current date and time. Use this whenever the user asks
    for today's date, the current time, or the day of the week."""
    now = datetime.datetime.now()
    return now.strftime("Today is %A, %d %B %Y. The time is %I:%M %p.")


# ---------- Tool 3: Notepad ----------
@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and write the given text into it.
    Use this when the user asks to open Notepad and write something.
    'text' is ONLY the content to write (for example 'Hello Students')."""
    print("[EXECUTING] Opening Notepad...")
    subprocess.Popen("notepad.exe")
    time.sleep(2)
    windows = gw.getWindowsWithTitle("Notepad")
    if windows:
        try:
            windows[0].activate()
        except Exception:
            pass
        time.sleep(0.5)
    pyautogui.hotkey("ctrl", "n")
    time.sleep(1)
    pyautogui.write(text, interval=0.05)
    return f"Opened Notepad and wrote: {text}"


# ---------- Tool 4: File search ----------
@tool
def search_files(directory: str, query: str) -> str:
    """Search for files in a directory (and its sub-folders) by name or extension.
    'directory' is a folder path such as 'D:\\MSC AI'.
    'query' is an extension like 'pdf' or '.pdf', or part of a file name like 'report'."""
    print(f"[EXECUTING] Searching '{directory}' for '{query}'...")
    if not os.path.isdir(directory):
        return f"The directory does not exist: {directory}"

    q = query.strip().lower().lstrip("*")
    is_extension = q.startswith(".") or (q.isalnum() and len(q) <= 5)
    if is_extension and not q.startswith("."):
        q = "." + q

    matches = []
    for root, _dirs, files in os.walk(directory):
        for name in files:
            lower = name.lower()
            if (is_extension and lower.endswith(q)) or (not is_extension and q in lower):
                matches.append(os.path.join(root, name))
                if len(matches) >= 50:  # keep output small for the small LLM
                    break
        if len(matches) >= 50:
            break

    if not matches:
        return f"No files matching '{query}' found in {directory}."
    suffix = " (showing first 50)" if len(matches) >= 50 else ""
    return f"Found {len(matches)} file(s){suffix}:\n" + "\n".join(matches)


# ---------- Tool 5: File creation ----------
@tool
def create_text_file(directory: str, filename: str, content: str) -> str:
    """Create a text file with the given content.
    'directory' is the folder path (for example 'D:\\MSC AI'),
    'filename' is the file name (for example 'test.txt'),
    'content' is the text to write inside the file."""
    print(f"[EXECUTING] Creating file {filename} in {directory}...")
    try:
        os.makedirs(directory, exist_ok=True)
        full_path = os.path.join(directory, filename)
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Created file {full_path} with content: {content}"
    except Exception as e:
        return f"Could not create the file: {e}"


# ---------- Tool 6: System information ----------
@tool
def get_system_info() -> str:
    """Get the computer's specifications: operating system, processor and memory.
    Use this when the user asks about their computer, PC or system specs."""
    ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    return (
        f"OS: {platform.system()} {platform.release()} (version {platform.version()})\n"
        f"Processor: {platform.processor()}\n"
        f"CPU cores: {psutil.cpu_count(logical=False)} physical, {psutil.cpu_count(logical=True)} logical\n"
        f"Memory: {ram_gb:.1f} GB RAM"
    )


# ---------- Register tools ----------
tools = [
    open_calculator,
    get_date_time,
    open_notepad,
    search_files,
    create_text_file,
    get_system_info,
]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = (
    "You are a helpful desktop assistant that can use tools.\n"
    "Pick the right tool for the request:\n"
    "- calculations -> open_calculator (never calculate yourself)\n"
    "- date or time -> get_date_time\n"
    "- open Notepad and write text -> open_notepad\n"
    "- find files by name or extension -> search_files\n"
    "- create a file with content -> create_text_file\n"
    "- computer specifications -> get_system_info\n"
    "Call only the tool(s) needed. After the tool returns, answer the user "
    "briefly using the tool result."
)


# ---------- Agent execution loop ----------
def run_agent(messages, max_steps=4):
    for _ in range(max_steps):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            return response.content

        for call in response.tool_calls:
            print(f"\n[TOOL SELECTED] {call['name']}")
            print(f"[TOOL ARGUMENTS] {call['args']}")
            try:
                result = tool_map[call["name"]].invoke(call["args"])
            except Exception as e:
                result = f"Tool error: {e}"
            print(f"[TOOL RESULT] {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "Sorry, I could not finish that request."


# ---------- Run and test ----------
if __name__ == "__main__":
    pyautogui.FAILSAFE = True  # move mouse to a screen corner to abort
    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    print("Multi-tool Agent ready. Type 'exit' to quit.")

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("exit", "quit"):
            break
        # Keep history short so the 3B model doesn't get confused by old tool calls
        messages = [messages[0]] + messages[-6:]
        messages.append(HumanMessage(content=user_input))
        answer = run_agent(messages)
        print(f"\nAgent: {answer}")