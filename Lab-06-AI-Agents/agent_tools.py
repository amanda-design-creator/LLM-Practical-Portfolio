#Part A Exercise: Calculator Agent Expanded with Multiple Tools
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

#llm
llm = ChatOllama(model="llama3.2:3b", temperature=0)


#safe math helper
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
    #If the input is a complete expression, evaluate its main component
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)

    #allows numeric constants such as integers and decimal numbers
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    # Handle calculations involving two values, such as addition, subtraction, multiplication, division and exponentiation.
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        #evaluates both sides of the expression and apply the approved operator
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    
    #handles unary operations, such as negative numbers
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    
    #rejects expressions containing unsupported operations or values
    raise ValueError("Unsupported expression")


def _clean_expr(expression: str) -> str:
    #Replace alternative multiplication symbols with * and the division symbol with / before evaluating the expression
    return expression.replace("x", "*").replace("X", "*").replace("×", "*").replace("÷", "/")


#calculator tool
# Register a calculator tool that evaluates mathematical expressions
# and enters them into the Windows Calculator application
@tool
def open_calculator(expression: str) -> str:
    """Open the Windows Calculator app and type a math expression into it.
    Use this for ANY calculation. The expression must use only numbers and
    the operators + - * / (for example '7*4' or '25*4')."""
    print("[EXECUTING] Opening Windows Calculator...")
    try:
        #Clean and parse the supplied expression into an Abstract Syntax Tree. Evaluate it using only the operators defined in the approved list.
        result = _safe_eval(ast.parse(_clean_expr(expression), mode="eval"))
    except Exception:
        #return an error if the expression cannot be understood or evaluated.
        return f"Could not understand the expression: {expression}"

    #launch the Windows Calculator application
    subprocess.Popen("calc.exe")
    time.sleep(2)

    #search for the Calculator window so that keyboard input can be directed to the correct application
    windows = gw.getWindowsWithTitle("Calculator")
    if windows:
        try:

            #brings the Calculator window to the foreground
            windows[0].activate()
        except Exception:

            #continue if the window cannot be activated
            pass

        #allow time for the window to become active
        time.sleep(0.5)

    #enter the cleaned mathematical expression using keyboard automation
    pyautogui.write(_clean_expr(expression), interval=0.15)

    #press Enter to execute the expression in Windows Calculator
    pyautogui.press("enter")

    #return the calculated result to the AI agent
    return f"Entered {expression} into Windows Calculator. The result is {result}."


#date and time
#register a tool that retrieves the computer's current date and time
@tool
def get_date_time() -> str:
    """Get the current date and time. Use this whenever the user asks
    for today's date, the current time, or the day of the week."""

    #retrieve the current local date and time from the computer
    now = datetime.datetime.now()

    #formats the date and time into a readable response
    return now.strftime("Today is %A, %d %B %Y. The time is %I:%M %p.")


#notepad
#Registera a tool that opens Windows Notepad and writes text supplied by the user
@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and write the given text into it.
    Use this when the user asks to open Notepad and write something.
    'text' is ONLY the content to write (for example 'Hello Students')."""
    print("[EXECUTING] Opening Notepad...")

    #launch the Windows Notepad application
    subprocess.Popen("notepad.exe")
    time.sleep(2)

    #Locate the Notepad window so that keyboard input can be sent to the application.
    windows = gw.getWindowsWithTitle("Notepad")
    if windows:
        try:

            #bring the Notepad window to the foreground
            windows[0].activate()
        except Exception:

            #continue if the window cannot be activated
            pass

        #allows time for Notepad to become active.
        time.sleep(0.5)

    #create a new Notepad document using the Ctrl + N shortcut
    pyautogui.hotkey("ctrl", "n")
    time.sleep(1)

    #type the text supplied by the user into Notepad
    pyautogui.write(text, interval=0.05)
    return f"Opened Notepad and wrote: {text}"


#file search
#register a tool that searches for files inside a specified directory and its subdirectories using a filename or file extension
@tool
def search_files(directory: str, query: str) -> str:
    """Search for files in a directory (and its sub-folders) by name or extension.
    'directory' is a folder path such as 'D:\\MSC AI'.
    'query' is an extension like 'pdf' or '.pdf', or part of a file name like 'report'."""
    print(f"[EXECUTING] Searching '{directory}' for '{query}'...")

    #check whether the directory provided by the user exists
    if not os.path.isdir(directory):
        return f"The directory does not exist: {directory}"

    #clean the search query by removing extra spaces, converting it to lowercase and removing leading wildcards
    q = query.strip().lower().lstrip("*")

    #Determines whether the query represents a file extension. Short alphanumeric queries are treated as extensions.
    is_extension = q.startswith(".") or (q.isalnum() and len(q) <= 5)

    #Adds a leading dot if the extension was supplied without one
    if is_extension and not q.startswith("."):
        q = "." + q

    #creates a list to store the paths of matching files
    matches = []

    #walks through the selected directory and all its subdirectories
    for root, _dirs, files in os.walk(directory):

        #checks each filename against the search query
        for name in files:

            #converts the filename to lowercase for case-insensitive matching
            lower = name.lower()

            #matches files by extension or by part of their filename
            if (is_extension and lower.endswith(q)) or (not is_extension and q in lower):
                
                #stores the complete path of the matching file
                matches.append(os.path.join(root, name))

                #stops collecting results after reaching 50 matches to keep the output manageable for the language model
                if len(matches) >= 50:  
                    break

        #stops searching additional folders when the result limit is reached
        if len(matches) >= 50:
            break
    #informs the user if no files match the supplied query
    if not matches:
        return f"No files matching '{query}' found in {directory}."

    #indicates when the results have been limited to the first 50 matches
    suffix = " (showing first 50)" if len(matches) >= 50 else ""

    #return the number of matching files and their complete paths
    return f"Found {len(matches)} file(s){suffix}:\n" + "\n".join(matches)


#file creation
@tool
#eegister a tool that creates a text file using a directory, filename and content supplied by the user
def create_text_file(directory: str, filename: str, content: str) -> str:
    """Create a text file with the given content.
    'directory' is the folder path (for example 'D:\\MSC AI'),
    'filename' is the file name (for example 'test.txt'),
    'content' is the text to write inside the file."""
    print(f"[EXECUTING] Creating file {filename} in {directory}...")
    try:

        # Create the destination directory if it does not already exist. The exist_ok option prevents an error if the directory already exists
        os.makedirs(directory, exist_ok=True)

        #combines the directory and filename to create the complete file path
        full_path = os.path.join(directory, filename)

        #Opens the file in write mode using UTF-8 encoding. If the file already exists, its previous content will be replaced
        with open(full_path, "w", encoding="utf-8") as f:

            #writes the supplied content into the new text file
            f.write(content)

            #returns a confirmation containing the created file path and content
        return f"Created file {full_path} with content: {content}"
    except Exception as e:
        #handles errors that occur during directory creation or file writing
        return f"Could not create the file: {e}"


#system information
#Register a tool that retrieves the computer's hardware and operating system information.
@tool
def get_system_info() -> str:
    """Get the computer's specifications: operating system, processor and memory.
    Use this when the user asks about their computer, PC or system specs."""
    
    #retrieve the computer's total physical RAM. Convert the value from bytes into gigabytes.
    ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    
    #collect and format the computers specifications into a readable response
    return (
        f"OS: {platform.system()} {platform.release()} (version {platform.version()})\n"
        f"Processor: {platform.processor()}\n"
        f"CPU cores: {psutil.cpu_count(logical=False)} physical, {psutil.cpu_count(logical=True)} logical\n"
        f"Memory: {ram_gb:.1f} GB RAM"
    )


#register tools
tools = [
    open_calculator,
    get_date_time,
    open_notepad,
    search_files,
    create_text_file,
    get_system_info,
]

#create a dictionary that maps each tool's name to its function. This allows the agent to locate and execute a selected tool
tool_map = {t.name: t for t in tools}

#Bind the registered tools to the language model. This allows the model to request tool execution when necessary
llm_with_tools = llm.bind_tools(tools)

#defines the instructions that guide the agent's behaviour and explain which tool should be selected for each request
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


#agent execution loop
#define the function responsible for managing the agents conversation. It allows the language model to request and execute tools
def run_agent(messages, max_steps=4):

    #limits the number of execution cycles to prevent an endless tool-calling loop
    for _ in range(max_steps):

        #sends the conversation history to the language model. The model decides whether to respond directly or request a tool
        response = llm_with_tools.invoke(messages)

        #add the models response to the conversation history
        messages.append(response)

        #return the models direct response if there is no tool requested
        if not response.tool_calls:
            return response.content

        #processes each tool requested by the language model
        for call in response.tool_calls:
            print(f"\n[TOOL SELECTED] {call['name']}")
            print(f"[TOOL ARGUMENTS] {call['args']}")
            try:
                #finds the requested tool and execute it with the supplied arguments
                result = tool_map[call["name"]].invoke(call["args"])
            except Exception as e:

                #captures errors that occur during tool selection or execution
                result = f"Tool error: {e}"
            print(f"[TOOL RESULT] {result}")

            #add the tool result to the conversation history.the tool call ID links the result to the model's original request
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    #returns a fallback response if the maximum number of execution steps is reached
    return "Sorry, I could not finish that request."

#run and test
if __name__ == "__main__":

    #starts the application only when this file is executed directly
    pyautogui.FAILSAFE = True  # move mouse to a screen corner to abort
    
    #initialises the conversation with the system instructions
    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    print("Multi-tool Agent ready. Type 'exit' to quit.")

    #keeps the agent running until the user chooses to exit
    while True:

        #reads the users request and remove unnecessary spaces
        user_input = input("\nYou: ").strip()

        #ends the application when the user enters an exit command
        if user_input.lower() in ("exit", "quit"):
            break

        #keeps history short so the 3B model doesn't get confused by old tool calls
        messages = [messages[0]] + messages[-6:]

        #adds the user's latest request to the conversation
        messages.append(HumanMessage(content=user_input))

        #sends the conversation to the agent for processing
        answer = run_agent(messages)
        print(f"\nAgent: {answer}")