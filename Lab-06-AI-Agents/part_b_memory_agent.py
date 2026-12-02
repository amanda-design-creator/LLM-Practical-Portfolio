# PART B - AI AGENT WITH SQLITE MEMORY

import ast
import datetime
import operator
import re
import sqlite3

from pathlib import Path
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)


#initialise language models
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0 #encourages more consistent and predictable responses
)


#SQLITE database initialisation
#defines the location of the SQLite database in the same folder as this file
DATABASE_PATH = Path(__file__).with_name("agent_memory.db")
def initialise_database():
    """Create the SQLite database and memory table."""
    #opens a connection to the database. if the database does not exist, SQLite creates it automatically
    with sqlite3.connect(DATABASE_PATH) as connection:
        cursor = connection.cursor()
        #creates the memories table if it does not already exist. Each record stores a category, information and the date it was saved
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        connection.commit()

#creates the database and its memory table when the program starts
initialise_database()

#stores user information in SQLITE
def save_user_information(user_message):
    """
    Identify and store a user's name when they introduce
    themselves.
    """

    #defines patterns that recognise common ways users introduce their names
    #regular expressions extract the name from the user's message
    patterns = [
        r"\bmy name is\s+([A-Za-z][A-Za-z\s'-]*)",
        r"\bI am called\s+([A-Za-z][A-Za-z\s'-]*)"
    ]

    #checks the users message against each supported introduction pattern
    for pattern in patterns:
        match = re.search(
            pattern,
            user_message,
            re.IGNORECASE
        )

        if match:
            #extracts the name captured by the matching pattern
            name = match.group(1).strip()

            #removes any sentence-ending punctuation or trailing comma content
            name = name.split(".")[0].split(",")[0].strip()

            #stops if no valid name was extracted
            if not name:
                return
            
            #formats the extracted information before saving it
            memory_content = f"The user's name is {name}."

            #connects to the database to check whether a name is already stored
            with sqlite3.connect(DATABASE_PATH) as connection:
                cursor = connection.cursor()
                
                #search for an existing record in the name category
                cursor.execute("""
                    SELECT id
                    FROM memories
                    WHERE category = ?
                """, ("name",))
                existing_record = cursor.fetchone()

                if existing_record:
                    #update the existing record instead of creating another name entry
                    cursor.execute("""
                        UPDATE memories
                        SET content = ?, created_at = ?
                        WHERE category = ?
                    """, (
                        memory_content,
                        datetime.datetime.now().isoformat(
                            timespec="seconds"
                        ),
                        "name"
                    ))

                else:
                    #inserts a new memory record if the user's name has not previously been stored
                    cursor.execute("""
                        INSERT INTO memories
                        (category, content, created_at)
                        VALUES (?, ?, ?)
                    """, (
                        "name",
                        memory_content,
                        datetime.datetime.now().isoformat(
                            timespec="seconds"
                        )
                    ))
                connection.commit()
            print(
                f"\n[MEMORY] Saved information: {memory_content}"
            )
            return

#safe mathematical expression evaluator
#defines the mathematical operations that the calculator is permitted to use. Only these approved operators can be evaluated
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
    """Safely evaluate supported mathematical expressions."""
    
    #evaluates the main component of the mathematical expression
    if isinstance(node, ast.Expression):
        return evaluate_expression(node.body)
    
    #allows numeric values such as integers and decimal numbers
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(
            node.value, bool
        ):
            return node.value
        raise ValueError("Only numeric values are allowed.")
    
    #handle calculations involving two values
    elif isinstance(node, ast.BinOp):
        operator_type = type(node.op)
        
        #check whether the requested operation is in the approved list
        if operator_type not in ALLOWED_OPERATORS:
            raise ValueError("Unsupported mathematical operator.")
        
        #evaluates both sides of the expression before applying the operator
        left = evaluate_expression(node.left)
        right = evaluate_expression(node.right)
        return ALLOWED_OPERATORS[operator_type](left, right)
    
    #handles unary operations, such as negative numbers
    elif isinstance(node, ast.UnaryOp):
        operator_type = type(node.op)

        if operator_type not in ALLOWED_OPERATORS:
            raise ValueError("Unsupported unary operator.")
        operand = evaluate_expression(node.operand)
        return ALLOWED_OPERATORS[operator_type](operand)
    else:
        #reject expressions containing unsupported elements or operations
        raise ValueError("Invalid mathematical expression.")

#calculator tool
@tool
#registers the calculator as a tool that the AI agent can call whenever the user requests a mathematical calculation
def calculator(expression: str) -> str:
    """
    Perform mathematical calculations.
    Args:
        expression: Mathematical expression to calculate.
    """

    try:
        #converts common mathematical symbols into Python operators so that expressions can be processed consistently
        expression = (
            expression
            .replace("×", "*")
            .replace("÷", "/")
            .replace("^", "**")
        )

        #parse the expression into an Abstract Syntax Tree (AST). This allows the expression to be inspected before evaluation
        parsed_expression = ast.parse(
            expression,
            mode="eval"
        )

        #evaluates the expression using only the approved operations
        result = evaluate_expression(parsed_expression)
        return f"Calculation result: {result}"
    
    except Exception as error:
        #returns an error message if the expression is invalid or the calculation cannot be completed
        return f"Calculation error: {error}"

#memory search tool
#registers a tool that allows the agent to retrieve information previously stored in the SQLite database
@tool
def search_memory(query: str) -> str:
    """
    Search the SQLite database for previously stored user
    information.
    Args:
        query: Information to search for in memory.
    """
    try:

        #convert the search query to lowercase and remove extra spaces to make text matching more consistent
        search_query = query.lower().strip()
        if not search_query:
            return "Please provide something to search for."

        #connect to the SQLite database to retrieve matching records
        with sqlite3.connect(DATABASE_PATH) as connection:
            cursor = connection.cursor()

            #standardise identity-related questions so they search specifically for information stored in the name category
            if any(term in search_query for term in [
                "name",
                "who am i",
                "user identity"
            ]):
                search_query = "name"

            #searches both the category and content columns.The query returns up to ten matching records, with the most recently inserted records appearing first
            cursor.execute("""
                SELECT category, content, created_at
                FROM memories
                WHERE LOWER(category) LIKE ?
                   OR LOWER(content) LIKE ?
                ORDER BY id DESC
                LIMIT 10
            """, (
                f"%{search_query}%",
                f"%{search_query}%"
            ))

            #retrieves all matching records from the database
            results = cursor.fetchall()

        #informs the user if no matching information is available
        if not results:
            return "No matching information was found in memory."

        #formats each retrieved memory with its category, stored information and date of creation
        memory_results = []
        for category, content, created_at in results:
            memory_results.append(
                f"Category: {category}\n"
                f"Information: {content}\n"
                f"Saved: {created_at}"
            )

        #combines all matching records into a readable response
        return "\n\n".join(memory_results)
    except Exception as error:

        #handles database errors and return an informative message
        return f"Memory search error: {error}"

#register agent tools
#collects the tools available to the AI agent.The agent can perform calculations and retrieve stored information
tools = [
    calculator,
    search_memory
]

#creates a dictionary that maps each tool's name to its function. This makes it easier to identify and execute a requested tool
tool_map = {
    selected_tool.name: selected_tool
    for selected_tool in tools
}

#binds the registered tools to the language model so it can request their execution when necessary
llm_with_tools = llm.bind_tools(tools)

#agent system prompt
#defines instructions that guide the agent's behaviour and explain when each available tool should be used
SYSTEM_PROMPT = """
You are an intelligent AI assistant with access to persistent
SQLite memory and a calculator.

You have access to exactly two tools:

1. calculator:
   Use this tool whenever a user requests a mathematical
   calculation.

2. search_memory:
   Use this tool whenever a user asks about previously
   provided personal information, such as their name.

IMPORTANT RULES:

- Always use search_memory when the user asks what their name
  is or asks about information they previously provided.
- Do not invent information that is not stored in memory.
- If memory search returns no matching information, clearly
  explain that the information is not available.
- Use the calculator tool for mathematical calculations.
- Respond naturally and clearly.
- Do not claim that information is remembered unless it has
  been retrieved from memory.
"""

#agent execution loop
#this function processes the conversation, allow the model to request tools and return the final response to the user
def run_agent(conversation, max_steps=5):
    """Execute the agent and process its tool calls."""

    #limits the number of execution cycles to prevent an endless loop
    for step in range(max_steps):

        #sends the current conversation history to the language model
        response = llm_with_tools.invoke(conversation)

        #stores the model's response to maintain the conversation context
        conversation.append(response)

        #if the model does not request a tool, return its direct response
        if not response.tool_calls:
            return response.content
        
        #process each tool requested by the language model
        for tool_call in response.tool_calls:

            #extracts the requested tool's name, input arguments and unique ID
            tool_name = tool_call["name"]
            tool_arguments = tool_call["args"]
            tool_id = tool_call["id"]
            print(f"\n[TOOL SELECTED] {tool_name}")
            print(f"[TOOL ARGUMENTS] {tool_arguments}")
            
            #checks whether the requested tool is registered and execute it
            if tool_name in tool_map:
                tool_result = tool_map[tool_name].invoke(
                    tool_arguments
                )
            else:

                #returns an error if the model requests an unavailable tool
                tool_result = "Error: Unknown tool requested."
            print(f"[TOOL RESULT] {tool_result}")

            #adds the result to the conversation history.
            #the tool call ID links the result to the model's original request
            conversation.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_id
                )
            )
    return "Maximum agent execution steps reached."

#main coonversation interface
#this function defines the main function that allows users to interact with the agent through the terminal
def main():
    print("\n" + "=" * 55)
    print("          AI AGENT WITH SQLITE MEMORY")
    print("=" * 55)
    print("\nAvailable tools:")
    print("- Calculator")
    print("- Memory Search")
    print("\nType 'exit' to end the conversation.")
    print("=" * 55)

    #initialises the conversation with the system instruction
    conversation = [
        SystemMessage(content=SYSTEM_PROMPT)
    ]

    #keeps the application running until the user chooses to exit.
    while True:
        try:
            #reads the users message and remove unnecessary spaces
            user_input = input("\nYou: ").strip()
            
            #ignores empty messages and wait for another input
            if not user_input:
                continue

            #ends the conversation when the user enters an exit command
            if user_input.lower() in ["exit", "quit", "bye"]:
                print("\nAgent: Goodbye!")
                break

            #checks whether the user has introduced their name and save it to the SQLite database if a supported pattern matches
            save_user_information(user_input)
            conversation.append(
                HumanMessage(content=user_input)
            )

            #process the conversation using the AI agent
            response = run_agent(conversation)

            #displays the agent's response in the terminal
            print(f"\nAgent: {response}")
        except KeyboardInterrupt:

            #allows the user to stop the application using the keyboard
            print("\n\nAgent: Conversation interrupted.")
            break
        except Exception as error:

            #displays unexpected errors without immediately terminating the program
            print(f"\n[ERROR] {error}")

#start the application
#starts the application when this Python file is executed directly
if __name__ == "__main__":
    main()