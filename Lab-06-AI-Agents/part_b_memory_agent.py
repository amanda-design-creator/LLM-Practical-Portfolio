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
    temperature=0
)


#SQLITE database initialisation
DATABASE_PATH = Path(__file__).with_name("agent_memory.db")
def initialise_database():
    """Create the SQLite database and memory table."""
    with sqlite3.connect(DATABASE_PATH) as connection:
        cursor = connection.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        connection.commit()
initialise_database()

#store user information in SQLITE
def save_user_information(user_message):
    """
    Identify and store a user's name when they introduce
    themselves.
    """
    patterns = [
        r"\bmy name is\s+([A-Za-z][A-Za-z\s'-]*)",
        r"\bI am called\s+([A-Za-z][A-Za-z\s'-]*)"
    ]

    for pattern in patterns:
        match = re.search(
            pattern,
            user_message,
            re.IGNORECASE
        )

        if match:
            name = match.group(1).strip()
            name = name.split(".")[0].split(",")[0].strip()
            if not name:
                return
            memory_content = f"The user's name is {name}."
            with sqlite3.connect(DATABASE_PATH) as connection:
                cursor = connection.cursor()
                cursor.execute("""
                    SELECT id
                    FROM memories
                    WHERE category = ?
                """, ("name",))
                existing_record = cursor.fetchone()

                if existing_record:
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
    if isinstance(node, ast.Expression):
        return evaluate_expression(node.body)
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(
            node.value, bool
        ):
            return node.value
        raise ValueError("Only numeric values are allowed.")
    elif isinstance(node, ast.BinOp):
        operator_type = type(node.op)
        if operator_type not in ALLOWED_OPERATORS:
            raise ValueError("Unsupported mathematical operator.")
        left = evaluate_expression(node.left)
        right = evaluate_expression(node.right)
        return ALLOWED_OPERATORS[operator_type](left, right)
    elif isinstance(node, ast.UnaryOp):
        operator_type = type(node.op)
        if operator_type not in ALLOWED_OPERATORS:
            raise ValueError("Unsupported unary operator.")
        operand = evaluate_expression(node.operand)
        return ALLOWED_OPERATORS[operator_type](operand)
    else:
        raise ValueError("Invalid mathematical expression.")

#calculator tool
@tool
def calculator(expression: str) -> str:
    """
    Perform mathematical calculations.
    Args:
        expression: Mathematical expression to calculate.
    """

    try:
        expression = (
            expression
            .replace("×", "*")
            .replace("÷", "/")
            .replace("^", "**")
        )
        parsed_expression = ast.parse(
            expression,
            mode="eval"
        )
        result = evaluate_expression(parsed_expression)
        return f"Calculation result: {result}"
    except Exception as error:
        return f"Calculation error: {error}"

#memory search tool
@tool
def search_memory(query: str) -> str:
    """
    Search the SQLite database for previously stored user
    information.
    Args:
        query: Information to search for in memory.
    """
    try:
        search_query = query.lower().strip()
        if not search_query:
            return "Please provide something to search for."
        with sqlite3.connect(DATABASE_PATH) as connection:
            cursor = connection.cursor()
            
            if any(term in search_query for term in [
                "name",
                "who am i",
                "user identity"
            ]):
                search_query = "name"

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

            results = cursor.fetchall()

        if not results:
            return "No matching information was found in memory."

        memory_results = []
        for category, content, created_at in results:
            memory_results.append(
                f"Category: {category}\n"
                f"Information: {content}\n"
                f"Saved: {created_at}"
            )
        return "\n\n".join(memory_results)
    except Exception as error:
        return f"Memory search error: {error}"

#register agent tools
tools = [
    calculator,
    search_memory
]

tool_map = {
    selected_tool.name: selected_tool
    for selected_tool in tools
}
llm_with_tools = llm.bind_tools(tools)

#agent system prompt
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
def run_agent(conversation, max_steps=5):
    """Execute the agent and process its tool calls."""
    for step in range(max_steps):
        response = llm_with_tools.invoke(conversation)
        conversation.append(response)
        if not response.tool_calls:
            return response.content
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_arguments = tool_call["args"]
            tool_id = tool_call["id"]
            print(f"\n[TOOL SELECTED] {tool_name}")
            print(f"[TOOL ARGUMENTS] {tool_arguments}")
            if tool_name in tool_map:
                tool_result = tool_map[tool_name].invoke(
                    tool_arguments
                )
            else:
                tool_result = "Error: Unknown tool requested."
            print(f"[TOOL RESULT] {tool_result}")
            conversation.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_id
                )
            )
    return "Maximum agent execution steps reached."

#main coonversation interface
def main():
    print("\n" + "=" * 55)
    print("          AI AGENT WITH SQLITE MEMORY")
    print("=" * 55)
    print("\nAvailable tools:")
    print("- Calculator")
    print("- Memory Search")
    print("\nType 'exit' to end the conversation.")
    print("=" * 55)

    conversation = [
        SystemMessage(content=SYSTEM_PROMPT)
    ]
    while True:
        try:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit", "bye"]:
                print("\nAgent: Goodbye!")
                break
            save_user_information(user_input)
            conversation.append(
                HumanMessage(content=user_input)
            )
            response = run_agent(conversation)
            print(f"\nAgent: {response}")
        except KeyboardInterrupt:
            print("\n\nAgent: Conversation interrupted.")
            break
        except Exception as error:
            print(f"\n[ERROR] {error}")

#start the application
if __name__ == "__main__":
    main()