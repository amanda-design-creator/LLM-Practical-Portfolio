# PART C - AI AGENT WITH RAG, MEMORY AND CALCULATOR

import ast
import operator
import sqlite3
import sys
from pathlib import Path

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
)


#project path
BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "agent_memory.db"
LAB5_DIR = BASE_DIR.parent / "Lab-05-RAG-Pipeline"

if not LAB5_DIR.exists():
    raise FileNotFoundError(f"Lab 5 folder not found: {LAB5_DIR}")

if str(LAB5_DIR) not in sys.path:
    sys.path.insert(0, str(LAB5_DIR))

from rag_pipeline_lab06 import ask_university


#initialise language model
llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0,
    num_ctx=1024,
    num_predict=256,
)


#safe calculator implementation
ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}
def evaluate_expression(node):
    """Safely evaluate a mathematical expression using an AST."""

    if isinstance(node, ast.Expression):
        return evaluate_expression(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(
            node.value, bool
        ):
            return node.value
        raise ValueError("Only numeric values are allowed.")

    if isinstance(node, ast.BinOp):
        operator_type = type(node.op)
        if operator_type not in ALLOWED_OPERATORS:
            raise ValueError("Unsupported mathematical operator.")

        left = evaluate_expression(node.left)
        right = evaluate_expression(node.right)
        return ALLOWED_OPERATORS[operator_type](left, right)

    if isinstance(node, ast.UnaryOp):
        operator_type = type(node.op)
        if operator_type not in ALLOWED_OPERATORS:
            raise ValueError("Unsupported unary operator.")

        operand = evaluate_expression(node.operand)
        return ALLOWED_OPERATORS[operator_type](operand)

    raise ValueError("Invalid mathematical expression.")


#calculator tool
@tool
def calculator(expression: str) -> str:
    """Perform mathematical calculations using a safe expression evaluator.

    Args:
        expression: Mathematical expression to calculate.
    """
    try:
        expression = (
            expression.replace("×", "*")
            .replace("÷", "/")
            .replace("^", "**")
        )
        parsed_expression = ast.parse(expression, mode="eval")
        result = evaluate_expression(parsed_expression)
        return f"Calculation result: {result}"
    except Exception as error:
        return f"Calculation error: {error}"


#memory search tool
@tool
def search_memory(query: str) -> str:
    """Search the existing SQLite database for previously stored user information.

    Args:
        query: Information to search for in memory.
    """
    try:
        search_query = query.lower().strip()

        if not search_query:
            return "Please provide something to search for."

        if not DATABASE_PATH.exists():
            return "The memory database does not exist."

        with sqlite3.connect(DATABASE_PATH) as connection:
            cursor = connection.cursor()

            if any(
                term in search_query
                for term in ["name", "who am i", "user identity"]
            ):
                search_query = "name"

            cursor.execute(
                """
                SELECT category, content, created_at
                FROM memories
                WHERE LOWER(category) LIKE ?
                   OR LOWER(content) LIKE ?
                ORDER BY id DESC
                LIMIT 10
                """,
                (f"%{search_query}%", f"%{search_query}%"),
            )
            results = cursor.fetchall()

        if not results:
            return "No matching information was found in memory."

        return "\n\n".join(
            f"Category: {category}\n"
            f"Information: {content}\n"
            f"Saved: {created_at}"
            for category, content, created_at in results
        )

    except Exception as error:
        return f"Memory search error: {error}"


#RAG search tool
@tool
def search_university_knowledge(question: str) -> str:
    """Search the university knowledge base using the existing Lab 5 RAG pipeline.

    Args:
        question: Question about indexed university documents.
    """
    try:
        result = ask_university(question)
        answer = result.get("answer", "No answer was returned.")
        sources = result.get("sources", [])

        if sources:
            source_details = "\n".join(
                f"- Document: {source.get('document', 'Unknown')}, "
                f"Page: {source.get('page', 'Unknown')}"
                for source in sources
            )
        else:
            source_details = "No relevant sources were returned."

        return (
            f"University Knowledge Base Answer:\n"
            f"{answer}\n\n"
            f"Sources:\n{source_details}"
        )

    except Exception as error:
        return f"RAG search error: {error}"


#register agents tool
tools = [
    calculator,
    search_memory,
    search_university_knowledge,
]
tool_map = {selected_tool.name: selected_tool for selected_tool in tools}
llm_with_tools = llm.bind_tools(tools)


#agent system prompt
SYSTEM_PROMPT = """
You are a university AI assistant with access to exactly three tools.

TOOL SELECTION RULES:

1. CALCULATOR
Use calculator whenever the user asks you to perform a mathematical
calculation. Pass only the mathematical expression to the tool.

2. MEMORY SEARCH
Use search_memory whenever the user asks about information previously
stored about the user, including their name or personal information.
Never invent personal information or answer memory questions without
first searching memory.

3. UNIVERSITY KNOWLEDGE SEARCH
Use search_university_knowledge whenever the user asks about university
documents, academic material, lecture notes, books or information in
the university knowledge base.

IMPORTANT RULES:
- Use the appropriate tool before answering.
- Never invent information from memory or university documents.
- If a tool finds no information, clearly say so.
- Include document names and page numbers when available.
- Respond naturally and clearly.
"""


#agent execution
MEMORY_KEYWORDS = [
    "what is my name",
    "who am i",
    "what do you remember about me",
    "my name",
    "my personal information",
]

RAG_KEYWORDS = [
    "hands-on large language models",
    "university documents",
    "university knowledge",
    "lecture notes",
    "according to the document",
    "according to the book",
    "in the document",
    "in the book",
    "from the pdf",
    "indexed documents",
    "knowledge base",
    "university material",
]


def run_agent(conversation, max_steps=5):
    """
    Run the agent with either a plain question string or a list
    of LangChain message objects.
    """

    if isinstance(conversation, str):
        conversation = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=conversation),
        ]

    if not isinstance(conversation, list) or not conversation:
        raise ValueError(
            "conversation must be a non-empty string or list of messages."
        )

    if not isinstance(conversation[0], SystemMessage):
        conversation.insert(0, SystemMessage(content=SYSTEM_PROMPT))

    latest_content = conversation[-1].content
    if not isinstance(latest_content, str):
        latest_content = str(latest_content)

    latest_message = latest_content.lower().strip()
    if not latest_message:
        return "Please enter a question."

    if any(keyword in latest_message for keyword in MEMORY_KEYWORDS):
        print("\n[TOOL SELECTED] search_memory")
        print("[TOOL ARGUMENTS]", {"query": latest_content})

        tool_result = search_memory.invoke({"query": latest_content})
        print("[TOOL RESULT]")
        print(tool_result)

        conversation.append(AIMessage(content=str(tool_result)))
        return tool_result

    if any(keyword in latest_message for keyword in RAG_KEYWORDS):
        print("\n[TOOL SELECTED] search_university_knowledge")
        print("[TOOL ARGUMENTS]", {"question": latest_content})

        tool_result = search_university_knowledge.invoke(
            {"question": latest_content}
        )
        print("[TOOL RESULT]")
        print(tool_result)

        conversation.append(AIMessage(content=str(tool_result)))
        return tool_result

    for _ in range(max_steps):
        response = llm_with_tools.invoke(conversation)
        conversation.append(response)

        if not response.tool_calls:
            return response.content

        for tool_call in response.tool_calls:
            tool_name = tool_call.get("name")
            tool_arguments = tool_call.get("args", {})
            tool_id = tool_call.get("id")

            print(f"\n[TOOL SELECTED] {tool_name}")
            print(f"[TOOL ARGUMENTS] {tool_arguments}")

            if tool_name in tool_map:
                try:
                    tool_result = tool_map[tool_name].invoke(tool_arguments)
                except Exception as error:
                    tool_result = f"Tool execution error: {error}"
            else:
                tool_result = f"Error: Unknown tool requested: {tool_name}"

            print(f"[TOOL RESULT]\n{tool_result}")

            if tool_id:
                conversation.append(
                    ToolMessage(
                        content=str(tool_result),
                        tool_call_id=tool_id,
                    )
                )
            else:
                conversation.append(
                    HumanMessage(
                        content=f"Tool result from {tool_name}: {tool_result}"
                    )
                )
    return "Maximum agent execution steps reached."


#main conversation interface
def main():
    print("\n" + "=" * 60)
    print("       UNIVERSITY AI AGENT - PART C")
    print("=" * 60)

    print("\nAvailable tools:")
    print("- Calculator")
    print("- Memory Search")
    print("- University Knowledge Search (RAG)")
    print("\nType 'exit' to end the conversation.")
    print("=" * 60)

    conversation = [SystemMessage(content=SYSTEM_PROMPT)]

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ["exit", "quit", "bye"]:
                print("\nAgent: Goodbye!")
                break

            conversation.append(HumanMessage(content=user_input))
            response = run_agent(conversation)
            print(f"\nAgent: {response}")

        except KeyboardInterrupt:
            print("\n\nAgent: Conversation interrupted.")
            break

        except Exception as error:
            print(f"\n[ERROR] {error}")


#start application
if __name__ == "__main__":
    main()
