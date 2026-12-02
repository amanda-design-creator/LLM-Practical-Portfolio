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

#identifys the folder containing this python file
BASE_DIR = Path(__file__).resolve().parent

#defines the locations of the SQLite database that is used to store agent memory
DATABASE_PATH = BASE_DIR / "agent_memory.db"

#locate the lab 5 folder which contains the existing RAG pipeline
LAB5_DIR = BASE_DIR.parent / "Lab-05-RAG-Pipeline"

#this will stop the execution if the lab 5 folder is not found
if not LAB5_DIR.exists():
    raise FileNotFoundError(f"Lab 5 folder not found: {LAB5_DIR}")

#adds the lab 5 folder to the pythons module search path so that its RAG pipeline can be imported
if str(LAB5_DIR) not in sys.path:
    sys.path.insert(0, str(LAB5_DIR))

#imports the function that searches the university knowledge base using the RAG pipeline developed in lab 5
from rag_pipeline_lab06 import ask_university


#initialise language model
#the context and prediction limits help control resource usage when running the model locally
llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0,
    num_ctx=1024,
    num_predict=256,
)


#safe calculator implementation
#defines the mathematical operations that the calculator is allowed to perform
#using this list will prevent unsupported operations from being evaluated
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

    #handles the complete expression by evaluation its main components
    if isinstance(node, ast.Expression):
        return evaluate_expression(node.body)

    #allows numeric values such as intergers and decimal numbers
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(
            node.value, bool
        ):
            return node.value
        raise ValueError("Only numeric values are allowed.")

    #handles the calculations involving 2 values
    if isinstance(node, ast.BinOp):
        operator_type = type(node.op)

        #checks whether the requested operator is in the approved list
        if operator_type not in ALLOWED_OPERATORS:
            raise ValueError("Unsupported mathematical operator.")

        #evaluate the left and right sides before performing the operation.
        left = evaluate_expression(node.left)
        right = evaluate_expression(node.right)
        return ALLOWED_OPERATORS[operator_type](left, right)

    #handles the unary operations (negative numbers)
    if isinstance(node, ast.UnaryOp):
        operator_type = type(node.op)
        if operator_type not in ALLOWED_OPERATORS:
            raise ValueError("Unsupported unary operator.")

        operand = evaluate_expression(node.operand)
        return ALLOWED_OPERATORS[operator_type](operand)

    #rejects the expressions containing unsupported elements or operations
    raise ValueError("Invalid mathematical expression.")


#calculator tool
#this function registers the calculator as a tool so the agent can call it whenever the user requests a mathematical calculation
@tool
def calculator(expression: str) -> str:
    """Perform mathematical calculations using a safe expression evaluator.

    Args:
        expression: Mathematical expression to calculate.
    """
    try:
        #converts common mathematical symbols into Python operators before processing the expression
        expression = (
            expression.replace("×", "*")
            .replace("÷", "/")
            .replace("^", "**")
        )

        #parse the expression into an Abstract Syntax Tree (AST)
        #this allows the calculatoe to inspect the expression safely instead of executing arbitary python code
        parsed_expression = ast.parse(expression, mode="eval")

        #evaluates the parsed expression using the approved operations
        result = evaluate_expression(parsed_expression)
        return f"Calculation result: {result}"
    except Exception as error:

        #returns an error message if the expression is invalid or the calculation cannot be completed
        return f"Calculation error: {error}"


#memory search tool
#this function registers a tool that searches the SQLite database for previously stored information in the agents memory
@tool
def search_memory(query: str) -> str:
    """Search the existing SQLite database for previously stored user information.

    Args:
        query: Information to search for in memory.
    """
    try:
        #converts the search query to lowercase and remove extra spaces to make matching more consistent
        search_query = query.lower().strip()

        if not search_query:
            return "Please provide something to search for."

        #checks whether the memory database exists before attempting to access it
        if not DATABASE_PATH.exists():
            return "The memory database does not exist."

        #opens a connection the SQLite databse
        #the cotext manager automatically closes the connection afterwards
        with sqlite3.connect(DATABASE_PATH) as connection:
            cursor = connection.cursor()

            #standardise common identity-related questions so that they can search for information stored under the name category
            if any(
                term in search_query
                for term in ["name", "who am i", "user identity"]
            ):
                search_query = "name"

            #search the memory table for matching categories or content
            #the query returns the 10 most recently stored matching records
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

        #informs the user when the database contains no matching information.
        if not results:
            return "No matching information was found in memory."

        #formats the matching records so the agent can present the category, stored information and date it was saved
        return "\n\n".join(
            f"Category: {category}\n"
            f"Information: {content}\n"
            f"Saved: {created_at}"
            for category, content, created_at in results
        )

    except Exception as error:
        #handles the  database or search errors without crashing the agent
        return f"Memory search error: {error}"


#RAG search tool
#this function registers a tool tht connects the agent to the existing Lab 5 RAG pipeline.
#it allows the agent to answer questions using indexed university documents
@tool
def search_university_knowledge(question: str) -> str:
    """Search the university knowledge base using the existing Lab 5 RAG pipeline.

    Args:
        question: Question about indexed university documents.
    """
    try:
        #sends the user's question to the RAG pipeline for retrieval and anser generation
        result = ask_university(question)

        #extracts the generated answer and its supporting source information
        answer = result.get("answer", "No answer was returned.")
        sources = result.get("sources", [])

        #prepares document names and page numbers when sources are available
        if sources:
            source_details = "\n".join(
                f"- Document: {source.get('document', 'Unknown')}, "
                f"Page: {source.get('page', 'Unknown')}"
                for source in sources
            )
        else:
            source_details = "No relevant sources were returned."

        #returns the generated answer together with its source details
        return (
            f"University Knowledge Base Answer:\n"
            f"{answer}\n\n"
            f"Sources:\n{source_details}"
        )

    except Exception as error:
        #reports errors from the RAG pipeline or document search process
        return f"RAG search error: {error}"


#register agents tool
#collects all three tools that the agent can use: mathematical calculations, memory searches and university document searches
tools = [
    calculator,
    search_memory,
    search_university_knowledge,
]

#creates a dictionary linking each tool's name to its function
#this allows the agent to find and execute a tool when requested
tool_map = {selected_tool.name: selected_tool for selected_tool in tools}

#binds the registered tools to the language model so it can request their execution when needed
llm_with_tools = llm.bind_tools(tools)


#agent system prompt
#defines instructions that guide the agent's behaviour and explain which tool should be used for different types of questions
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
#defines keywords that help identify questions about previously stored information
#these are used to direct certain memory-related questions to the memory tool
MEMORY_KEYWORDS = [
    "what is my name",
    "who am i",
    "what do you remember about me",
    "my name",
    "my personal information",
]

#defines keywords that help identify questions requiring information from the university documents indexed in the RAG knowledge base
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

    #if the input is a plain string, convert it into a conversation containing the system instructions and the user's question
    if isinstance(conversation, str):
        conversation = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=conversation),
        ]

    #validates the conversation input to ensure it is usable by the agent
    if not isinstance(conversation, list) or not conversation:
        raise ValueError(
            "conversation must be a non-empty string or list of messages."
        )
    
    #adds the system instructions if they are not already present
    if not isinstance(conversation[0], SystemMessage):
        conversation.insert(0, SystemMessage(content=SYSTEM_PROMPT))

    #extracts the latest message so the agent can identify what type of request the user has made
    latest_content = conversation[-1].content
    if not isinstance(latest_content, str):
        latest_content = str(latest_content)

    latest_message = latest_content.lower().strip()

    #returns a prompt if the user submits an empty message
    if not latest_message:
        return "Please enter a question."

    #checks whether the latest question contains memory-related keywords.
    #matching questions are sent directly to the memory search tool
    if any(keyword in latest_message for keyword in MEMORY_KEYWORDS):
        print("\n[TOOL SELECTED] search_memory")
        print("[TOOL ARGUMENTS]", {"query": latest_content})

        #executes the memory search using the user's original question
        tool_result = search_memory.invoke({"query": latest_content})
        print("[TOOL RESULT]")
        print(tool_result)

        #add the tool result to the conversation history and return it as the response
        conversation.append(AIMessage(content=str(tool_result)))
        return tool_result

    #checks whether the question relates to university documents or study material
    #matching questions are routed directly to the RAG search tool
    if any(keyword in latest_message for keyword in RAG_KEYWORDS):
        print("\n[TOOL SELECTED] search_university_knowledge")
        print("[TOOL ARGUMENTS]", {"question": latest_content})

        #executes the RAG search using the user's question
        tool_result = search_university_knowledge.invoke(
            {"question": latest_content}
        )
        print("[TOOL RESULT]")
        print(tool_result)

        #stores the retrieved answer in the conversation history
        conversation.append(AIMessage(content=str(tool_result)))
        return tool_result

    #for other questions, allows the language model to decide whether one of the registered tools is required.
    #the maximum number of steps prevents an endless execution loop
    for _ in range(max_steps):

        #sends the conversation to the language model for processing
        response = llm_with_tools.invoke(conversation)

        #saves the model's response so that the conversation context is maintained
        conversation.append(response)

        #if the model does not request a tool, return its direct response
        if not response.tool_calls:
            return response.content

        #processes each tool requested by the language model
        for tool_call in response.tool_calls:

            #extracts the tool name, arguments and unique tool call ID
            tool_name = tool_call.get("name")
            tool_arguments = tool_call.get("args", {})
            tool_id = tool_call.get("id")

            print(f"\n[TOOL SELECTED] {tool_name}")
            print(f"[TOOL ARGUMENTS] {tool_arguments}")

            #checks whether the requested tool is registered in the tool map
            if tool_name in tool_map:
                try:
                    #executes the selected tool with the arguments provided by the model
                    tool_result = tool_map[tool_name].invoke(tool_arguments)
                except Exception as error:
                    #captures errors that occur while executing the selected tool
                    tool_result = f"Tool execution error: {error}"
            else:
                #return an error if the model requests an unavailable tool
                tool_result = f"Error: Unknown tool requested: {tool_name}"

            print(f"[TOOL RESULT]\n{tool_result}")

            #adds the tool result to the conversation
            #ToolMessage links the result to the original tool call using its ID
            if tool_id:
                conversation.append(
                    ToolMessage(
                        content=str(tool_result),
                        tool_call_id=tool_id,
                    )
                )
            else:
                #uses a HumanMessage as a fallback when no tool call ID is available
                conversation.append(
                    HumanMessage(
                        content=f"Tool result from {tool_name}: {tool_result}"
                    )
                )
    #returns a fallback response if the agent reaches the maximum number of steps
    return "Maximum agent execution steps reached."


#main conversation interface
#this define the main function that provides the terminal-based interface for interacting with the university AI agent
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

    #initialises the conversation with the system instructions
    conversation = [SystemMessage(content=SYSTEM_PROMPT)]

    while True:
        try:
            #read the user's input and remove unnecessary spaces
            user_input = input("\nYou: ").strip()

            #ignores empty messages and wait for another question
            if not user_input:
                continue

            #ends the conversation when the user enters an exit command
            if user_input.lower() in ["exit", "quit", "bye"]:
                print("\nAgent: Goodbye!")
                break

            #adds the new question to the conversation history
            conversation.append(HumanMessage(content=user_input))
            
            #processes the conversation using the AI agent
            response = run_agent(conversation)
            print(f"\nAgent: {response}")

        except KeyboardInterrupt:
            #allows the user to stop the application using the keyboard
            print("\n\nAgent: Conversation interrupted.")
            break

        except Exception as error:
            #displays unexpected errors without immediately terminating the program
            print(f"\n[ERROR] {error}")


#start application
#this function starts the application when this Python file is executed directly
if __name__ == "__main__":
    main()
