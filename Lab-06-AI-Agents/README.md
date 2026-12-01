# Lab 06 – Building a Tool-Using AI Agent with Ollama

This laboratory focuses on developing AI agents capable of interacting with external tools to perform tasks beyond generating text-based responses. The practical work progresses through four parts, introducing tool usage, persistent memory, Retrieval-Augmented Generation (RAG), and external API integration.

---

# Part A – Building an AI Agent with Multiple Tools

## 1. Laboratory Session

This laboratory session focused on building an AI agent that can use external tools to perform different tasks. Instead of only generating text-based responses, the agent can identify the user's request, select a suitable tool and execute it to obtain the required result.

I started by creating a basic calculator agent using Ollama and LangChain. I then extended it by adding five additional tools to allow the agent to perform different tasks on the computer.

## 2. Objective

The main objective of this task was to understand how an AI agent can interact with external tools and use them to complete tasks.

The specific objectives were:

- Set up and use the Llama 3.2 model through Ollama.
- Connect the language model with LangChain.
- Create Python functions and register them as agent tools.
- Implement an agent execution loop to handle tool calls.
- Allow the agent to perform calculations and other computer-related tasks.
- Test the agent using different user requests.

## 3. Tasks and Implementation

**Task 1 – Set Up the Language Model**

I first checked that the Llama 3.2 (3B) model was available through Ollama and installed the required Python libraries.

I then imported the necessary modules and initialised the language model using `ChatOllama`, with the temperature set to 0.

**Task 2 – Create the Calculator Tool**

I created a calculator tool that accepts mathematical expressions and evaluates them using Python.

To make the calculation process safer, I used Python's AST module to parse expressions and allow only supported mathematical operations, such as addition, subtraction, multiplication, division and exponentiation.

**Task 3 – Add Additional Tools**

After testing the calculator, I extended the agent by creating five additional tools:

- **Date and Time Tool:** Retrieves the current date and time.
- **Notepad Tool:** Opens Windows Notepad and writes the text provided by the user.
- **File Search Tool:** Searches a selected directory for files based on their names or extensions.
- **File Creation Tool:** Creates a text file with the content provided by the user.
- **System Information Tool:** Retrieves information about the operating system, processor and available memory.

**Task 4 – Register the Tools**

I registered all six tools with the language model using LangChain's `bind_tools()` method. This allows the model to identify which tool is suitable for a particular user request.

**Task 5 – Implement the Agent Execution Loop**

I implemented an agent execution loop to manage the interaction between the language model and the tools.

When a user enters a request, the model decides whether a tool is required. If a tool is selected, the agent executes it, receives the result and passes that result back to the model. The model then generates a response for the user.

**Task 6 – Create the Conversation Interface**

Finally, I created a simple terminal-based conversation interface where users can enter requests and interact with the agent. The conversation continues until the user enters `exit`.

## 4. Results and Evidence

I tested the agent using different requests to check whether it could select and execute the correct tools.

| Test | User Input / Action | Result |
|---|---|---|
| Calculator | Calculate 25 multiplied by 4. | Successfully returned 100 and displayed the calculation in Windows Calculator. |
| Date and Time | Retrieve the current date and time. | Successfully displayed the current date and time. |
| Notepad | Open Notepad and write Hello Students. | Successfully opened Notepad and entered the requested text. |
| File Search | Find PDF files in a selected directory. | Successfully located PDF files in the specified directory. |
| File Creation | Create test.txt with Hello World. | Successfully created the text file with the requested content. |
| System Information | Show my computer specifications. | Successfully displayed the operating system, processor and memory information. |

All six tools were tested successfully. The agent was able to understand the requests, select the relevant tools and return the results.

**Evidence and Screenshots**

Screenshots showing the implementation and testing results are available in:

`screenshots/Part-A/`

These include evidence of the Ollama model setup, Python imports, LLM initialisation, tool implementations, tool registration, agent execution loop, conversation interface and testing results for all six tools.

## 5. Observations

During the testing, I observed that the agent was able to select different tools based on the user's requests. The calculator, Notepad, file search and file creation tools performed their tasks successfully.

I also noticed that the language model does not directly execute the requested actions. Instead, it selects the appropriate tool, and the Python application executes the function and returns the result.

## 6. Learning Outcomes

Through this task, I learned how to create an AI agent that can interact with external tools using LangChain and Ollama.

I gained practical experience in creating Python functions as tools, registering them with a language model and implementing an execution loop to handle tool calls.

I also improved my understanding of how AI agents combine language models with external functions to perform tasks beyond generating text-based responses.

---

# Part B – Giving the AI Agent Memory

## 1. Laboratory Session

This laboratory session focused on adding memory to an AI agent using SQLite. In Part A, I developed an agent that could perform different tasks using external tools. However, it did not have the ability to remember information provided by the user.

In this part, I extended the agent by introducing a memory system that allows it to store user information and retrieve it when needed. SQLite was used as the database to store this information.

## 2. Objective

The main objective of this task was to understand how memory can improve an AI agent by allowing it to retain and retrieve information from previous interactions.

The specific objectives were:

- Understand the role of memory in AI agents.
- Create an SQLite database to store user information.
- Implement a function to identify and save information provided by the user.
- Develop a memory search tool to retrieve stored information.
- Integrate the memory search tool with the existing calculator tool.
- Test whether the agent can remember information across different sessions.

## 3. Tasks and Implementation

### Task 1 – Initialise the Language Model

I imported the required Python libraries and initialised the Llama 3.2 model using `ChatOllama`. The temperature was set to 0 to support consistent responses and tool selection.

### Task 2 – Create the SQLite Database

I created an SQLite database named `agent_memory.db` and a table called `memories`. The table stores the information category, content and the date and time when each record was saved.

### Task 3 – Implement Memory Storage

I developed a function called `save_user_information()` to identify when the user introduces themselves. Regular expressions were used to extract the user's name from messages.

The extracted information is then stored in the SQLite database. The function also checks whether a name already exists before inserting a new record or updating an existing one.

### Task 4 – Create the Calculator Tool

I included the calculator tool from Part A. It uses a safe mathematical expression evaluator based on Python's AST module to evaluate supported mathematical expressions.

### Task 5 – Create the Memory Search Tool

I developed a tool called `search_memory()` to search the SQLite database for previously stored information. It retrieves matching records and returns them to the agent.

Additional query-handling logic was included to improve information retrieval when the user asks questions about their name.

### Task 6 – Register Tools and Implement the Agent

I registered the calculator and memory search tools with the language model using LangChain.

I also updated the system prompt to explain when each tool should be used. The agent execution loop handles tool requests, executes the selected tools and passes their results back to the language model to generate a response.

## 4. Results and Evidence

The agent was tested using different inputs to check its memory and calculation capabilities.

| Test | User Input / Action | Result |
|---|---|---|
| Memory Storage | My name is Amanda. | The agent identified the name and successfully stored it in SQLite. |
| Memory Retrieval | What is my name? | The agent retrieved the stored name and responded with Amanda. |
| Calculator | Calculate 25 multiplied by 4. | The calculator returned the correct result of 100. |
| Persistent Memory | Restart the agent and ask for my name again. | The agent successfully retrieved the previously stored name without requiring another introduction. |
| Unknown Information | What is my favourite colour? | The agent correctly stated that this information was not available in memory. |
| Database Verification | Inspect the SQLite database records. | Confirmed that Amanda's name was stored with its timestamp. |

All the tests were completed successfully. The agent was able to store and retrieve user information, retain stored information after restarting the application and perform calculations using its calculator tool.

**Evidence and Screenshots**

Screenshots showing the implementation and testing results are available in:

`screenshots/Part-B/`

These include evidence of the SQLite database setup, memory storage and search functions, tool registration, agent execution, conversation tests and database verification.

## 5. Observations

During testing, I observed that the agent could retrieve previously stored information even after the application was closed and restarted. This was possible because the information was saved in the SQLite database rather than being kept only in the conversation history.

I also noticed that the agent needed to search the database to retrieve information instead of relying on the language model to remember it by itself.

Another observation was that the search query needed to be handled properly to retrieve the correct information. I improved the memory search function to handle questions about the user's name more effectively.

When information was not available in the database, the agent correctly informed the user instead of providing an invented answer.

## 6. Learning Outcomes

Through this task, I learned how to use SQLite to give an AI agent the ability to store and retrieve information.

I gained practical experience in creating database tables, inserting and updating records, and retrieving stored information using SQL queries.

I also improved my understanding of how LangChain tools work together with a language model. In particular, I learned how a memory search tool can be integrated with an existing calculator tool to extend the agent's capabilities.

Overall, this task helped me understand the importance of persistent memory in AI agents and how external databases can be used to make interactions more meaningful.

---

# Part C – AI Agent with RAG, Memory and Calculator

## 1. Laboratory Session

This laboratory session focused on developing an AI agent with multiple tools, including RAG, memory and a calculator. In Part B, I extended the agent by adding a memory system that allowed it to store and retrieve user information. However, its capabilities were still limited to memory retrieval and basic calculations.

In this part, I further extended the agent by integrating an adapted version of the RAG pipeline developed from Lab 5. This allowed the agent to answer questions using university documents while also retaining its calculator and memory search capabilities.

The RAG implementation was adapted separately for Lab 06 to support its integration with the AI agent while preserving the original Lab 05 implementation.

## 2. Objective

The objective of this practical was to develop an AI agent that can perform different tasks by using external tools. The agent was designed to handle mathematical calculations, retrieve previously stored user information and answer questions using university documents.

The main aim was to understand how an AI agent can use multiple tools to provide more useful and relevant responses instead of relying only on the language model.

## 3. Tasks and Implementation

### 3.1 Setting up the Agent

I created the agent using LangChain and connected it to the Qwen 2.5 (1.5B) model through Ollama. The required libraries and configurations were added to the Python file.

The agent was designed to combine three main capabilities: mathematical calculations, memory retrieval and university knowledge retrieval.

For the RAG functionality, I used the Lab 5 implementation as the foundation and developed a separate adapted version for Lab 06. This allowed me to integrate the retrieval functionality into the agent while making the necessary changes to support the Part C implementation.

The agent was also connected to the SQLite database created in Part B, allowing it to reuse previously stored user information.

### 3.2 Calculator Tool

I implemented a calculator tool using LangChain's `@tool` decorator. It allows the agent to perform mathematical calculations based on expressions provided by the user.

For safety, I used Python's Abstract Syntax Tree (AST) module to evaluate expressions. Only selected mathematical operators, such as addition, subtraction, multiplication, division and powers, are allowed. This prevents the execution of arbitrary Python code.

### 3.3 SQLite Memory Search Tool

I created a memory search tool to retrieve information that had been saved in the SQLite database during Part B.

The tool connects to the existing `agent_memory.db` database and searches the `memories` table. It checks both the category and content fields to find relevant information.

The retrieved results include the category, stored information and date and time of creation. If no matching information is found, the agent returns an appropriate message instead of making up an answer.

### 3.4 University Knowledge Search Tool (RAG)

I integrated the adapted Hybrid RAG implementation developed for Lab 06 using the `ask_university()` function.

The original RAG pipeline from Lab 5 provided the foundation for this implementation. However, the original code required modifications to work correctly with the Lab 06 AI agent. Therefore, I developed a separate supporting Python file named `rag_pipeline_lab06.py`, which contains the adapted Hybrid RAG functionality.

The adapted implementation combines multiple retrieval techniques:

- **Semantic Search:** Retrieves documents based on their contextual meaning using ChromaDB.
- **BM25 Keyword Search:** Retrieves documents based on keyword relevance.
- **Reciprocal Rank Fusion (RRF):** Combines the results from semantic and keyword retrieval.
- **Cross-Encoder Reranking:** Reorders retrieved documents based on their relevance to the user's question.

After retrieval and reranking, the most relevant document chunks are passed to the Qwen language model to generate a response grounded in the university documents.

The implementation also includes duplicate document removal, evidence-first answering and source tracking. Where available, the generated response includes the source document name and page number.

The `ask_university()` function is registered as a tool within the Lab 06 agent. This allows users to ask questions about university documents through the same interface used for calculations and memory retrieval.

### 3.5 Tool Registration and Agent Configuration

The three tools were registered and connected to the language model using LangChain's `bind_tools()` function.

I also created a system prompt containing instructions on how the agent should select and use each tool. For example, mathematical questions should use the calculator, personal information questions should use memory search, and questions about academic documents should use the university knowledge search tool.

Keyword-based routing was also implemented for memory-related and university knowledge-related questions. This helps direct these types of queries to the appropriate tools.

### 3.6 Agent Execution

I implemented the `run_agent()` function to handle user questions and manage tool execution.

The function supports both normal text questions and lists of LangChain message objects. It processes the user's input, checks whether a memory or RAG tool should be used, and otherwise allows the language model to select and execute tools through its tool-calling process.

The agent also handles invalid inputs, tool execution errors and maximum execution steps.

### 3.7 Supporting RAG Implementation and Lab 05 Connection

The adapted Hybrid RAG implementation is maintained in:

`../Lab-05-RAG-Pipeline/rag_pipeline_lab06.py`

Although this file is located inside the Lab 05 folder, it was specifically developed to support the RAG functionality required for Lab 06 Part C.

The original Lab 05 RAG implementation was retained separately to preserve the work completed for that laboratory. The additional file contains the adapted implementation used by the Lab 06 agent.

This separation allows the original RAG pipeline and the Lab 06-specific implementation to be maintained independently.

The adapted implementation also imports `get_vectorstore()` from the Lab 05 `ingest.py` module. This allows it to access the existing vector store and indexed university documents.

The relationship between the implementations is therefore:

- **Lab 05 RAG Pipeline:** Provides the original retrieval pipeline and document ingestion functionality.
- **`rag_pipeline_lab06.py`:** Contains the adapted Hybrid RAG implementation used by Lab 06.
- **`part_c_rag_agent.py`:** Integrates the adapted RAG functionality with the calculator and memory tools to create the Part C AI agent.

## 4. Results and Evidence

The agent was tested using different types of questions to check whether the tools were working correctly.

The following tests were completed successfully:

| Test | Input / Action | Result |
|---|---|---|
| Agent Interface | Started the Part C agent. | Agent loaded successfully. |
| Calculator | What is 25 multiplied by 4? | Returned 100. |
| Memory Search | What is my name? | Retrieved the previously stored name from SQLite. |
| RAG Retrieval | Asked about the three main application areas in *Hands-On Large Language Models*. | Returned the correct three application areas. |
| Source Retrieval | Checked the RAG response. | Returned the document name and page number. |

### Screenshots

The screenshots for this practical are available in:

`screenshots/Part-C/`

**Execution screenshots:**

- `01-agent-interface.png`
- `02-calculator.png`
- `03-memory.png`
- `04a-rag-retrieval.png`
- `04b-rag-answer-sources.png`

**Code implementation screenshots:**

- `05a-code-imports.png`
- `05b-code-project-configuration.png`
- `05c-code-llm-configuration.png`
- `06a-safe-calculator-implementation.png`
- `06b-safe-calculator-implementation.png`
- `06c-code-calculator-tool.png`
- `07a-memory-search-tool.png`
- `07b-memory-search-tool.png`
- `08-code-rag-search-tool.png`
- `9a-code-tool-registration.png`
- `9b-code-agent-system-prompt.png`
- `9c-code-keyword-routing.png`
- `10a-code-agent-input-processing.png`
- `10b-code-agent-tool-execution.png`

## 5. Observations

During the implementation, I observed that using tools makes the agent more useful because it can perform specific tasks using external resources.

The calculator tool provided accurate results for the tested mathematical expressions. The memory tool successfully retrieved information stored in the SQLite database, including information saved during Part B.

The RAG integration was also successful. The agent was able to retrieve relevant information from the university knowledge base and return an answer with its source document and page number.

I also noticed that the retrieval process takes some time because it performs semantic search, BM25 keyword search and CrossEncoder reranking before generating the answer.

One limitation is that memory and RAG queries currently use predefined keyword-based routing. Therefore, the routing behaviour depends partly on the keywords included in the user's question. The RAG evidence-checking logic is also designed for specific question patterns rather than being a general-purpose evidence extraction method.

## 6. Learning Outcomes

Through this practical, I gained experience in:

- Developing an AI agent using LangChain and Ollama.
- Connecting multiple tools to a language model.
- Implementing safe mathematical calculations using AST.
- Retrieving stored information from an SQLite database.
- Integrating an existing RAG pipeline into an AI agent.
- Understanding how tool registration and tool calling work.
- Using system prompts and keyword-based routing to guide agent behaviour.
- Handling tool outputs, errors and source information.
- Adapting an existing RAG implementation to support a separate AI agent application.

Overall, this practical helped me understand how different components, such as language models, databases, retrieval systems and external tools, can work together to create a more capable AI agent.

---

# Part D – AI Agent with Google Calendar Tools

## 1. Laboratory Session

This part focused on extending the AI agent by connecting it to Google Calendar. In the previous parts, I worked with tools for calculations, memory and retrieving information from university documents. In Part D, I extended the agent by adding calendar-related tools that allow it to retrieve scheduled events and create new events through natural-language requests.

For this implementation, I used the Google Calendar API with OAuth 2.0 authentication. The agent was developed using Python, LangChain and the Qwen 2.5 (1.5B) model through Ollama.

The completed assistant can check today's schedule, retrieve events for a specific date (including tomorrow) and create new events in the user's primary Google Calendar.

## 2. Objective

The main objective was to understand how an AI agent can connect to an external application through an API and perform actions based on user requests.

The specific objectives were:

- Create a Google Cloud project and enable the Google Calendar API.
- Configure OAuth 2.0 authentication to securely access Google Calendar.
- Connect the Python application to the user's primary Google Calendar.
- Develop a tool to retrieve today's calendar schedule.
- Develop a tool to retrieve events for a specified date.
- Develop a tool to create new Google Calendar events.
- Register the calendar tools with the language model using LangChain.
- Implement conversation history to maintain context during interactions.
- Test the agent using different calendar-related requests.

## 3. Tasks and Implementation

**Task 1 – Configure Google Cloud and Enable Google Calendar API**

I started by creating a Google Cloud project named *LLM Calendar Agent*. After creating the project, I enabled the Google Calendar API, which allows the Python application to access calendar information and manage events.

I also configured the OAuth consent screen by providing the application name and support email. The application was configured with an external user type, and the Google account used for testing was added as an authorised test user.

**Task 2 – Configure OAuth 2.0 Authentication**

I created an OAuth 2.0 Client ID with the application type set to Desktop application and downloaded the client credentials file.

In `calendar_tools.py`, I implemented the `get_calendar_service()` function to handle Google Calendar authentication.

The function uses the following Google authentication libraries:

- `google.oauth2.credentials`
- `google_auth_oauthlib.flow`
- `google.auth.transport.requests`
- `googleapiclient.discovery`

I used the `InstalledAppFlow` class to complete the OAuth authentication process. Once authentication is successful, the authorised credentials are saved locally in `token.json`.

The function also checks whether the saved credentials are valid and refreshes them when necessary. Finally, it creates and returns the Google Calendar API service.

The `credentials.json` and `token.json` files contain authentication information, so I added both filenames to `.gitignore` to prevent them from being included in normal Git commits.

The application uses the following OAuth scope:

`https://www.googleapis.com/auth/calendar.events`

The `Asia/Colombo` timezone was also configured to ensure that calendar dates and times are handled according to Sri Lankan local time.

**Task 3 – Create the Calendar Schedule Tools**

I developed two tools in `calendar_tools.py` to retrieve calendar events.

- **Today's Schedule Tool (`check_today_schedule`):**

  This tool retrieves the events scheduled for the current day. It obtains the current date using the Asia/Colombo timezone and passes the date to the `get_events_for_date()` function. The retrieved events are then formatted and returned to the agent.

- **Specific-Date Schedule Tool (`check_schedule_for_date`):**

  This tool accepts a date as a parameter in `YYYY-MM-DD` format and retrieves the events scheduled for that date. It uses Python's `date.fromisoformat()` function to process the requested date before retrieving the calendar events.

  This tool also allows the agent to handle requests such as checking tomorrow's schedule by converting the relative date into the correct calendar date.

Both tools include error handling for unsuccessful calendar requests and invalid date formats.

**Task 4 – Create the Calendar Event Tool**

I implemented the `create_calendar_event()` function to create new events in the user's primary Google Calendar.

The tool accepts the following parameters:

- `title` – Name of the calendar event.
- `start_datetime` – Event starting date and time.
- `end_datetime` – Event ending date and time.
- `description` – Optional event description.
- `location` – Optional physical or online location.

The function validates the event title and converts the provided date and time strings using Python's `datetime.fromisoformat()` method.

If timezone information is not provided, the function applies the Asia/Colombo timezone. It also checks that the event's end time is after its start time.

After validation, the event details are added to the Google Calendar API event object. The event is then created using:

`service.events().insert()`

When the event is successfully created, the function returns the event title, start time, end time, location, description and Google Calendar event ID.

Error handling was also included to manage invalid date formats and other event creation errors.

**Task 5 – Register the Tools with the Language Model**

I registered the three Google Calendar tools with the Qwen 2.5 (1.5B) model using LangChain's `bind_tools()` method.

The registered tools are:

1. `check_today_schedule`
2. `check_schedule_for_date`
3. `create_calendar_event`

I also created a `tool_map` dictionary to connect each tool name with its corresponding Python function. This allows the agent to identify and execute the correct function when the language model requests a tool.

A system prompt was added to guide the agent on how to handle calendar-related requests. It explains when each tool should be used and instructs the model to obtain missing event details rather than inventing them.

The current date and time are also provided to the model so that it can interpret relative dates such as today and tomorrow using the Asia/Colombo timezone.

**Task 6 – Implement the Agent Execution and Conversation Interface**

I implemented the `run_calendar_agent()` function to manage user interactions and tool execution.

The function maintains a conversation history containing user messages, assistant responses and tool results. This allows the agent to retain the context of previous messages during the current conversation.

I also implemented a tool execution loop with a maximum of five iterations. When the language model requests a tool, the agent identifies the tool name and its arguments, executes the corresponding function and stores the result using `ToolMessage`.

The result is then passed back to the language model so that it can generate a response for the user. Error handling was also included for unknown tools and failed tool executions.

Finally, I created a terminal-based interface that allows users to interact with the calendar assistant. Users can enter calendar requests and continue the conversation until they type `exit` to close the application.

## 4. Results and Evidence

After completing the implementation, I tested the agent using different calendar-related requests to verify that the tools and Google Calendar integration were working correctly.

The following tests were performed:

| Test | User Input / Action | Result |
|---|---|---|
| Python Compilation | Compiled `calendar_tools.py` and `part_d_calendar_agent.py`. | Both Python files compiled successfully without errors. |
| Agent Startup | Executed `python part_d_calendar_agent.py`. | The Calendar AI Assistant started successfully and displayed its available functions. |
| Today's Schedule | Asked the agent to check today's Google Calendar schedule. | Successfully retrieved the event scheduled for 1 December 2026. |
| Tomorrow's Schedule | Asked the agent to check tomorrow's schedule. | Successfully retrieved three events scheduled for 2 December 2026: Part D - Calendar Tool Test (10:00 AM–10:30 AM), AI Agent Testing (2:00 PM–4:00 PM) and Final Calendar Agent Test (4:00 PM–4:30 PM). |
| Specific-Date Schedule | Asked the agent to retrieve the schedule for 1 December 2026. | Successfully retrieved Project Discussion, scheduled from 2:00 PM to 2:30 PM. |
| Event Creation | Asked the agent to create an event called "Part D Evidence Meeting" on 3 December 2026, from 10:00 AM to 10:30 AM. | The event was successfully created, and the agent returned its details and event ID. |
| Event Verification | Asked the agent to check the schedule for 3 December 2026. | Confirmed that the newly created event was available in the retrieved calendar schedule. |
| Google Calendar Verification | Checked the events directly in the Google Calendar application. | Confirmed that "Part D Evidence Meeting" appeared on 3 December 2026 at the correct time. |

All the main functionality tests were completed successfully. The agent was able to retrieve calendar information for different dates and create new events through natural-language requests.

**Evidence and Screenshots**

Screenshots showing the Google Cloud configuration, OAuth authentication, Python implementation and testing results are available in:

`screenshots/Part-D/`

The screenshots include:

- Google Cloud project configuration.
- Google Calendar API enabled status.
- OAuth consent screen and test user configuration.
- OAuth client creation.
- Google Calendar authentication implementation.
- Today's schedule and specific-date schedule tools.
- Calendar event creation implementation.
- AI agent tool registration.
- Conversation history and tool execution.
- Successful Python compilation.
- Calendar AI Assistant execution.
- Today's, tomorrow's and specific-date schedule tests.
- Successful event creation and verification.
- Actual Google Calendar view showing the created event.

## 5. Observations

During testing, I observed that the agent was able to retrieve actual calendar information from Google Calendar instead of relying only on responses generated by the language model.

The schedule retrieval tools worked successfully for today's date, tomorrow and a specific date provided by the user. The agent was also able to interpret relative dates and retrieve the corresponding calendar events.

The event creation functionality was also successful. After receiving the required event details, the agent created the event in Google Calendar and returned the event information along with its event ID. I then checked the Google Calendar application and confirmed that the event had been saved correctly.

Another important observation was the use of the Asia/Colombo timezone. This was necessary to ensure that event dates and times were interpreted correctly according to the local timezone.

I also observed that conversation history helps the agent maintain context during an interaction. For example, users can provide event details through follow-up messages rather than entering all of the information in a single request.

One limitation of the current implementation is that the available tools mainly focus on retrieving schedules and creating new calendar events. Functionality for updating or deleting existing calendar events has not been implemented.

## 6. Learning Outcomes

Through this practical, I gained experience in connecting a Python-based AI agent to an external application using the Google Calendar API and OAuth 2.0 authentication.

I learned how to create and configure a Google Cloud project, enable APIs, generate OAuth credentials and manage authentication tokens to access an external service.

I also gained practical experience in developing LangChain tools that interact with Google Calendar, retrieving events for different dates and creating new calendar events programmatically.

In addition, I improved my understanding of how an LLM can select and execute external tools based on natural-language requests. Implementing conversation history and handling tool responses also helped me understand how an AI agent manages multiple interactions and tool executions.

Overall, this practical helped me understand how language models can be combined with external APIs and Python functions to build AI agents that can perform real-world tasks rather than simply generate text-based responses.

