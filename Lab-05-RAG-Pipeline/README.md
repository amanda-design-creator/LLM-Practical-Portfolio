# Lab 05 – Retrieval-Augmented Generation (RAG) Pipeline

## 1. Laboratory Session

This laboratory session focused on building a Retrieval-Augmented Generation (RAG) system that can answer questions using information from PDF documents. Instead of depending only on the knowledge stored in a language model, the system retrieves relevant information from uploaded documents and uses it to generate answers.

The system was developed using Python, LangChain, Ollama and ChromaDB. It was tested using university-related documents and a book about Large Language Models.

## 2. Objective

The main objective of this practical was to understand how RAG works and how it can be used to build a question-answering system based on external documents.

The main tasks were to:

- Set up the Python environment and install the required libraries.
- Use Ollama to run a local language model and embedding model.
- Extract and process information from PDF documents.
- Store document embeddings in ChromaDB.
- Retrieve relevant information based on user questions.
- Generate answers using the retrieved information.
- Develop a Streamlit interface for interacting with the system.
- Extend the system to support multiple PDF documents and test its responses.

## 3. Tasks and Implementation

### 3.1 Environment Setup

A Python virtual environment was created to manage the project dependencies. The required libraries were installed using `pip`.

The main libraries and tools used were:

| Tool / Library | Purpose |
|---|---|
| Python | Main programming language |
| LangChain | Building the RAG pipeline |
| Ollama | Running language and embedding models locally |
| Llama 3.2 (3B) | Generating answers |
| Qwen3 Embedding (0.6B) | Converting document text into embeddings |
| ChromaDB | Storing and retrieving document embeddings |
| Sentence Transformers | Loading the CrossEncoder reranker |
| PyMuPDF | Processing PDF documents |
| Streamlit | Building the user interface |

### 3.2 Document Processing and Ingestion

The system uses PDF documents as its knowledge source. When a PDF is uploaded, its text is extracted and divided into smaller chunks using LangChain's text splitter.

The chunks are then converted into embeddings using the Qwen3 Embedding model and stored in ChromaDB.

The document ingestion process also includes duplicate detection to prevent the same PDF from being indexed more than once.

Three documents were used for testing:

- PUSL3123 Assessment Brief 2026–2027
- Computing Award Handbook
- Hands-On Large Language Models

All three documents were successfully indexed, producing a total of **974 chunks**.

### 3.3 RAG Pipeline

The RAG pipeline retrieves information from ChromaDB based on the user's question.

The system uses Llama 3.2 (3B) through Ollama to generate answers using the retrieved document content.

The original pipeline was kept as `rag_pipeline_baseline.py`, while `rag_pipeline.py` contains the additional improvements made to the retrieval process.

The improved pipeline includes:

- **Duplicate removal:** Removes repeated text chunks before passing the context to the language model.
- **Relevance filtering:** Uses a relevance score threshold of 0.0 to filter out retrieved chunks with low relevance scores.
- **Source references:** Includes document names and page numbers to help users identify where the information came from.
- **Improved instructions:** Encourages the model to answer using the provided documents and avoid making up information.
- **Abstention:** If no retrieved chunks pass the relevance filter, the system does not generate an unsupported answer.

The baseline already included document retrieval and CrossEncoder reranking. The improvements were added on top of these existing features.

### 3.4 Streamlit Application

A Streamlit interface was used to allow users to interact with the RAG system.

The application allows users to upload PDF documents and ask questions about their contents. It displays the generated answers along with the relevant source documents.

The application was tested with multiple PDFs to check whether it could retrieve information from different documents.

### 3.5 Testing and Evaluation

Several questions were used to test the system and check how well it retrieved information.

The main tests included:

- Asking questions about career opportunities using the Computing Award Handbook.
- Asking questions about assessment requirements using the PUSL3123 Assessment Brief.
- Asking questions about Large Language Models using the Hands-On Large Language Models document.
- Asking questions that were not covered by the uploaded documents.
- Uploading the same PDF again to test duplicate detection.

The improved pipeline was able to retrieve relevant information for the handbook and assessment questions. It also correctly rejected an out-of-context question about the average salary of a Data Scientist in Sri Lanka in 2027 because the uploaded documents did not contain that information.

## 4. Results and Evidence

The RAG system was successfully implemented and tested using three PDF documents.

The main results were:

- Successfully indexed three PDF documents.
- Stored 974 document chunks in ChromaDB.
- Generated answers using information from the uploaded documents.
- Displayed source document names and page numbers.
- Detected duplicate PDF uploads.
- Rejected questions when relevant information was not available in the indexed documents.

The following screenshots provide evidence of the implementation and testing:

| Screenshot | Description |
|---|---|
| `rag-large-llm-document-retrieval.png` | Question-answering using the Large Language Models document |
| `handbook-answer.png` | Retrieving information from the Computing Award Handbook |
| `assessment-brief-retrieval.png` | Retrieving assessment information |
| `assessment-and-abstention.png` | Assessment-related answers and abstention behaviour |
| `out-of-context-query.png` | Testing a question outside the uploaded documents |
| `duplicate-document-detection.png` | Testing duplicate PDF detection |
| `successful-document-ingestion.png` | Evidence of all three PDFs being indexed |
| `qwen3-embedding-configuration.png` | Qwen3 embedding and ChromaDB configuration |
| `llama-model-configuration.png` | Llama 3.2 and retrieval configuration |

## 5. Observations

During testing, I observed that the quality of the answers depended on the information retrieved from the uploaded documents.

The improved retrieval pipeline helped reduce duplicate content and filter out chunks that were not sufficiently relevant to a question. The relevance threshold also helped the system avoid generating answers when suitable information could not be found.

However, the system was not perfect. Some questions could retrieve irrelevant document sections, and the generated answers were not always completely accurate. This shows that the quality of a RAG system depends on both document retrieval and the language model's ability to use the retrieved information correctly.

Another observation was that the system could only answer questions based on the information available in its indexed documents. It could not provide reliable answers to questions requiring external or up-to-date information.

## 6. Learning Outcomes

Through this practical, I gained a better understanding of how Retrieval-Augmented Generation works and how language models can be connected to external knowledge sources.

I learned how to:

- Extract and process text from PDF documents.
- Generate embeddings using an embedding model.
- Store and retrieve document embeddings using ChromaDB.
- Build a RAG pipeline using LangChain and Ollama.
- Use a CrossEncoder to rerank retrieved document chunks.
- Improve retrieval by removing duplicate chunks and applying relevance filtering.
- Build a simple document question-answering interface using Streamlit.
- Test the system using relevant and out-of-context questions.

Overall, this practical helped me understand the main components of a RAG system and the importance of retrieving relevant information before generating answers.