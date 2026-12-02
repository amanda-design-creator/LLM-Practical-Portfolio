import streamlit as st

from ingest import ingest_pdf, list_documents
from rag_pipeline import ask_university

st.set_page_config(
    page_title="University AI Assistant",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 University AI Assistant")
st.caption("Document-based University Knowledge System")

#creates a sidebar to hold the document management features
with st.sidebar:
    st.header("📚 Knowledge Base")

    #allows users to upload one or more PDF documents
    uploaded_files = st.file_uploader(
        "Upload university PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    #starts processing when the user clicks the Process Documents button
    if st.button("Process Documents", type="primary"):

        #checks whether the user has selected any PDF files
        if uploaded_files:

            #displays a progress bar to show the document-processing progress
            progress = st.progress(0)

            #process each uploaded PDF document individually
            for i, uploaded_file in enumerate(uploaded_files):
                try:

                    #displays a loading message while the current PDF is processed
                    with st.spinner(
                        f"Processing {uploaded_file.name}..."):

                        #passes the uploaded PDF to the ingestion function.This function handles adding the document to the knowledge base
                        message = ingest_pdf(uploaded_file)

                    #displays the result returned by the ingestion function
                    st.success(message)

                except Exception as e:
                    #displays an error if the current document cannot be processed. The loop can continue with the remaining uploaded files
                    st.error(
                        f"Failed: {uploaded_file.name} - {e}"
                    )

                #updates the progress bar based on the number of files processed
                progress.progress(
                    (i + 1) / len(uploaded_files)
                )
        else:
            #warn the user if they click Process Documents without uploading a PDF
            st.warning("Please select PDF files first.")

    #adds a visual separator between the upload section and document list
    st.divider()

    #displays the documents currently stored in the knowledge base.
    st.subheader("Stored Documents")

    #retrieves the list of documents available in the knowledge base
    documents = list_documents()

    #checks whether any documents have been stored
    if documents:

        #displays the total number of stored PDF documents
        st.write(f"PDF files: {len(documents)}")

        #displays the filename of each stored document
        for doc in documents:
            st.write(f"📄 {doc.name}")

    else:
        #informs the user when the knowledge base is empty
        st.info("No PDFs stored yet.")


#main chat interface
#displays the heading for the question-and-answer section
st.header("💬 Ask the University Assistant")

#initialises the conversation history when the application is first opened.
#streamlit session state preserves these messages across application reruns
if "messages" not in st.session_state:
    st.session_state.messages = []

#displays pervious conversation messages

#retrieves and display all messages stored in the current session
for message in st.session_state.messages:

    #displays each message using the appropriate chat interface
    with st.chat_message(message["role"]):

        #displays the text content of the message
        st.markdown(message["content"])

        #checks whether the message contains retrieved document sources
        if message.get("sources"):

            #place the source information inside an expandable section
            with st.expander("View Retrieved Sources"):

                #displays each source with its document name and page number
                for i, source in enumerate(
                    message["sources"], start=1
                ):
                    st.write(
                        f"[Source {i}] "
                        f"{source['document']} "
                        f"— Page {source['page']}"
                    )

#accepts a question from the user

#displays a chat input field where users can enter university-related questions
question = st.chat_input(
    "Ask a question about the university..."
)

#process the users question
#executes this section only when the user submits a question

if question:
    #add the user's question to the conversation history
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    #displays the submitted question in the chat interface
    with st.chat_message("user"):
        st.write(question)

    #creates a separate chat message area for the assistant's response.
    with st.chat_message("assistant"):

        #display a loading message while the RAG pipeline searches the university documents and generates an answer.
        with st.spinner("Searching university documents..."):
            try:

                #passes the user's question to the RAG pipeline.
                #the function retrieves relevant document content and generates an answer using that information
                result = ask_university(question)

                #displays the generated answer in the chat interface
                st.markdown(result["answer"])

                #checks whether the RAG pipeline returned any source references
                if result["sources"]:

                    #display the retrieved sources in an expandable section
                    with st.expander("View Retrieved Sources"):

                        #shows the document name and page number for each source
                        for i, source in enumerate(
                            result["sources"], start=1
                        ):
                            st.write(
                                f"[Source {i}] "
                                f"{source['document']} "
                                f"— Page {source['page']}"
                            )
                #saves the assistant's answer and its supporting sources to the conversation history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"]
                })

            except Exception as e:
                #displays an error if the RAG pipeline fails while retrieving information or generating an answer
                st.error(f"Error: {e}")

