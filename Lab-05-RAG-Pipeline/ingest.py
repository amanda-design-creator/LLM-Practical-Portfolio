from pathlib import Path
import hashlib
import re

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

#Directory and databse configuration

#identifying the directory containing this python file
BASE_DIR = Path(__file__).resolve().parent

#define the folder where uploaded PDF documents will be stored
DATA_DIR = BASE_DIR / "data"

#define the directory where ChromaDB will persist its vector database
DB_PATH = BASE_DIR / "chroma_db"

#set the name of the ChromaDB collection used for university documents
COLLECTION = "university_knowledge"

#create the data directory if it does not already exist
#exist_ok=True prevents an error if the folder is already available
DATA_DIR.mkdir(parents=True, exist_ok=True)

#define a reusable function to initialise and return the Chroma vector store
def get_vectorstore():

    #initialise the Qwen3 embedding model through Ollama
    #this model converts text into numerical vectors for semantic search
    embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
    )

    #connect to the Chroma vector database.
    #the collection stores university document embeddings and metadata
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(DB_PATH)
    )

#define a function that processes a PDF uploaded through the Streamlit interface
def ingest_pdf(uploaded_file):
    """Save and index a PDF uploaded through Streamlit."""

    pdf_bytes = uploaded_file.getvalue()

    #checks the PDF file signature to reject files that do not begin with the expected PDF header
    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF.")

    #generates a SHA-256 hash of the PDF content. This provides a unique identifier that helps detect duplicate uploads
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    #extracts the filename and remove any directory components. This prevents a user-supplied filename from specifying another path
    filename = Path(uploaded_file.name).name

    #replaces characters outside the allowed set with underscores. This creates a filename that is safer to use on the filesystem
    filename = re.sub(r"[^a-zA-Z0-9._-]", "_", filename)

    #creates a saved filename using part of the file hash followed by the cleaned original filename
    saved_name = f"{file_hash[:12]}_{filename}"

    #constructs the complete path where the uploaded PDF will be saved
    pdf_path = DATA_DIR / saved_name

    #initialising the Chroma vector database
    vectorstore = get_vectorstore()

    #checks whether this PDF has already been indexed
    #the file hash is used to search for existing document chunks
    existing = vectorstore.get(
        where={"file_hash": file_hash},
        limit=1
    )

    #if matching records already exist, avoid indexing the same PDF again
    if existing["ids"]:
        return f"Already indexed: {filename}"

    #saves the uploaded PDF bytes to the data directory
    pdf_path.write_bytes(pdf_bytes)

    try:
        #initialising the PyMuPDF loader using the saved PDF path
        loader = PyMuPDFLoader(str(pdf_path))

        #extracts the PDF content and metadata into LangChain documents. Each document generally represents an individual PDF page
        documents = loader.load()

        #configures the text splitter
        #each chunk contains up to 1,000 characters, with 150 overlapping characters between consecutive chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150
        )

        #divides the extracted document content into smaller text chunks.smaller chunks make it easier to retrieve relevant information
        chunks = splitter.split_documents(documents)

        #checks whether the PDF produced any extractable text chunks
        if not chunks:
            raise ValueError("No extractable text found in PDF.")

        #attaches identifying metadata to every generated chunk.
        #this information helps identify the original document and supports filtering and source tracking during retrieval
        for chunk in chunks:
            chunk.metadata["file_hash"] = file_hash
            chunk.metadata["filename"] = filename
            chunk.metadata["source"] = saved_name

        #generates a unique ID for each chunk using the PDF hash and the chunk's position in the document
        chunk_ids = [
            f"{file_hash}_{i}"
            for i in range(len(chunks))
        ]

        chunk_ids = [
            f"{file_hash}_{i}"
            for i in range(len(chunks))
        ]

        #adds the document chunks to ChromaDB.
        #chroma uses the configured embedding model to generate embeddings and stores them alongside the document metadata.
        vectorstore.add_documents(
            documents=chunks,
            ids=chunk_ids
        )

        #return a success message containing the document name and the number of chunks stored in the vector database
        return (
            f"Successfully indexed {filename} "
            f"({len(chunks)} chunks)"
        )

    except Exception:

        #if processing fails, check whether any chunks belonging to this PDF were partially added to the vector database
        partial = vectorstore.get(
            where={"file_hash": file_hash}
        )

        #removes any partially stored chunks to avoid leaving incomplete document data in the knowledge base
        if partial["ids"]:
            vectorstore.delete(ids=partial["ids"])

        #deletes the saved PDF if processing was unsuccessful
        # missing_ok=True prevents an error if the file is already absent
        pdf_path.unlink(missing_ok=True)
        raise

#defines a function that retrieves the PDF files currently stored in the data directory.
def list_documents():
    """Return the PDFs stored in the data folder."""

    #finds all PDF files in the data directory and return them alphabetically
    return sorted(DATA_DIR.glob("*.pdf"))

