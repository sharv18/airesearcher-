import os
from dotenv import load_dotenv

# Load environment variables (e.g., OLLAMA_BASE_URL)
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# --- Configuration ---
DB_DIR = os.path.join("data", "faiss_index")
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = "qwen2.5-coder:7b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Ensure the upload and database directory exists
os.makedirs("data", exist_ok=True)


def save_uploaded_file(uploaded_file, save_dir="data"):
    """
    Saves an uploaded file stream from Streamlit to the data directory.
    
    Args:
        uploaded_file: The Streamlit uploaded file object.
        save_dir: The directory to save the file.
        
    Returns:
        The absolute path to the saved file.
    """
    os.makedirs(save_dir, exist_ok=True)
    file_path = os.path.join(save_dir, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path


def process_pdf(file_path: str, db_dir: str = DB_DIR):
    """
    Loads a PDF document, splits it into semantic chunks, generates embeddings,
    and stores them in a local FAISS vector database.
    
    Args:
        file_path: Path to the PDF file.
        db_dir: Path where the FAISS index should be saved.
        
    Returns:
        FAISS: The initialized vector store.
    """
    # 1. Load the PDF document
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    # 2. Split the document into manageable chunks
    # We use RecursiveCharacterTextSplitter to split by paragraphs and sentences
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    
    # 3. Create HuggingFace Embeddings (runs locally and is fast)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    
    # 4. Generate embeddings and store them in FAISS vector database
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    # 5. Save the FAISS index locally to disk so we don't have to rebuild it
    vector_store.save_local(db_dir)
    
    return vector_store


def load_vector_store(db_dir: str = DB_DIR):
    """
    Loads the saved FAISS vector store from disk.
    
    Args:
        db_dir: Path to the FAISS index directory.
        
    Returns:
        FAISS or None: The loaded vector store, or None if it doesn't exist.
    """
    if not os.path.exists(os.path.join(db_dir, "index.faiss")):
        return None
        
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    # allow_dangerous_deserialization is required to load FAISS indexes from disk
    return FAISS.load_local(db_dir, embeddings, allow_dangerous_deserialization=True)


def get_qa_chain(vector_store):
    """
    Creates and returns a QA chain using LangChain, Ollama, and FAISS.
    
    Args:
        vector_store: The FAISS vector store.
        
    Returns:
        Chain: The RAG retrieval chain.
    """
    # 1. Initialize the Ollama LLM (Qwen3:8b)
    # We set temperature to 0.3 for structured, accurate factual retrieval
    llm = ChatOllama(
        base_url=OLLAMA_URL,
        model=LLM_MODEL,
        temperature=0.3
    )
    
    # 2. Create the Retriever interface from the vector store
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    
    # 3. Set up the system prompt to guide the LLM behavior
    system_prompt = (
        "You are a helpful AI Research Assistant. Answer the question using ONLY the provided context below. "
        "If you do not know the answer or if the context doesn't contain the answer, say "
        "\"I cannot find the answer in the uploaded document.\" Do not make things up.\n\n"
        "Context:\n{context}"
    )
    
    # 4. Create the Chat prompt template including a placeholder for Chat History
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    # 5. Build the chain: combine retrieved documents and feed them to the LLM
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    
    # 6. Build the final RAG chain (Retrieves -> Stuff Documents -> Generates Answer)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain


def generate_document_summary(file_path: str) -> str:
    """
    Extracts key pages (first 3 pages and last page) from the PDF
    to capture the abstract, introduction, and conclusion, then
    generates a structured summary using Ollama.
    
    Args:
        file_path: Path to the PDF file.
        
    Returns:
        str: A structured summary of the PDF.
    """
    # Load document
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    if not documents:
        return "The document is empty."
        
    # Select key pages to capture summary content
    summary_docs = []
    if len(documents) <= 4:
        summary_docs = documents
    else:
        # Abstract & Introduction (usually pages 1-3) and Conclusion (last page)
        summary_docs = documents[:3] + [documents[-1]]
        
    # Extract text from selected pages
    content = "\n\n".join([doc.page_content for doc in summary_docs])
    
    # Use ChatOllama to summarize
    llm = ChatOllama(
        base_url=OLLAMA_URL,
        model=LLM_MODEL,
        temperature=0.2
    )
    
    summary_prompt = (
        "You are an expert AI Research Assistant. Read the following extracts from a research paper "
        "(containing the title, abstract, introduction, and conclusion sections) and provide a concise, "
        "structured summary of the research. Your summary should include the following headings:\n\n"
        "### 📌 Research Objective\n"
        "(Explain what problem the authors are trying to solve and the goal of this paper)\n\n"
        "### ⚙️ Methodology & Approach\n"
        "(Briefly describe the key techniques, datasets, models, or theoretical frameworks used)\n\n"
        "### 📊 Key Findings & Results\n"
        "(State the main outcomes, numbers, metrics, or insights achieved)\n\n"
        "### 💡 Significance & Impact\n"
        "(Summarize why these findings matter and the authors' main conclusions)\n\n"
        f"--- Document Extracts ---\n{content[:8000]}"
    )
    
    try:
        response = llm.invoke(summary_prompt)
        return response.content
    except Exception as e:
        return f"Failed to generate summary: {str(e)}. Please check if Ollama is running and model '{LLM_MODEL}' is pulled."
