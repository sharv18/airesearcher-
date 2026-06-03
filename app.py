import os
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

# Import our backend logic
from rag import (
    save_uploaded_file,
    process_pdf,
    load_vector_store,
    get_qa_chain,
    generate_document_summary,
    DB_DIR
)

# --- Page Setup ---
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Premium Custom Styling (CSS Injection) ---
st.markdown("""
<style>
    /* Import modern font */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Elegant gradient title */
    .title-container {
        padding: 1.5rem 0rem;
    }
    
    .main-title {
        background: linear-gradient(135deg, #6366F1 0%, #A855F7 50%, #EC4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin-bottom: 0px;
    }
    
    .sub-title {
        font-size: 1.15rem;
        color: #94A3B8;
        font-weight: 400;
        margin-top: 5px;
    }
    
    /* Summary container card styling */
    .summary-card {
        background: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 16px;
        padding: 24px;
        margin: 20px 0px;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
        backdrop-filter: blur(5px);
        -webkit-backdrop-filter: blur(5px);
    }
    
    /* Sidebar styling enhancements */
    section[data-testid="stSidebar"] {
        background-color: #0F172A !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Chat message area fixes */
    .stChatMessage {
        border-radius: 12px;
        margin-bottom: 12px;
    }
    
    /* Source chunk formatting */
    .source-block {
        background-color: #1E293B;
        border-radius: 8px;
        padding: 12px;
        border-left: 3px solid #6366F1;
        margin-top: 10px;
        margin-bottom: 10px;
    }
    
    .source-header {
        font-weight: 600;
        color: #A855F7;
        font-size: 0.9rem;
        margin-bottom: 4px;
    }
    
    .source-text {
        font-size: 0.85rem;
        color: #CBD5E1;
        line-height: 1.4;
    }
</style>
""", unsafe_allow_html=True)

# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "active_file" not in st.session_state:
    st.session_state.active_file = None
if "summary" not in st.session_state:
    st.session_state.summary = None
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# Try loading vector store if it already exists on disk
if st.session_state.vector_store is None:
    st.session_state.vector_store = load_vector_store()

# --- Sidebar UI ---
with st.sidebar:
    st.markdown("<h2 style='color: #6366F1; font-weight: 700; margin-bottom: 5px;'>📁 Document Manager</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94A3B8; font-size: 0.9rem;'>Upload a PDF document to begin the analysis</p>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Only PDF files are supported currently."
    )
    
    # Process file if uploaded and is different from active file
    if uploaded_file is not None:
        if st.session_state.active_file != uploaded_file.name:
            with st.spinner("Processing document... (Reading, splitting & indexing)"):
                try:
                    # Save to data directory
                    file_path = save_uploaded_file(uploaded_file)
                    
                    # Generate embeddings and store in FAISS
                    vector_store = process_pdf(file_path)
                    
                    # Store states
                    st.session_state.vector_store = vector_store
                    st.session_state.active_file = uploaded_file.name
                    
                    # Reset chat & summary for new document
                    st.session_state.messages = []
                    st.session_state.summary = None
                    
                    st.success(f"Successfully processed: {uploaded_file.name}")
                except Exception as e:
                    st.error(f"Error processing PDF: {str(e)}")
    
    # Show active document status
    if st.session_state.active_file:
        st.markdown("---")
        st.markdown(f"**🟢 Active Document:**  \n`{st.session_state.active_file}`")
        
        # Summary generation section in sidebar
        st.markdown("---")
        st.markdown("### 📝 Research summary")
        st.markdown("Generate a structured summary covering objective, methodology, findings, and conclusion.")
        
        if st.session_state.summary is None:
            if st.button("✨ Generate Summary", use_container_width=True):
                with st.spinner("Analyzing document and compiling summary..."):
                    file_path = os.path.join("data", st.session_state.active_file)
                    summary = generate_document_summary(file_path)
                    st.session_state.summary = summary
                    st.rerun()
        else:
            if st.button("🔄 Regenerate Summary", use_container_width=True):
                with st.spinner("Regenerating summary..."):
                    file_path = os.path.join("data", st.session_state.active_file)
                    summary = generate_document_summary(file_path)
                    st.session_state.summary = summary
                    st.rerun()
                    
        # Reset Button to clear index and session
        if st.button("🗑️ Clear Active Session", use_container_width=True, type="secondary"):
            # Clear files
            if os.path.exists(DB_DIR):
                import shutil
                shutil.rmtree(DB_DIR, ignore_errors=True)
            st.session_state.messages = []
            st.session_state.active_file = None
            st.session_state.summary = None
            st.session_state.vector_store = None
            st.success("Session cleared.")
            st.rerun()
    else:
        st.info("Please upload a PDF to begin research.")

# --- Main Panel UI ---
st.markdown("""
<div class="title-container">
    <h1 class="main-title">🔬 AI Research Assistant</h1>
    <p class="sub-title">Upload a paper, ask complex questions, view research summaries, and see exact source references.</p>
</div>
""", unsafe_allow_html=True)

# 1. Display Research Summary if generated
if st.session_state.summary:
    st.markdown("<h3 style='color: #A855F7; margin-bottom: 10px;'>📝 Document Summary</h3>", unsafe_allow_html=True)
    st.markdown(
        f'<div class="summary-card">{st.session_state.summary}</div>',
        unsafe_allow_html=True
    )
    st.markdown("---")

# 2. Chat Interface Area
st.markdown("<h3 style='color: #6366F1; margin-bottom: 10px;'>💬 Ask the Document</h3>", unsafe_allow_html=True)

# Helper to clear chat history
if st.session_state.messages:
    if st.button("🧹 Clear Chat History", type="secondary"):
        st.session_state.messages = []
        st.rerun()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # If assistant has source references, display them in an expander
        if message["role"] == "assistant" and "sources" in message and message["sources"]:
            with st.expander("📚 Retrieved Source Chunks"):
                for idx, src in enumerate(message["sources"]):
                    st.markdown(
                        f"""<div class="source-block">
                            <div class="source-header">Chunk {idx+1} - Page {src['page']}</div>
                            <div class="source-text">{src['text']}</div>
                        </div>""",
                        unsafe_allow_html=True
                    )

# Handle new user input
if user_query := st.chat_input("What would you like to know about the document?"):
    # Display user question
    with st.chat_message("user"):
        st.markdown(user_query)
        
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    # Generate response
    if st.session_state.vector_store is None:
        with st.chat_message("assistant"):
            st.error("No document processed. Please upload a PDF in the sidebar first.")
    else:
        with st.spinner("Searching document & formulating answer..."):
            try:
                # 1. Format chat history for LangChain
                langchain_history = []
                for msg in st.session_state.messages[:-1]: # exclude the latest query
                    if msg["role"] == "user":
                        langchain_history.append(HumanMessage(content=msg["content"]))
                    elif msg["role"] == "assistant":
                        langchain_history.append(AIMessage(content=msg["content"]))
                
                # 2. Get retrieval chain
                qa_chain = get_qa_chain(st.session_state.vector_store)
                
                # 3. Invoke chain
                response = qa_chain.invoke({
                    "input": user_query,
                    "chat_history": langchain_history
                })
                
                answer = response["answer"]
                source_documents = response.get("context", [])
                
                # 4. Process source references
                sources_data = []
                for doc in source_documents:
                    # PyPDFLoader pages are 0-indexed, so we add 1 for user readability
                    page_num = doc.metadata.get("page", 0) + 1
                    sources_data.append({
                        "page": page_num,
                        "text": doc.page_content.strip()
                    })
                
                # Display assistant response
                with st.chat_message("assistant"):
                    st.markdown(answer)
                    
                    if sources_data:
                        with st.expander("📚 Retrieved Source Chunks"):
                            for idx, src in enumerate(sources_data):
                                st.markdown(
                                    f"""<div class="source-block">
                                        <div class="source-header">Chunk {idx+1} - Page {src['page']}</div>
                                        <div class="source-text">{src['text']}</div>
                                    </div>""",
                                    unsafe_allow_html=True
                                )
                
                # Store assistant response and sources in state
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources_data
                })
                
                # Force rerun to keep streamlit layout consistent
                st.rerun()
                
            except Exception as e:
                with st.chat_message("assistant"):
                    st.error(f"Error querying model: {str(e)}. Please check if Ollama is running and has the model loaded.")
