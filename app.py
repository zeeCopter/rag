import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Ask My PDF",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

*, html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    box-sizing: border-box;
}

/* Hide sidebar toggle & header */
[data-testid="stSidebarCollapsedControl"] { display: none !important; }
header[data-testid="stHeader"] { display: none !important; }
[data-testid="stSidebar"] { display: none !important; }

.stApp {
    background: #f5f4f0;
    color: #1a1a1a;
}

.block-container {
    max-width: 720px !important;
    padding: 3rem 1.5rem 6rem !important;
}

/* ── Top bar ── */
.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 2.5rem;
    padding-bottom: 1rem;
    border-bottom: 1.5px solid #1a1a1a;
}

.topbar-logo {
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 500;
    font-size: 1rem;
    color: #1a1a1a;
    letter-spacing: -0.02em;
}

.topbar-tag {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    color: #888;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

/* ── Upload zone ── */
.upload-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #888;
    margin-bottom: 0.5rem;
}

[data-testid="stFileUploader"] {
    background: white !important;
    border: 1.5px solid #ddd !important;
    border-radius: 8px !important;
    transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover {
    border-color: #1a1a1a !important;
}
[data-testid="stFileUploader"] label { display: none !important; }

/* ── Doc pill (after upload) ── */
.doc-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #1a1a1a;
    color: #f5f4f0;
    padding: 6px 14px;
    border-radius: 100px;
    font-size: 0.82rem;
    font-family: 'IBM Plex Mono', monospace;
    margin-bottom: 1.5rem;
}

.doc-dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    background: #4ade80;
    flex-shrink: 0;
}

/* ── Chat messages ── */
.msg-row {
    display: flex;
    flex-direction: column;
    margin-bottom: 1.2rem;
}

.msg-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 4px;
    font-family: 'IBM Plex Mono', monospace;
}

.label-you  { color: #888; text-align: right; }
.label-ai   { color: #1a1a1a; }

.bubble {
    padding: 12px 16px;
    border-radius: 8px;
    font-size: 0.93rem;
    line-height: 1.7;
    max-width: 88%;
    white-space: pre-wrap;
}

.bubble-you {
    background: #1a1a1a;
    color: #f5f4f0;
    align-self: flex-end;
    border-bottom-right-radius: 2px;
}

.bubble-ai {
    background: white;
    color: #1a1a1a;
    border: 1px solid #e5e5e5;
    align-self: flex-start;
    border-bottom-left-radius: 2px;
}

/* ── Divider ── */
.chat-divider {
    border: none;
    border-top: 1px solid #e5e5e5;
    margin: 1.5rem 0;
}

/* ── Input ── */
[data-testid="stTextInput"] > div > div > input {
    background: white !important;
    border: 1.5px solid #ddd !important;
    border-radius: 8px !important;
    color: #1a1a1a !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 0.95rem !important;
    padding: 12px 16px !important;
    transition: border-color 0.2s !important;
}
[data-testid="stTextInput"] > div > div > input:focus {
    border-color: #1a1a1a !important;
    box-shadow: none !important;
}
[data-testid="stTextInput"] label { display: none !important; }

/* ── Button ── */
.stButton > button {
    background: #1a1a1a !important;
    color: #f5f4f0 !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    padding: 11px 22px !important;
    transition: opacity 0.15s !important;
    width: 100%;
}
.stButton > button:hover { opacity: 0.8 !important; }

/* ── Empty state ── */
.empty-state {
    text-align: center;
    padding: 3rem 0 2rem;
    color: #bbb;
    font-size: 0.88rem;
    line-height: 1.8;
}
.empty-icon { font-size: 2.5rem; margin-bottom: 0.8rem; }

/* ── Spinner ── */
[data-testid="stSpinner"] p { color: #888 !important; font-size: 0.85rem !important; }

/* ── Error ── */
[data-testid="stAlert"] { border-radius: 8px !important; font-size: 0.88rem !important; }
</style>
""", unsafe_allow_html=True)


# ── Session State ──────────────────────────────────────────────────────────────
if "messages"     not in st.session_state: st.session_state.messages     = []
if "vector_store" not in st.session_state: st.session_state.vector_store = None
if "doc_name"     not in st.session_state: st.session_state.doc_name     = None


# ── Helpers ────────────────────────────────────────────────────────────────────
def process_pdf(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name
    try:
        docs   = PyPDFLoader(tmp_path).load()
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        ).split_documents(docs)
        vs = Chroma.from_documents(
            documents=chunks,
            embedding=OpenAIEmbeddings(),
            persist_directory="chroma_db"
        )
        return vs
    finally:
        os.unlink(tmp_path)


def ask(question):
    retriever = st.session_state.vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": 4}
    )
    context = "\n\n".join([d.page_content for d in retriever.invoke(question)])
    prompt  = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant. Answer only from the provided context. "
         "If the answer isn't in the context, say: "
         "\"I couldn't find the answer in the document.\""),
        ("human", "Context:\n{context}\n\nQuestion: {question}")
    ])
    llm      = ChatMistralAI(model="mistral-small-2603")
    response = llm.invoke(prompt.invoke({"context": context, "question": question}))
    return response.content


# ── UI ─────────────────────────────────────────────────────────────────────────

# Top bar
st.markdown("""
<div class="topbar">
    <span class="topbar-logo">📄 Ask My PDF</span>
    <span class="topbar-tag">Powered by Mistral + OpenAI</span>
</div>
""", unsafe_allow_html=True)

# ── Step 1: Upload ─────────────────────────────────────────────────────────────
st.markdown('<div class="upload-label">Upload your PDF</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader("", type=["pdf"], label_visibility="collapsed")

if uploaded_file and uploaded_file.name != st.session_state.doc_name:
    with st.spinner("Reading and indexing document..."):
        try:
            st.session_state.vector_store = process_pdf(uploaded_file)
            st.session_state.doc_name     = uploaded_file.name
            st.session_state.messages     = []
            st.rerun()
        except Exception as e:
            st.error(f"Failed to process document: {e}")

# Doc pill
if st.session_state.doc_name:
    st.markdown(f"""
    <div class="doc-pill">
        <div class="doc-dot"></div>
        {st.session_state.doc_name}
    </div>
    """, unsafe_allow_html=True)

# ── Step 2: Chat ───────────────────────────────────────────────────────────────
if st.session_state.vector_store:

    # Chat history
    if st.session_state.messages:
        st.markdown('<hr class="chat-divider">', unsafe_allow_html=True)
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(f"""
                <div class="msg-row">
                    <div class="msg-label label-you">You</div>
                    <div class="bubble bubble-you">{msg["content"]}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="msg-row">
                    <div class="msg-label label-ai">AI</div>
                    <div class="bubble bubble-ai">{msg["content"]}</div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown('<hr class="chat-divider">', unsafe_allow_html=True)

    # Input row
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        query = st.text_input("", placeholder="Ask a question about your PDF...", key="query_input")
    with col_btn:
        st.markdown("<div style='padding-top:1.9rem'>", unsafe_allow_html=True)
        send = st.button("Ask")
        st.markdown("</div>", unsafe_allow_html=True)

    if send and query.strip():
        st.session_state.messages.append({"role": "user", "content": query})
        with st.spinner("Thinking..."):
            try:
                answer = ask(query)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"Error: {e}")
        st.rerun()

else:
    st.markdown("""
    <div class="empty-state">
        <div class="empty-icon">☝️</div>
        Upload a PDF above and start asking questions.
    </div>
    """, unsafe_allow_html=True)