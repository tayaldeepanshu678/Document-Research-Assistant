# app.py — Document Research Assistant (PDF MVP)

import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

# ---------- Load .env ----------
load_dotenv()
GROQ_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_KEY or not GROQ_KEY.startswith("gsk_"):
    st.stop()  # prevents half-loaded UI if key is missing
from groq import Groq

PREFERRED = [
    # good text models first (order matters)
    "llama-3.3-70b-versatile",
    "llama-3.2-11b-text-preview",
    "llama-3.2-3b-preview",
    "llama-guard-3-1b",    # safety, if you ever want it
]

def pick_groq_model():
    # 1) If user set GROQ_MODEL in .env and it's available, use it
    wanted = os.getenv("GROQ_MODEL")
    cl = Groq(api_key=GROQ_KEY)
    ids = [m.id for m in cl.models.list().data]  # list available models for your key

    if wanted and wanted in ids:
        return wanted

    # 2) Otherwise choose the first preferred model you actually have
    for m in PREFERRED:
        if m in ids:
            return m

    # 3) Last resort: pick any text-capable llama model you have
    for m in ids:
        if "llama" in m and ("versatile" in m or "text" in m or "preview" in m):
            return m

    # If nothing suitable, raise a clear error
    raise RuntimeError(
        "No suitable Groq text model found for this API key. "
        "Check your Groq dashboard and enable at least one text model."
    )

# ---------- Settings ----------
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DB_DIR = os.getenv("DB_DIR", ".vectorstore")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
DEFAULT_TOP_K = int(os.getenv("TOP_K", "4"))

st.set_page_config(page_title="Document Research Assistant", page_icon="📄")
st.title("📄 Document Research Assistant (PDF)")

# ---------- Helpers ----------
def embedder():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)

def save_uploads(files):
    os.makedirs("uploads", exist_ok=True)
    paths = []
    for f in files:
        path = os.path.join("uploads", f.name)
        with open(path, "wb") as out:
            out.write(f.getvalue())
        paths.append(path)
    return paths

def build_index(pdf_paths):
    # Load all PDFs
    docs = []
    for p in pdf_paths:
        loader = PyPDFLoader(p)
        docs.extend(loader.load())

    # Chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    # Embed & save FAISS
    vs = FAISS.from_documents(chunks, embedder())
    vs.save_local(DB_DIR)
    return vs

def load_index():
    if os.path.isdir(DB_DIR) and os.listdir(DB_DIR):
        return FAISS.load_local(DB_DIR, embedder(), allow_dangerous_deserialization=True)
    return None

from langchain_groq import ChatGroq

def get_llm(model_name: str | None = None):
    model = model_name or pick_groq_model()
    return ChatGroq(api_key=GROQ_KEY, model_name=model, temperature=0.1)



def format_context(docs):
    parts = []
    for d in docs:
        src = os.path.basename(d.metadata.get("source", "unknown"))
        parts.append(f"[{src}] {d.page_content}")
    return "\n\n---\n\n".join(parts)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Model")
    # fetch once so UI shows what's actually available
    _client = Groq(api_key=GROQ_KEY)
    _ids = sorted([m.id for m in _client.models.list().data])
    model_choice = st.selectbox("Groq model", _ids, index=max(0, _ids.index(os.getenv("GROQ_MODEL")) if os.getenv("GROQ_MODEL") in _ids else 0))



# ---------- Step 1: Upload & Build ----------
st.subheader("1) Upload PDFs and build index")
files = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)

if st.button("Build / Rebuild Index", type="primary"):
    if not files:
        st.warning("Upload at least one PDF.")
    else:
        with st.spinner("Indexing…"):
            paths = save_uploads(files)
            build_index(paths)
        st.success("Index ready!")

st.divider()

# ---------- Step 2: Ask ----------
st.subheader("2) Ask questions from your documents")
q = st.text_input("Your question")
top_k = st.slider("Top-K retrieved chunks", 2, 10, value=DEFAULT_TOP_K)

if q:
    vs = load_index()
    if not vs:
        st.error("No index found. Build the index first.")
    else:
        retriever = vs.as_retriever(search_kwargs={"k": top_k})
        docs = retriever.get_relevant_documents(q)

        if not docs:
            st.info("No relevant chunks found.")
        else:
            context = format_context(docs)
            system = (
                "Answer strictly from the provided context. "
                "If the answer is not in the context, say you don't know. "
                "Cite short file names like (source: FILENAME)."
            )
            prompt = f"{system}\n\nQuestion: {q}\n\nContext:\n{context}\n\nAnswer:"

            with st.spinner("Thinking…"):
                resp = get_llm().invoke(prompt)

            st.write(resp.content)
            sources = sorted({os.path.basename(d.metadata.get("source","unknown")) for d in docs})
            if sources:
                st.caption("Sources: " + ", ".join(sources))

