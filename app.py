import os
import streamlit as st
from typing import List, Dict, Any
from dotenv import load_dotenv
from rag import RAGIndex
from llm import chat_completion, build_system_prompt
from websearch import web_search
import asyncio


load_dotenv()

st.set_page_config(page_title="AI Agent: Docs + Web", page_icon="🤖", layout="wide")

# --- Sidebar: Keys and settings
st.sidebar.title("⚙️ Settings")
openai_key = os.getenv("OPENAI_API_KEY")
if not openai_key:
    openai_key = st.sidebar.text_input("OpenAI API Key", type="password", placeholder="sk-...")
tavily_key = os.getenv("TAVILY_API_KEY")
if not tavily_key:
    tavily_key = st.sidebar.text_input("Tavily API Key", type="password", placeholder="tvly-...")
# Replace model_name input with a dropdown for more OpenAI models
openai_models = [
    "gpt-4o-mini",
    "gpt-4o",
    "gpt-4-turbo",
    "gpt-4",
    "gpt-3.5-turbo",
    "gpt-3.5-turbo-16k",
    "gpt-3.5-turbo-instruct",
    "gpt-3.5-turbo-0125",
    "gpt-3.5-turbo-0613",
    "gpt-4-32k",
    # Add more models as needed
]
model_name = st.sidebar.selectbox("OpenAI Model", options=openai_models, index=openai_models.index(os.getenv("OPENAI_MODEL", "gpt-4o-mini")) if os.getenv("OPENAI_MODEL", "gpt-4o-mini") in openai_models else 0)
use_web = st.sidebar.toggle("Use Web Search", value=True)
k_docs = st.sidebar.slider("RAG: # of doc chunks", min_value=0, max_value=10, value=5)
k_web = st.sidebar.slider("Web: # of results", min_value=0, max_value=10, value=3)

st.title("🤖 AI Agent — Document Q&A + Web Search")
st.caption("Upload files, ask questions, and optionally search the web. Answers include citations.")

# --- RAG index in session
if "rag" not in st.session_state:
    st.session_state.rag = RAGIndex(store_name="session")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.expander("📎 Upload documents", expanded=True):
    files = st.file_uploader(
        "Drop PDFs/TXT/MD here",
        type=["pdf","txt","md"],
        accept_multiple_files=True
    )
    if st.button("Build/Update Index", use_container_width=True) and files:
        file_tuples = [(f.name, f.read()) for f in files]
        st.session_state.rag.build_from_files(file_tuples)
        st.success(f"Indexed {len(st.session_state.rag.meta)} chunks from {len(files)} file(s).")

st.divider()

# --- Chat UI
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

user_query = st.chat_input("Ask me anything...")
if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})

    # Retrieve context
    doc_snippets = []
    if k_docs > 0 and st.session_state.rag.is_ready():
        hits = st.session_state.rag.search(user_query, k=k_docs)
        doc_snippets = [f"[DOC {i+1}] (p.{h.page}) {h.text[:800]}" for i, h in enumerate(hits)]
    web_snippets = []
    web_sources = []
    if use_web and k_web > 0:
        try:
            results = web_search(user_query, max_results=k_web, tavily_key=tavily_key or os.getenv("TAVILY_API_KEY"))
            for i, r in enumerate(results):
                web_snippets.append(f"[WEB {i+1}] {r['title']} — {r['snippet'][:900]}")
                web_sources.append((i+1, r["title"], r["url"]))
        except Exception as e:
            web_snippets.append(f"[WEB ERROR] {e}")
            st.error(f"Web search error: {e}")
            import traceback
            st.text(traceback.format_exc())

    # Build prompt
    sys_prompt = build_system_prompt()
    context_blocks = []
    if doc_snippets:
        context_blocks.append("Document Context:\n" + "\n\n".join(doc_snippets))
    if web_snippets:
        context_blocks.append("Web Context:\n" + "\n\n".join(web_snippets))

    context_str = "\n\n".join(context_blocks).strip()
    content = f"{'Use the context below if relevant.' if context_str else ''}\n\n{context_str}\n\nUser question: {user_query}\n\nRespond concisely. Cite sources as [n] and provide a Sources list."

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                reply = chat_completion(
                    messages=[
                        {"role":"system", "content": sys_prompt},
                        {"role":"user", "content": content}
                    ],
                    api_key=openai_key or os.getenv("OPENAI_API_KEY"),
                    model=model_name,
                    max_tokens=900
                )
            except Exception as e:
                reply = f"LLM error: {e}"
        st.markdown(reply)

        # Append sources (URLs) section if web was used
        if web_sources:
            st.markdown("**Sources**")
            for idx, title, url in web_sources:
                st.markdown(f"[{idx}] {title} — {url}")

    st.session_state.messages.append({"role": "assistant", "content": reply})
