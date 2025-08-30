# AI Agent: Document Q&A + Web Search (Streamlit)

An all-in-one, **ready-to-run** Streamlit app where you can:
- Upload documents (PDF/TXT/MD). The agent builds a vector index and answers questions using RAG.
- Toggle **Web Search** to let the agent fetch and cite the latest info from the internet.
- Combine both: the model uses retrieved doc chunks + web snippets to answer with citations.
- Bring your own keys: **OpenAI** for the LLM and **Tavily** for web search.

---

## ✨ Features

- Streamlit chat UI (`st.chat_message`) with conversation history
- RAG pipeline using **FAISS** + **SentenceTransformers** (`all-MiniLM-L6-v2`) — runs locally (no embedding API needed)
- PDF/TXT/MD loaders (PyPDF2 for PDFs)
- Web search via **Tavily** (fast, developer-friendly) with URL citations
- Clean, modular code: `app.py`, `rag.py`, `websearch.py`, `llm.py`, `utils.py`
- Sensible token/context windowing and source attribution

---

## 🧰 Requirements

- Python 3.10+ recommended
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

- Environment variables (either via terminal or `.env` file in project root):
  ```bash
  export OPENAI_API_KEY="sk-..."
  export TAVILY_API_KEY="tvly-..."
  # Optional: choose model (or use UI)
  export OPENAI_MODEL="gpt-4o-mini"
  ```

> You can also paste keys directly in the Streamlit sidebar. Keys entered in the sidebar override environment variables **for the current session only**.

---

## ▶️ Run

```bash
streamlit run app.py
```

Then open the local URL shown in your terminal.

---

## 🗂️ Supported documents

- `.pdf`, `.txt`, `.md`
- For other formats (DOCX, PPTX, HTML), convert to PDF/TXT/MD before upload (or extend `utils.py` with a loader).

---

## 🔐 Notes on privacy

- Your uploaded documents are indexed locally in a FAISS store under `.rag_store/` (created next to where you run the app).
- Web search sends your query to Tavily's API; the LLM call is sent to OpenAI.

---

## 🧱 Project structure

```
.
├── app.py
├── rag.py
├── websearch.py
├── llm.py
├── utils.py
├── requirements.txt
└── README.md
```

---

## 🧪 Quick test

1) Launch the app.
2) Upload a PDF (e.g., a user guide).
3) Ask: *"Summarize the main points and cite page numbers."*
4) Toggle **Use Web Search** and ask: *"What's changed in 2024/2025 for this topic? Provide links."*

---

## ⚙️ Customize

- Swap the embedding model in `rag.py` if you prefer a different SentenceTransformers checkpoint.
- Change LLM in `llm.py` by editing `DEFAULT_MODEL`. The UI also exposes this.

---

## Example UI
![alt text](image-1.png)


---

## 📝 License

MIT

---

Created by Rohan Baraskar
