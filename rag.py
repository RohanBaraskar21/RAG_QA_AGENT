import os
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path
from utils import load_documents, chunk_text

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
STORE_DIR = os.getenv("RAG_STORE_DIR", ".rag_store")

@dataclass
class DocChunk:
    text: str
    source: str
    page: int

class RAGIndex:
    def __init__(self, store_name: str = "default"):
        self.model = SentenceTransformer(EMBED_MODEL_NAME)
        self.index = None
        self.meta: List[DocChunk] = []
        self.store_path = Path(STORE_DIR)
        self.store_path.mkdir(exist_ok=True, parents=True)
        self.name = store_name

    def _embed(self, texts: List[str]) -> np.ndarray:
        embs = self.model.encode(texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=True)
        return embs.astype("float32")

    def build_from_files(self, files: List[Tuple[str, bytes]]) -> None:
        chunks: List[DocChunk] = []
        for filename, raw in files:
            docs = load_documents(filename, raw)
            for d in docs:
                for piece in chunk_text(d["text"]):
                    chunks.append(DocChunk(text=piece, source=d["source"], page=d["page"]))
        if not chunks:
            return
        self.meta = chunks
        mat = self._embed([c.text for c in chunks])
        self.index = faiss.IndexFlatIP(mat.shape[1])
        self.index.add(mat)

    def is_ready(self) -> bool:
        return self.index is not None and len(self.meta) > 0

    def search(self, query: str, k: int = 5) -> List[DocChunk]:
        if not self.is_ready():
            return []
        q = self._embed([query])
        scores, ids = self.index.search(q, min(k, len(self.meta)))
        hits = []
        for i in ids[0]:
            if i == -1:
                continue
            hits.append(self.meta[i])
        return hits
