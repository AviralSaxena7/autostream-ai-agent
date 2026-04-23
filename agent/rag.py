"""
rag.py — Local RAG pipeline backed by FAISS + LangChain embeddings.

On first import the module:
1. Loads data/rag_data.json
2. Splits each entry into a LangChain Document
3. Builds a FAISS index using the configured embeddings provider

At query time:
- Performs similarity search (top-k = 3)
- Returns the retrieved context so the graph node can feed it to the LLM
"""

import json
import os
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from agent.config import get_embeddings

# ---------------------------------------------------------------------------
# Module-level cache so we build the index only once
# ---------------------------------------------------------------------------
_vectorstore: Optional[FAISS] = None


def _data_path() -> Path:
    """Resolve the knowledge-base JSON relative to the project root."""
    return Path(__file__).resolve().parent.parent / "data" / "rag_data.json"


def _load_documents() -> List[Document]:
    """Read the JSON knowledge base and convert to LangChain Documents."""
    path = _data_path()
    if not path.exists():
        raise FileNotFoundError(f"Knowledge base not found at {path}")

    with open(path, "r", encoding="utf-8") as f:
        entries = json.load(f)

    docs: List[Document] = []
    for entry in entries:
        docs.append(
            Document(
                page_content=entry["content"],
                metadata={"topic": entry["topic"]},
            )
        )
    return docs


def get_vectorstore() -> FAISS:
    """Return (and lazily build) the FAISS vector store."""
    global _vectorstore
    if _vectorstore is None:
        docs = _load_documents()
        embeddings = get_embeddings()
        _vectorstore = FAISS.from_documents(docs, embeddings)
        print("[RAG] Vector store built with", len(docs), "documents.")
    return _vectorstore


def retrieve(query: str, top_k: int = 3) -> str:
    """Similarity-search the knowledge base and return concatenated context."""
    vs = get_vectorstore()
    results = vs.similarity_search(query, k=top_k)
    if not results:
        return "No relevant information found in the knowledge base."
    context_parts = []
    for i, doc in enumerate(results, 1):
        context_parts.append(f"[{doc.metadata.get('topic', 'Info')}]\n{doc.page_content}")
    return "\n\n".join(context_parts)
