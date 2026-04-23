"""
config.py — LLM and Embeddings provider configuration.

Uses Groq for the LLM (fast inference with LLaMA 3.1) and
HuggingFace sentence-transformers for local embeddings (no API needed).
"""

import os
from dotenv import load_dotenv

load_dotenv()


def get_llm():
    """Return a Groq-backed ChatModel (LLaMA 3.1 8B Instant)."""
    from langchain_groq import ChatGroq
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.3,
        api_key=os.getenv("GROQ_API_KEY"),
    )


def get_embeddings():
    """Return local HuggingFace embeddings — runs fully offline, no API key needed."""
    from langchain_community.embeddings import HuggingFaceEmbeddings
    import warnings
    warnings.filterwarnings("ignore", message=".*HuggingFaceEmbeddings.*deprecated.*")
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
