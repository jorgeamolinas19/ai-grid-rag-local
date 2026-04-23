from __future__ import annotations

from config import RAGSettings
from rag_core import DEFAULT_DOCUMENT, LocalRAG, load_chunks


def create_rag(settings: RAGSettings | None = None):
    settings = settings or RAGSettings()
    chunks = load_chunks(DEFAULT_DOCUMENT)
    if settings.backend == "local":
        return LocalRAG(chunks), settings
    if settings.backend == "aws":
        from aws_rag import AwsBedrockOpenSearchRAG

        return AwsBedrockOpenSearchRAG(chunks, settings), settings
    raise RuntimeError(f"Unsupported RAG_BACKEND '{settings.backend}'. Use 'local' or 'aws'.")
