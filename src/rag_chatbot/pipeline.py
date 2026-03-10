from __future__ import annotations

from .config import settings
from .ingest import build_chunks, ensure_directories


def ingest_pipeline() -> int:
    ensure_directories()

    chunks = build_chunks()
    if not chunks:
        return 0

    from .embeddings import EmbeddingService
    from .vector_store import VectorStore

    embedding_service = EmbeddingService()
    embeddings = embedding_service.embed_documents([chunk.text for chunk in chunks])

    vector_store = VectorStore()
    vector_store.reset()
    vector_store.upsert_chunks(chunks, embeddings)
    return len(chunks)


def answer_question(question: str) -> tuple[str, list[dict]]:
    from .answering import generate_answer
    from .embeddings import EmbeddingService
    from .vector_store import VectorStore

    embedding_service = EmbeddingService()
    vector_store = VectorStore()

    query_embedding = embedding_service.embed_query(question)
    matches = vector_store.query(query_embedding, settings.top_k)
    if not matches:
        return "No matching context was found in the vector database.", []

    answer = generate_answer(question, matches)
    return answer, matches
