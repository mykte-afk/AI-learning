from __future__ import annotations

from .config import settings
from .deps import require_openai


SYSTEM_PROMPT = """You are an AI Academy lecture assistant for RAG and Databases for GenAI.
Answer the user's question only from the retrieved context.
If the answer is not fully supported by the context, say what is missing.
Always end with a short Sources section that lists the source filenames you used.
Keep the answer clear and technical."""


def build_context(matches: list[dict]) -> str:
    context_blocks: list[str] = []
    for index, match in enumerate(matches, start=1):
        metadata = match["metadata"]
        context_blocks.append(
            "\n".join(
                [
                    f"[Context {index}]",
                    f"Source: {metadata['source_name']}",
                    f"Type: {metadata['source_type']}",
                    f"Section: {metadata['section']}",
                    f"Chunk Index: {metadata['chunk_index']}",
                    match["text"],
                ]
            )
        )
    return "\n\n".join(context_blocks)


def generate_answer(question: str, matches: list[dict]) -> str:
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is missing. Add it to your .env file before asking questions.")

    require_openai()
    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key)
    context = build_context(matches)
    prompt = f"""Question:
{question}

Retrieved context:
{context}
"""

    response = client.responses.create(
        model=settings.openai_chat_model,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    return response.output_text.strip()
