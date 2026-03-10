from __future__ import annotations

from typing import Iterable

from .schemas import DocumentChunk


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _split_paragraphs(text: str) -> list[str]:
    paragraphs = [part.strip() for part in text.replace("\r", "\n").split("\n\n")]
    return [p for p in paragraphs if p]


def chunk_text(
    text: str,
    *,
    source_name: str,
    source_type: str,
    section: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[DocumentChunk]:
    normalized = _normalize_whitespace(text)
    if not normalized:
        return []

    paragraphs = _split_paragraphs(text)
    if not paragraphs:
        paragraphs = [normalized]

    chunks: list[DocumentChunk] = []
    current_parts: list[str] = []
    current_length = 0
    chunk_index = 0

    for paragraph in paragraphs:
        clean = _normalize_whitespace(paragraph)
        if not clean:
            continue

        if len(clean) > chunk_size:
            words = clean.split()
            segment: list[str] = []
            segment_length = 0
            for word in words:
                if segment_length + len(word) + 1 > chunk_size and segment:
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{source_name}:{section}:{chunk_index}",
                            text=" ".join(segment),
                            source_name=source_name,
                            source_type=source_type,
                            section=section,
                            chunk_index=chunk_index,
                        )
                    )
                    chunk_index += 1
                    if chunk_overlap > 0:
                        overlap_words = " ".join(segment)[-chunk_overlap:].split()
                        segment = overlap_words[:] if overlap_words else []
                        segment_length = len(" ".join(segment))
                    else:
                        segment = []
                        segment_length = 0
                segment.append(word)
                segment_length += len(word) + 1

            if segment:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{source_name}:{section}:{chunk_index}",
                        text=" ".join(segment),
                        source_name=source_name,
                        source_type=source_type,
                        section=section,
                        chunk_index=chunk_index,
                    )
                )
                chunk_index += 1
            continue

        projected = current_length + len(clean) + (1 if current_parts else 0)
        if projected > chunk_size and current_parts:
            chunk_text_value = "\n\n".join(current_parts)
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source_name}:{section}:{chunk_index}",
                    text=chunk_text_value,
                    source_name=source_name,
                    source_type=source_type,
                    section=section,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1

            if chunk_overlap > 0:
                overlap_text = chunk_text_value[-chunk_overlap:]
                current_parts = [overlap_text, clean]
                current_length = len(overlap_text) + len(clean)
            else:
                current_parts = [clean]
                current_length = len(clean)
        else:
            current_parts.append(clean)
            current_length = projected

    if current_parts:
        chunks.append(
            DocumentChunk(
                chunk_id=f"{source_name}:{section}:{chunk_index}",
                text="\n\n".join(current_parts),
                source_name=source_name,
                source_type=source_type,
                section=section,
                chunk_index=chunk_index,
            )
        )

    return chunks


def merge_chunk_lists(chunk_sets: Iterable[list[DocumentChunk]]) -> list[DocumentChunk]:
    merged: list[DocumentChunk] = []
    for chunk_set in chunk_sets:
        merged.extend(chunk_set)
    return merged
