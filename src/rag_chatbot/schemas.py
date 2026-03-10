from dataclasses import dataclass


@dataclass(slots=True)
class DocumentChunk:
    chunk_id: str
    text: str
    source_name: str
    source_type: str
    section: str
    chunk_index: int
