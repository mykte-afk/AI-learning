from __future__ import annotations

import json
from pathlib import Path

from .chunking import chunk_text, merge_chunk_lists
from .config import settings
from .deps import require_faster_whisper, require_pymupdf
from .schemas import DocumentChunk


SUPPORTED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".mp4", ".mpeg", ".mpga"}


def ensure_directories() -> None:
    settings.raw_pdf_dir.mkdir(parents=True, exist_ok=True)
    settings.raw_audio_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    (settings.processed_dir / "transcripts").mkdir(parents=True, exist_ok=True)
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    settings.output_dir.mkdir(parents=True, exist_ok=True)


def extract_text_from_pdf(pdf_path: Path) -> str:
    require_pymupdf()
    import fitz

    doc = fitz.open(pdf_path)
    pages: list[str] = []
    for index, page in enumerate(doc):
        text = page.get_text("text").strip()
        if text:
            pages.append(f"[Page {index + 1}]\n{text}")
    doc.close()
    return "\n\n".join(pages)


def transcribe_media_file(media_path: Path) -> str:
    transcript_path = settings.processed_dir / "transcripts" / f"{media_path.stem}.txt"
    if transcript_path.exists():
        print(f"Using cached transcript: {transcript_path.name}")
        return transcript_path.read_text(encoding="utf-8")

    print(f"Transcribing: {media_path.name}")
    require_faster_whisper()
    from faster_whisper import WhisperModel

    model = WhisperModel(settings.whisper_model, device="cpu", compute_type="int8")
    segments, info = model.transcribe(str(media_path), beam_size=5, vad_filter=True)

    transcript_lines: list[str] = [f"[Language: {info.language}]"]
    for segment in segments:
        transcript_lines.append(
            f"[{segment.start:0.2f}s - {segment.end:0.2f}s] {segment.text.strip()}"
        )
    transcript = "\n".join(transcript_lines)
    transcript_path.write_text(transcript, encoding="utf-8")
    print(f"Saved transcript: {transcript_path.name}")
    return transcript


def build_chunks() -> list[DocumentChunk]:
    ensure_directories()

    all_chunks: list[list[DocumentChunk]] = []

    for pdf_path in sorted(settings.raw_pdf_dir.glob("*.pdf")):
        print(f"Extracting PDF text: {pdf_path.name}")
        extracted = extract_text_from_pdf(pdf_path)
        if extracted.strip():
            all_chunks.append(
                chunk_text(
                    extracted,
                    source_name=pdf_path.name,
                    source_type="pdf",
                    section="slides",
                    chunk_size=settings.chunk_size,
                    chunk_overlap=settings.chunk_overlap,
                )
            )

    for media_path in sorted(settings.raw_audio_dir.iterdir()):
        if media_path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            continue
        transcript = transcribe_media_file(media_path)
        if transcript.strip():
            all_chunks.append(
                chunk_text(
                    transcript,
                    source_name=media_path.name,
                    source_type="audio",
                    section="transcript",
                    chunk_size=settings.chunk_size,
                    chunk_overlap=settings.chunk_overlap,
                )
            )

    merged = merge_chunk_lists(all_chunks)
    write_chunks_jsonl(merged, settings.processed_dir / "chunks.jsonl")
    return merged


def write_chunks_jsonl(chunks: list[DocumentChunk], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(
                json.dumps(
                    {
                        "chunk_id": chunk.chunk_id,
                        "text": chunk.text,
                        "source_name": chunk.source_name,
                        "source_type": chunk.source_type,
                        "section": chunk.section,
                        "chunk_index": chunk.chunk_index,
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )
