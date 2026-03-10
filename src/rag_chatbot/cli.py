from __future__ import annotations

import argparse

from .config import settings
from .deps import (
    require_chromadb,
    require_faster_whisper,
    require_openai,
    require_pymupdf,
    require_sentence_transformers,
)
from .pipeline import answer_question, ingest_pipeline


ASSIGNMENT_TEST_QUESTIONS = [
    "What are the production 'Do's' for RAG?",
    "What is the difference between standard retrieval and the ColPali approach?",
    "Why is hybrid search better than vector-only search?",
]


def command_ingest() -> int:
    chunk_count = ingest_pipeline()
    if chunk_count == 0:
        print("No chunks were created. Add PDF and audio/video files into data/raw before ingesting.")
        return 1

    print(f"Ingestion complete. Stored {chunk_count} chunks in ChromaDB.")
    return 0


def command_ask(question: str) -> int:
    answer, matches = answer_question(question)
    print("\nAnswer:\n")
    print(answer)
    print("\nRetrieved Sources:\n")
    for match in matches:
        metadata = match["metadata"]
        print(
            f"- {metadata['source_name']} ({metadata['source_type']}, {metadata['section']}, chunk {metadata['chunk_index']})"
        )
    return 0


def command_test() -> int:
    output_path = settings.output_dir / "assignment_answers.md"
    lines = ["# Assignment Test Answers", ""]

    for index, question in enumerate(ASSIGNMENT_TEST_QUESTIONS, start=1):
        answer, matches = answer_question(question)
        lines.append(f"## Question {index}")
        lines.append("")
        lines.append(f"**Prompt:** {question}")
        lines.append("")
        lines.append(answer)
        lines.append("")
        lines.append("**Retrieved sources:**")
        lines.append("")
        for match in matches:
            metadata = match["metadata"]
            lines.append(
                f"- {metadata['source_name']} ({metadata['source_type']}, {metadata['section']}, chunk {metadata['chunk_index']})"
            )
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved test answers to {output_path}")
    return 0


def command_check() -> int:
    checks = [
        ("PyMuPDF", require_pymupdf),
        ("faster-whisper", require_faster_whisper),
        ("sentence-transformers", require_sentence_transformers),
        ("chromadb", require_chromadb),
        ("openai", require_openai),
    ]

    failures = 0
    print("Dependency check:\n")
    for label, check in checks:
        try:
            check()
            print(f"[OK] {label}")
        except ImportError as exc:
            failures += 1
            print(f"[MISSING] {label}: {exc}")

    if not settings.openai_api_key:
        failures += 1
        print("[MISSING] OPENAI_API_KEY in .env")
    else:
        print("[OK] OPENAI_API_KEY")

    print("")
    if failures:
        print(f"Check finished with {failures} issue(s).")
        return 1

    print("All required dependencies are available.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI Academy advanced RAG assignment CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("ingest", help="Extract, transcribe, chunk, embed, and store the knowledge base")

    ask_parser = subparsers.add_parser("ask", help="Ask a question against the ingested knowledge base")
    ask_parser.add_argument("question", type=str, help="Question to ask the chatbot")

    subparsers.add_parser("test", help="Run the assignment test questions and save the answers")
    subparsers.add_parser("check", help="Verify Python dependencies and API key configuration")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "ingest":
        return command_ingest()
    if args.command == "ask":
        return command_ask(args.question)
    if args.command == "test":
        return command_test()
    if args.command == "check":
        return command_check()
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
