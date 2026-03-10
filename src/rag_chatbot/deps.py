from __future__ import annotations


def dependency_error(package_name: str, install_hint: str) -> ImportError:
    return ImportError(
        f"Missing dependency '{package_name}'. Install it with: pip install {install_hint}"
    )


def require_openai() -> None:
    try:
        import openai  # noqa: F401
    except ImportError as exc:
        raise dependency_error("openai", "openai") from exc


def require_sentence_transformers() -> None:
    try:
        import sentence_transformers  # noqa: F401
    except ImportError as exc:
        raise dependency_error("sentence-transformers", "sentence-transformers") from exc


def require_chromadb() -> None:
    try:
        import chromadb  # noqa: F401
    except ImportError as exc:
        raise dependency_error("chromadb", "chromadb") from exc


def require_pymupdf() -> None:
    try:
        import fitz  # noqa: F401
    except ImportError as exc:
        raise dependency_error("PyMuPDF", "PyMuPDF") from exc


def require_faster_whisper() -> None:
    try:
        import faster_whisper  # noqa: F401
    except ImportError as exc:
        raise dependency_error("faster-whisper", "faster-whisper") from exc
