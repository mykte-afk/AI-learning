from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    openai_api_key: str = Field(default="")
    openai_chat_model: str = Field(default="gpt-4o-mini")
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    whisper_model: str = Field(default="small")
    chunk_size: int = Field(default=900)
    chunk_overlap: int = Field(default=180)
    top_k: int = Field(default=5)

    raw_pdf_dir: Path = Field(default=ROOT_DIR / "data" / "raw" / "pdfs")
    raw_audio_dir: Path = Field(default=ROOT_DIR / "data" / "raw" / "audio")
    processed_dir: Path = Field(default=ROOT_DIR / "data" / "processed")
    chroma_dir: Path = Field(default=ROOT_DIR / "chroma_db")
    output_dir: Path = Field(default=ROOT_DIR / "outputs")

    collection_name: str = Field(default="ai_academy_rag")


settings = Settings()
