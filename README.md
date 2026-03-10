# Advanced RAG Assignment

This repository contains a complete Python RAG chatbot for the AI Academy "Assignment for Engineers (Advanced)" task. It ingests lecture slides from PDF files, transcribes lecture recordings from audio or video files, chunks the extracted text, stores embeddings in ChromaDB, retrieves the most relevant chunks for a question, and uses an LLM to produce a final answer with source citations.

## What is included

- PDF text extraction with PyMuPDF
- Audio and video transcription with `faster-whisper`
- Semantic-friendly chunking with overlap
- Local vector store with ChromaDB
- Local embedding model via `sentence-transformers`
- Answer generation through the OpenAI API
- A CLI for ingesting data, asking questions, and running the required assignment test prompts
- A sample reflection and output log template for submission

## Project structure

```text
.
|-- data/
|   |-- raw/
|   |   |-- audio/
|   |   `-- pdfs/
|   `-- processed/
|-- chroma_db/
|-- outputs/
|-- src/rag_chatbot/
|-- requirements.txt
`-- README.md
```

## 1. Set up Python

Install Python 3.11 or newer, then create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If `python` is not available on your machine, install it from [python.org](https://www.python.org/downloads/windows/) and reopen the terminal.

## 2. Configure environment variables

Copy the example file and fill in your API key:

```powershell
Copy-Item .env.example .env
```

Required:

- `OPENAI_API_KEY`

Useful defaults are already provided for the remaining values.

## 3. Add your course materials

Put the AI Academy files here:

- PDF slides in `data/raw/pdfs/`
- Lecture recordings in `data/raw/audio/`

Supported media extensions:

- PDFs: `.pdf`
- Audio/video: `.mp3`, `.wav`, `.m4a`, `.mp4`, `.mpeg`, `.mpga`

## 4. Build the knowledge base

```powershell
python -m src.rag_chatbot.cli ingest
```

This will:

1. Extract text from the PDFs
2. Transcribe the lecture recordings
3. Chunk both sources
4. Compute embeddings
5. Store everything in ChromaDB
6. Save a processed chunk export to `data/processed/chunks.jsonl`

## 5. Ask the chatbot questions

Single question:

```powershell
python -m src.rag_chatbot.cli ask "What are the production 'Do''s' for RAG?"
```

Run the assignment test set and save the answers:

```powershell
python -m src.rag_chatbot.cli test
```

The test output will be written to `outputs/assignment_answers.md`.

## Example questions

- What are the production "Do's" for RAG?
- What is the difference between standard retrieval and the ColPali approach?
- Why is hybrid search better than vector-only search?

## Submission checklist

- Push this repository to GitHub
- Include the populated `outputs/assignment_answers.md`
- Keep `requirements.txt` in the repo root
- Update `reflection.md` with your own final reflections after you run the pipeline on the real lecture files

## Notes

- ChromaDB is used because it is easy to run locally with no extra infrastructure.
- `sentence-transformers/all-MiniLM-L6-v2` is a good lightweight default embedding model for a homework project.
- `faster-whisper` works with audio and most video files directly, so MP4 lecture recordings are supported.
