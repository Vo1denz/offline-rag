from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import faiss
import numpy as np
import ollama
from pypdf import PdfReader


EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "phi3:mini"
DEFAULT_STORE = "vector_store"
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@dataclass
class Chunk:
    text: str
    source: str
    page: int | None = None
    chunk_id: int | None = None


class OllamaRag:
    def __init__(
        self,
        store_dir: str | Path = DEFAULT_STORE,
        embed_model: str = EMBED_MODEL,
        llm_model: str = LLM_MODEL,
        ollama_host: str | None = None,
    ) -> None:
        self.store_dir = Path(store_dir)
        self.embed_model = embed_model
        self.llm_model = llm_model
        self.client = ollama.Client(host=ollama_host) if ollama_host else ollama.Client()
        self.index_path = self.store_dir / "index.faiss"
        self.chunks_path = self.store_dir / "chunks.json"
        self.config_path = self.store_dir / "config.json"

    def ingest(
        self,
        paths: Iterable[str | Path],
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        documents = list(load_documents(paths))
        if not documents:
            raise SystemExit("No supported files found. Add .pdf, .txt, or .md files.")

        chunks: list[Chunk] = []
        for document in documents:
            for chunk_text in split_text(document.text, chunk_size, chunk_overlap):
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        source=document.source,
                        page=document.page,
                        chunk_id=len(chunks),
                    )
                )

        print(f"Embedding {len(chunks)} chunks with {self.embed_model}...")
        embeddings = self.embed_texts([chunk.text for chunk in chunks])
        embeddings = normalize(embeddings)

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

        self.store_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_path))
        self.chunks_path.write_text(
            json.dumps([asdict(chunk) for chunk in chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.config_path.write_text(
            json.dumps(
                {
                    "embed_model": self.embed_model,
                    "llm_model": self.llm_model,
                    "chunk_count": len(chunks),
                    "embedding_dim": int(embeddings.shape[1]),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved vector store to {self.store_dir}")

    def ask(
        self,
        question: str,
        top_k: int = 4,
        temperature: float = 0.1,
    ) -> str:
        index, chunks = self.load_store()
        query_embedding = normalize(self.embed_texts([question]))
        scores, indexes = index.search(query_embedding, top_k)

        matches: list[tuple[float, Chunk]] = []
        for score, chunk_index in zip(scores[0], indexes[0]):
            if chunk_index < 0:
                continue
            matches.append((float(score), chunks[int(chunk_index)]))

        context = format_context(matches)
        prompt = build_prompt(question, context)
        response = self.client.chat(
            model=self.llm_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a careful RAG assistant. Answer only from the provided "
                        "context. If the answer is not present, say you do not know."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            options={"temperature": temperature},
        )

        answer = response.get("message", {}).get("content", "").strip()
        if not answer:
            answer = response.get("response", "").strip()
        return answer

    def retrieve(self, question: str, top_k: int = 4) -> list[tuple[float, Chunk]]:
        index, chunks = self.load_store()
        query_embedding = normalize(self.embed_texts([question]))
        scores, indexes = index.search(query_embedding, top_k)
        results: list[tuple[float, Chunk]] = []
        for score, chunk_index in zip(scores[0], indexes[0]):
            if chunk_index >= 0:
                results.append((float(score), chunks[int(chunk_index)]))
        return results

    def load_store(self) -> tuple[faiss.Index, list[Chunk]]:
        if not self.index_path.exists() or not self.chunks_path.exists():
            raise SystemExit(
                f"No vector store found in {self.store_dir}. Run ingest first."
            )

        index = faiss.read_index(str(self.index_path))
        raw_chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
        chunks = [Chunk(**item) for item in raw_chunks]
        return index, chunks

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        embeddings = [self.embed_one(text) for text in texts]
        return np.array(embeddings, dtype="float32")

    def embed_one(self, text: str) -> list[float]:
        response = self.client.embeddings(model=self.embed_model, prompt=text)
        embedding = response.get("embedding")
        if not embedding:
            raise RuntimeError(
                "Ollama did not return an embedding. Check that the model is pulled "
                f"and Ollama is running: ollama pull {self.embed_model}"
            )
        return embedding


@dataclass
class Document:
    text: str
    source: str
    page: int | None = None


def load_documents(paths: Iterable[str | Path]) -> Iterable[Document]:
    for input_path in paths:
        path = Path(input_path)
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                yield from load_file(child)
        else:
            yield from load_file(path)


def load_file(path: Path) -> Iterable[Document]:
    if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return

    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                yield Document(text=text, source=str(path), page=page_number)
        return

    text = path.read_text(encoding="utf-8", errors="ignore")
    if text.strip():
        yield Document(text=text, source=str(path), page=None)


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> Iterable[str]:
    clean_text = " ".join(text.split())
    if not clean_text:
        return
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    start = 0
    while start < len(clean_text):
        end = min(start + chunk_size, len(clean_text))
        if end < len(clean_text):
            boundary = clean_text.rfind(" ", start, end)
            if boundary > start + chunk_size // 2:
                end = boundary
        chunk = clean_text[start:end].strip()
        if chunk:
            yield chunk
        if end >= len(clean_text):
            break
        start = max(0, end - chunk_overlap)


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype("float32")


def format_context(matches: list[tuple[float, Chunk]]) -> str:
    blocks = []
    for rank, (score, chunk) in enumerate(matches, start=1):
        page = f", page {chunk.page}" if chunk.page is not None else ""
        blocks.append(
            f"[{rank}] Source: {chunk.source}{page} | similarity: {score:.3f}\n"
            f"{chunk.text}"
        )
    return "\n\n".join(blocks)


def build_prompt(question: str, context: str) -> str:
    return f"""Use the context below to answer the question.

Context:
{context}

Question:
{question}

Answer with a concise response. Include source filenames when useful."""


def command_ingest(args: argparse.Namespace) -> None:
    rag = OllamaRag(
        store_dir=args.store,
        embed_model=args.embed_model,
        llm_model=args.llm_model,
        ollama_host=args.ollama_host,
    )
    rag.ingest(args.paths, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)


def command_ask(args: argparse.Namespace) -> None:
    rag = OllamaRag(
        store_dir=args.store,
        embed_model=args.embed_model,
        llm_model=args.llm_model,
        ollama_host=args.ollama_host,
    )
    print(rag.ask(args.question, top_k=args.top_k, temperature=args.temperature))


def command_retrieve(args: argparse.Namespace) -> None:
    rag = OllamaRag(
        store_dir=args.store,
        embed_model=args.embed_model,
        llm_model=args.llm_model,
        ollama_host=args.ollama_host,
    )
    for rank, (score, chunk) in enumerate(rag.retrieve(args.question, args.top_k), start=1):
        page = f", page {chunk.page}" if chunk.page is not None else ""
        print(f"\n[{rank}] {chunk.source}{page} | similarity: {score:.3f}")
        print(chunk.text[:1000])


def command_chat(args: argparse.Namespace) -> None:
    rag = OllamaRag(
        store_dir=args.store,
        embed_model=args.embed_model,
        llm_model=args.llm_model,
        ollama_host=args.ollama_host,
    )
    print("Ask questions about your indexed documents. Type 'exit' to quit.")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question.lower() in {"exit", "quit"}:
            return
        if not question:
            continue
        print()
        print(rag.ask(question, top_k=args.top_k, temperature=args.temperature))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Simple offline RAG with Ollama and FAISS")
    parser.add_argument("--store", default=DEFAULT_STORE, help="Vector store directory")
    parser.add_argument("--embed-model", default=EMBED_MODEL, help="Ollama embedding model")
    parser.add_argument("--llm-model", default=LLM_MODEL, help="Ollama chat model")
    parser.add_argument(
        "--ollama-host",
        default=os.environ.get("OLLAMA_HOST"),
        help="Optional Ollama host, for example http://localhost:11434",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Index PDF, TXT, and Markdown files")
    ingest.add_argument("paths", nargs="+", help="Files or folders to ingest")
    ingest.add_argument("--chunk-size", type=int, default=1000)
    ingest.add_argument("--chunk-overlap", type=int, default=200)
    ingest.set_defaults(func=command_ingest)

    ask = subparsers.add_parser("ask", help="Ask one question")
    ask.add_argument("question", help="Question to answer")
    ask.add_argument("--top-k", type=int, default=4)
    ask.add_argument("--temperature", type=float, default=0.1)
    ask.set_defaults(func=command_ask)

    retrieve = subparsers.add_parser("retrieve", help="Show matching chunks only")
    retrieve.add_argument("question", help="Question to search for")
    retrieve.add_argument("--top-k", type=int, default=4)
    retrieve.set_defaults(func=command_retrieve)

    chat = subparsers.add_parser("chat", help="Interactive question-answer loop")
    chat.add_argument("--top-k", type=int, default=4)
    chat.add_argument("--temperature", type=float, default=0.1)
    chat.set_defaults(func=command_chat)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except ollama.ResponseError as error:
        print(f"Ollama error: {error}", file=sys.stderr)
        print(
            "Make sure Ollama is running and these models are available:\n"
            f"  ollama pull {EMBED_MODEL}\n"
            f"  ollama pull {LLM_MODEL}",
            file=sys.stderr,
        )
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
