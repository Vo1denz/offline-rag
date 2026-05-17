# Simple Offline RAG with Ollama

This is a small Python RAG system that runs locally with:

- Ollama embedding model: `nomic-embed-text`
- Ollama LLM model: `phi3:mini`
- Python packages: `faiss-cpu`, `numpy`, `pypdf`, `ollama`

No code in this project downloads models or Python dependencies. Install those on the target machine before running.

## Offline Machine Setup

Install Ollama, then pull the models while the machine still has access to the model files:

```powershell
ollama pull nomic-embed-text
ollama pull phi3:mini
```

Install Python dependencies:

```powershell
pip install faiss-cpu numpy pypdf ollama
```

If the target machine has no internet, copy the Python wheels/packages and Ollama model files to it using your normal offline transfer process.

## Usage

Start Ollama:

```powershell
ollama serve
```

Put your `.pdf`, `.txt`, or `.md` files in a folder, for example `docs`.

Create the FAISS vector store:

```powershell
python rag.py ingest docs
```

Ask a question:

```powershell
python rag.py ask "What is this document about?"
```

Start an interactive chat:

```powershell
python rag.py chat
```

Show retrieved chunks without generating an answer:

```powershell
python rag.py retrieve "your search question"
```

## Files Created at Runtime

By default, ingestion creates a `vector_store` folder containing:

- `index.faiss`: FAISS vector index
- `chunks.json`: chunk text and source metadata
- `config.json`: model and index information

You can use a different store path:

```powershell
python rag.py --store my_store ingest docs
python rag.py --store my_store ask "What are the key points?"
```

## Notes

- The first `ingest` can take time because every chunk is embedded through Ollama.
- The code uses cosine similarity by normalizing embeddings and searching with FAISS inner product.
- Answers are instructed to use only retrieved context. If the information is not in the indexed documents, the model should say it does not know.
