# Week 6 Assessment — Embeddings + Vector Databases

A runnable Python project covering the four tasks in `Week6_Assessment.pdf`:
1. Embeddings, cosine similarity, semantic search, duplicate detection and K-Means.
2. Document extraction, three chunking methods, metadata, stable IDs and re-indexing.
3. FAISS exact-vs-HNSW experiment and Qdrant storage/search/upsert/delete.
4. FastAPI search API, health/upload endpoints, API-key protection, retrieval metrics and tests.

## 1. Setup (Windows PowerShell)

```powershell
cd "C:\YOHO\TRAINING\VECTOR DATABASE\week6 assessment"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

The default project uses a local `sentence-transformers/all-MiniLM-L6-v2` embedding model.
The first run downloads the model, so internet access is needed once. No API key is needed for
the default local workflow.

## 2. Run each task

```powershell
# Task 1
python -m src.task1_embeddings

# Task 2 (uses the five sample documents in data/documents)
python -m src.task2_chunking

# Task 3 (Qdrant + FAISS)
python -m src.task3_vector_db

# Build/rebuild the local Qdrant index used by the API
python -m src.build_index

# Task 4 evaluation
python -m src.evaluate
```

## 3. Start the API

```powershell
uvicorn src.api:app --reload
```

Open `http://127.0.0.1:8000/docs`.

Example search request:
```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/search" `
  -Headers @{"X-API-Key"="change-this-key"} `
  -ContentType "application/json" `
  -Body '{"query":"How do employees request leave?","top_k":5}'
```

Health check:
```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Upload/index documents:
```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/documents" `
  -Headers @{"X-API-Key"="change-this-key"} `
  -Form @{files=Get-Item ".\data\documents\leave_policy.txt"}
```

## 4. Run tests

```powershell
pytest -q
```

## Notes / honest reporting

- Task 1 compares local embeddings with an optional OpenAI-compatible embedding API. Configure
  `EMBEDDING_API_KEY`, `EMBEDDING_API_BASE` and `EMBEDDING_API_MODEL` in `.env` to run that part.
  The project does not silently substitute fabricated API results.
- Qdrant is run locally in persistent mode under `storage/qdrant`. HNSW is configured on the
  collection. The script prints the actual collection/index status and filtered search results.
- FAISS and timing results depend on your computer. The assessment's numbers are examples, not
  guaranteed outputs.
- The 5 sample documents are practice data created for this project. Replace/add your own
  policies/manuals in `data/documents` for your final demonstration.
- `data/evaluation_queries.json` contains 15 sample queries with expected source/page labels.
  Update labels to match your own documents before reporting evaluation scores.
- Keep `.env`, API keys, virtual environments, generated indexes and personal documents out of Git.
