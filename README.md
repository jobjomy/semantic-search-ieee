# AI-Powered Semantic Search with Live X Data

Semantic search over live X (Twitter) posts using **Sentence-BERT embeddings** and a **FAISS** vector index, served with **Streamlit**. Instead of keyword matching, documents and queries are embedded into a shared vector space and ranked by cosine similarity, so results match by *meaning*.

Companion implementation for the IEEE conference paper:

> **Semantic Information Retrieval using Transformer-based Embeddings and Vector Similarity Search**
> 2025 7th International Conference on Innovative Data Communication Technologies and Application (ICIDCA), Coimbatore, India.
> DOI: [10.1109/ICIDCA66325.2025.11280585](https://doi.org/10.1109/ICIDCA66325.2025.11280585) · [IEEE Xplore](https://ieeexplore.ieee.org/document/11280585)

## How it works

1. Fetch recent posts for a query from the X API (falls back to a bundled 267-document corpus when the API is unavailable or rate-limited).
2. Encode documents with `all-MiniLM-L6-v2` (384-dimensional Sentence-BERT embeddings, L2-normalized).
3. Index embeddings in FAISS (`IndexFlatIP`; inner product on normalized vectors = cosine similarity).
4. Encode the query, retrieve the top-k nearest documents, and display them with similarity scores.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Optional live X data — set credentials as environment variables (never hard-code them):

```bash
export X_API_KEY=...
export X_API_SECRET=...
export X_ACCESS_TOKEN=...
export X_ACCESS_TOKEN_SECRET=...
export X_BEARER_TOKEN=...
```

Without credentials the app runs fully offline on the fallback corpus.

## Tech stack

Python · Sentence-Transformers (Sentence-BERT) · FAISS · Streamlit · Tweepy (X API)

## Author

**Job Jomy** — AI/ML Engineer · [GitHub](https://github.com/jobjomy) · [LinkedIn](https://linkedin.com/in/job-jomy-155a83282)
