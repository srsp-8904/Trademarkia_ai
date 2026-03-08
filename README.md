# Semantic Search System with Fuzzy Clustering and Semantic Cache

This project implements a lightweight semantic search system using the 20 Newsgroups dataset.

The system uses vector embeddings to represent documents, clusters them using fuzzy clustering, and provides a semantic caching mechanism to avoid recomputing similar queries.

## Features

- SentenceTransformer embeddings for semantic representation
- FAISS vector index for fast similarity search
- Fuzzy clustering using Gaussian Mixture Model (GMM)
- Cluster-aware semantic cache for efficient lookup
- FastAPI service exposing the search and cache functionality

## API Endpoints

### POST /query

Accepts a query and returns the most relevant document.

Example request:
```json
{
  "query": "space exploration"
}
