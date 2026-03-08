from fastapi import FastAPI
from clustering import build_fuzzy_clusters
from sentence_transformers import SentenceTransformer
from sklearn.datasets import fetch_20newsgroups
import numpy as np
import faiss

from cache import SemanticCache

app = FastAPI()

print("Loading dataset...")
data = fetch_20newsgroups(remove=('headers', 'footers', 'quotes'))
documents = data.data[:5000]

print("Loading embedding model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

print("Generating embeddings...")
embeddings = model.encode(documents)

print("Building FAISS vector index...")
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

print("Building fuzzy clusters...")
gmm_model, cluster_probs, dominant_clusters = build_fuzzy_clusters(embeddings)

print("System ready")

cache = SemanticCache()


@app.post("/query")
def query_api(data: dict):

    query = data["query"]

    # Convert query to embedding
    query_embedding = model.encode([query])[0]

    # Predict cluster for the query
    query_cluster_probs = gmm_model.predict_proba([query_embedding])
    dominant_cluster = int(np.argmax(query_cluster_probs))

    # Check semantic cache (cluster-aware)
    item, sim = cache.search(query_embedding, dominant_cluster)

    if item:
        return {
            "query": query,
            "cache_hit": True,
            "matched_query": item["query"],
            "similarity_score": float(sim),
            "result": item["result"],
            "dominant_cluster": item["cluster"]
        }

    # Search FAISS vector index
    D, I = index.search(np.array([query_embedding]), 1)
    result = documents[I[0][0]]

    # Store result in cache
    cache.add(query, query_embedding, result, dominant_cluster)

    return {
        "query": query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": result,
        "dominant_cluster": dominant_cluster
    }


@app.get("/cache/stats")
def cache_stats():
    return cache.stats()


@app.delete("/cache")
def clear_cache():
    cache.clear()
    return {"message": "cache cleared"}