from sklearn.datasets import fetch_20newsgroups
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss


def setup_embeddings():

    print("Loading dataset...")
    data = fetch_20newsgroups(remove=('headers', 'footers', 'quotes'))
    documents = data.data[:5000]

    print("Loading embedding model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    print("Generating embeddings...")
    embeddings = model.encode(documents)

    print("Creating FAISS index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    print("Vector index ready")

    return documents, model, embeddings, index