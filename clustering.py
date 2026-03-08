from sklearn.mixture import GaussianMixture
import numpy as np


def build_fuzzy_clusters(embeddings, n_clusters=15):

    print("Running GMM clustering...")

    gmm = GaussianMixture(
        n_components=n_clusters,
        random_state=42
    )

    # Train the model
    gmm.fit(embeddings)

    # Get probability distribution of clusters
    cluster_probs = gmm.predict_proba(embeddings)

    # Pick the cluster with highest probability
    dominant_clusters = np.argmax(cluster_probs, axis=1)

    print("Clusters created")

    return gmm, cluster_probs, dominant_clusters