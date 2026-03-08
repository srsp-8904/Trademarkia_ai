from sklearn.metrics.pairwise import cosine_similarity


class SemanticCache:

    def __init__(self, threshold=0.85):

        # Cache stored by cluster
        self.cache = {}

        self.threshold = threshold

        self.hit_count = 0
        self.miss_count = 0


    def search(self, query_embedding, cluster):

        # If cluster not in cache → immediate miss
        if cluster not in self.cache:
            self.miss_count += 1
            return None, None

        # Search only inside that cluster
        for item in self.cache[cluster]:

            sim = cosine_similarity(
                [query_embedding],
                [item["embedding"]]
            )[0][0]

            if sim > self.threshold:

                self.hit_count += 1

                return item, sim

        self.miss_count += 1
        return None, None


    def add(self, query, embedding, result, cluster):

        # Create cluster bucket if not present
        if cluster not in self.cache:
            self.cache[cluster] = []

        self.cache[cluster].append({
            "query": query,
            "embedding": embedding,
            "result": result,
            "cluster": cluster
        })


    def stats(self):

        total = self.hit_count + self.miss_count

        hit_rate = self.hit_count / total if total else 0

        total_entries = sum(len(v) for v in self.cache.values())

        return {
            "total_entries": total_entries,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": hit_rate
        }


    def clear(self):

        self.cache = {}

        self.hit_count = 0
        self.miss_count = 0