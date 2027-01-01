import json
import numpy as np

from embeddings import VECTOR_DIR, embed_texts

try:
    import faiss
except (ImportError, OSError):
    faiss = None


class VectorRetriever:

    def __init__(self):

        chunks_path = VECTOR_DIR / "chunks.json"
        vectors_path = VECTOR_DIR / "vectors.npy"

        with open(chunks_path, "r", encoding="utf-8") as file:
            self.chunks = json.load(file)

        self.vectors = np.ascontiguousarray(
            np.load(vectors_path, allow_pickle=False),
            dtype=np.float32
        )

        if self.vectors.ndim != 2:
            raise ValueError("Invalid vector matrix.")

        if len(self.chunks) != len(self.vectors):
            raise ValueError("Chunks and vectors do not match.")

        if not self.chunks:
            raise ValueError("Vector store is empty.")

        self.index = None

        if faiss is not None:

            dimensions = self.vectors.shape[1]

            self.index = faiss.IndexFlatIP(dimensions)

            self.index.add(self.vectors)

            self.backend = "FAISS"

        else:

            self.backend = "NumPy"


    def search(self, question, top_k=3):

        question = question.strip()

        if not question or top_k <= 0:
            return []

        query_vector = np.ascontiguousarray(
            embed_texts(
                [question],
                prefix="search_query"
            ),
            dtype=np.float32
        )

        if query_vector.shape[1] != self.vectors.shape[1]:
            raise ValueError("Embedding dimensions do not match.")

        if self.index is not None:

            scores, indices = self.index.search(
                query_vector,
                len(self.chunks)
            )

            ranked_results = zip(indices[0], scores[0])

        else:

            scores = self.vectors @ query_vector[0]

            indices = np.argsort(-scores)

            ranked_results = (
                (index, scores[index])
                for index in indices
            )

        results = []
        seen_resources = set()

        for index, score in ranked_results:

            if index < 0:
                continue

            chunk = self.chunks[int(index)]

            resource_id = chunk["id"]

            if resource_id in seen_resources:
                continue

            seen_resources.add(resource_id)

            result = {
                **chunk,
                "cosine": float(score)
            }

            results.append(result)

            if len(results) >= top_k:
                break

        return results


def main():

    retriever = VectorRetriever()

    print("=" * 65)
    print("          SAVI - SEMANTIC RETRIEVAL ENGINE")
    print("=" * 65)

    print("Search backend:", retriever.backend)
    print("Stored chunks:", len(retriever.chunks))
    print("Embedding dimensions:", retriever.vectors.shape[1])

    print("\nType 'exit' to close the retrieval engine.")

    while True:

        question = input("\nStudent query: ").strip()

        if question.lower() == "exit":
            print("Retrieval engine closed.")
            break

        if not question:
            continue

        print("\nSearching knowledge base...")

        results = retriever.search(question, top_k=3)

        print("\nTOP RELEVANT RESOURCES")
        print("-" * 65)

        for rank, result in enumerate(results, start=1):

            print(f"\nRank: {rank}")
            print("Resource ID:", result["id"])
            print("Title:", result["title"])
            print("Category:", result["category"])
            print("Source:", result["source"])
            print("Scope:", result["scope"])

            print(
                f"Cosine similarity: {result['cosine']:.4f}"
            )

            print("Content:", result["text"])

            print("-" * 65)


if __name__ == "__main__":
    main()
