import time
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
from sklearn.cluster import KMeans
from .embeddings import embed_texts
from .similarity import cosine_similarity

SENTENCES = [
    "Employees can request annual leave through the HR portal.",
    "Staff submit vacation requests using the human resources website.",
    "The server must be restarted after installing the update.",
    "Restart the machine when the software update is complete.",
    "A healthy diet includes vegetables and whole grains.",
    "Eating vegetables and whole grains supports good nutrition.",
    "The finance team reviews invoices every Friday.",
    "Invoices are checked by accounting at the end of each week.",
    "Dogs need daily exercise and fresh water.",
    "Puppies should be walked and given clean drinking water.",
]

def optional_api_embeddings(texts):
    from .config import EMBEDDING_API_MODEL
    import os
    key = os.getenv("EMBEDDING_API_KEY")
    if not key:
        print("Embedding API skipped: set EMBEDDING_API_KEY in .env to enable it.")
        return None
    from openai import OpenAI
    client = OpenAI(api_key=key, base_url=os.getenv("EMBEDDING_API_BASE"))
    start = time.perf_counter()
    result = client.embeddings.create(model=EMBEDDING_API_MODEL, input=texts)
    elapsed = time.perf_counter() - start
    vectors = np.array([item.embedding for item in result.data], dtype=np.float32)
    print(f"API model dimensions={vectors.shape[1]}, time={elapsed:.3f}s")
    return vectors

def main():
    start = time.perf_counter()
    vectors = embed_texts(SENTENCES)
    print(f"Local model dimensions={vectors.shape[1]}, time={time.perf_counter()-start:.3f}s")
    optional_api_embeddings(SENTENCES)

    tests = [([1,2,3], [2,4,6]), ([1,0], [0,1]), ([1,0], [-1,0])]
    print("Manual cosine tests:")
    for a,b in tests:
        print(f"{a} vs {b} -> {cosine_similarity(a,b):.1f}")
    print("scikit-learn check:", sklearn_cosine([[1,2,3]], [[2,4,6]])[0,0])

    matrix = vectors @ vectors.T
    print("\nSimilarity matrix:\n", np.round(matrix, 3))
    pairs = [(matrix[i,j], i,j) for i in range(10) for j in range(i+1,10)]
    print("\nTop 3 similar pairs:")
    for score,i,j in sorted(pairs, reverse=True)[:3]:
        print(f"{score:.3f}: {SENTENCES[i]}  <->  {SENTENCES[j]}")

    print("\nSemantic search:")
    for query in ["How do I apply for time off?", "What should I do after an update?", "How can I eat well?"]:
        q = embed_texts([query])[0]
        best = np.argsort(vectors @ q)[::-1][:3]
        print(f"Query: {query}")
        for idx in best: print(f"  {vectors[idx] @ q:.3f} {SENTENCES[idx]}")

    print("\nDuplicate detection (threshold=0.75):")
    for score,i,j in sorted(pairs, reverse=True):
        if score >= 0.75: print(f"{score:.3f}: sentence {i+1} and {j+1}")

    labels = KMeans(n_clusters=5, random_state=42, n_init=10).fit_predict(vectors)
    names = ["HR and leave", "Software operations", "Nutrition", "Finance", "Pet care"]
    print("\nK-Means named clusters:")
    for cluster in sorted(set(labels)):
        print(names[cluster], "=>", [SENTENCES[i] for i in range(10) if labels[i] == cluster])

    print("\nLocal vs API: A local model avoids per-request API charges and can work offline after download.")
    print("It requires local memory/compute and may be slower on machines without a suitable processor.")
    print("An API model is convenient to scale and maintain, but needs network access and credentials.")
    print("Choose based on privacy, latency, cost, throughput and the quality required by your use case.")

if __name__ == "__main__":
    main()
