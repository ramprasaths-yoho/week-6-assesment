import time
import numpy as np
try:
    import faiss
except ImportError:
    faiss = None
from .vector_store import search_chunks, count_points, delete_source
from .build_index import main as build_index
from .embeddings import embed_texts

def faiss_experiment():
    if faiss is None:
        print("FAISS unavailable; install faiss-cpu to run this experiment.")
        return
    rng = np.random.default_rng(7)
    data = rng.random((50000, 384), dtype=np.float32)
    faiss.normalize_L2(data)
    queries = data[:100].copy()
    exact = faiss.IndexFlatIP(384)
    exact.add(data)
    start = time.perf_counter(); exact_ids = exact.search(queries, 10)[1]
    exact_ms = (time.perf_counter()-start)*1000
    hnsw = faiss.IndexHNSWFlat(384, 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efSearch = 64
    hnsw.add(data)
    start = time.perf_counter(); hnsw_ids = hnsw.search(queries, 10)[1]
    hnsw_ms = (time.perf_counter()-start)*1000
    recalls = [len(set(a) & set(b))/10 for a,b in zip(exact_ids,hnsw_ids)]
    print(f"FAISS exact: {exact_ms:.2f} ms | HNSW: {hnsw_ms:.2f} ms | recall@10: {np.mean(recalls):.3f}")

def main():
    print("ANN (Approximate Nearest Neighbour) searches for vectors without comparing every item.")
    print("HNSW builds a graph with links between nearby vectors to navigate efficiently.")
    print("It trades a small amount of recall for lower search latency on large collections.")
    print("Graph parameters such as M and efConstruction affect memory, build time and recall.")
    print("efSearch controls the search effort and can be tuned for the latency/recall target.")
    faiss_experiment()
    build_index()
    print("\nQdrant point count:", count_points())
    print("Filtered search (doc_type=PDF, page>=3):")
    for hit in search_chunks("employee policy and procedures", 5, doc_type="PDF", min_page=3):
        print(hit["source"], hit["page"], round(hit["score"],3), hit["text"][:100])
    print("\nQdrant collection uses cosine distance and HNSW configuration.")
    print("Re-upsert is demonstrated by build_index; point count remains stable because IDs are deterministic.")
    print("\npgvector vs Qdrant:")
    print("| Area | pgvector | Qdrant |")
    print("|---|---|---|")
    print("| Setup | PostgreSQL extension | Dedicated vector database / local client |")
    print("| Filtering | SQL WHERE clauses | Payload filters |")
    print("| Scale | Fits PostgreSQL-centric systems | Purpose-built vector workloads |")
    print("| Choose when | Relational joins and SQL are central | Vector search and payload filtering are central |")

if __name__ == "__main__":
    main()


