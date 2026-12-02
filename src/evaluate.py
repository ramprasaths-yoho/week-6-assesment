import json
from pathlib import Path
from .vector_store import search_chunks

def main():
    queries = json.loads(Path("data/evaluation_queries.json").read_text(encoding="utf-8"))
    totals = {k:0 for k in ["hit@1","hit@3","hit@5","mrr"]}
    for item in queries:
        results = search_chunks(item["query"], 5)
        labels = [(r.get("source"), r.get("page")) for r in results]
        expected = (item["expected_source"], item["expected_page"])
        rank = next((i+1 for i,x in enumerate(labels) if x == expected), None)
        totals["hit@1"] += rank is not None and rank <= 1
        totals["hit@3"] += rank is not None and rank <= 3
        totals["hit@5"] += rank is not None and rank <= 5
        totals["mrr"] += 1/rank if rank else 0
    n = len(queries)
    print(f"Evaluated {n} labelled queries")
    for metric,value in totals.items(): print(f"{metric}: {value/n:.3f}")
    print("\nCompare Config A/B by changing chunk size or embedding model, rebuilding the index,")
    print("and running this script for each configuration. Save both measured result sets.")

if __name__ == "__main__":
    main()
