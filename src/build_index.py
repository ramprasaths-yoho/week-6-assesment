from pathlib import Path
from .chunking import chunk_documents
from .vector_store import upsert_chunks, count_points

def main():
    paths = sorted(Path("data/documents").glob("*.txt"))
    paths += sorted(Path("data/documents").glob("*.pdf"))
    paths += sorted(Path("data/documents").glob("*.docx"))
    if not paths:
        raise SystemExit("No documents found in data/documents.")
    chunks = chunk_documents(paths)
    print("Chunks prepared:", len(chunks))
    print("Count before:", count_points())
    upsert_chunks(chunks)
    print("Count after upsert:", count_points())
    upsert_chunks(chunks)
    print("Count after re-upsert (should not grow):", count_points())

if __name__ == "__main__":
    main()
