from pathlib import Path
from .chunking import extract_file, fixed_chunks, sentence_chunks, recursive_chunks, chunk_documents, describe_chunk

DOC_DIR = Path("data/documents")

def main():
    paths = sorted([*DOC_DIR.glob("*.txt"), *DOC_DIR.glob("*.pdf"), *DOC_DIR.glob("*.docx")])
    if len(paths) < 5:
        raise SystemExit("Add at least 5 PDF, DOCX or TXT files to data/documents.")
    all_text = "\n".join(page["text"] for p in paths for page in extract_file(p))
    fixed = fixed_chunks(all_text, 512, 50)
    sentence = sentence_chunks(all_text)
    recursive = recursive_chunks(all_text, 512, 50)
    print(f"Documents: {len(paths)}")
    print(f"Fixed 512/50: {len(fixed)} chunks")
    print(f"Sentence-based: {len(sentence)} chunks")
    print(f"Recursive 512/50: {len(recursive)} chunks")
    print("\nSentence boundary example (fixed chunk may split a sentence):")
    print(fixed[0][-180:] if fixed else "No chunks")
    records = chunk_documents(paths)
    print(f"\nMetadata records: {len(records)}")
    if records: print("Citation:", describe_chunk(records[0]))

    print("\nChunk-size experiment table (sample retrieval; replace questions/labels for your documents):")
    print("| Chunk size | Chunks | Hit rate |")
    print("|---:|---:|---:|")
    for size in [128,256,512,1024]:
        count = len(recursive_chunks(all_text, size, min(50, size//4)))
        print(f"| {size} | {count} | N/A — add labelled questions for a valid measured hit rate |")

    # Stable ID demonstration: unchanged text keeps its ID; edited text receives a new ID.
    sample = records[0] if records else None
    if sample:
        changed_id = __import__("src.chunking", fromlist=["stable_chunk_id"]).stable_chunk_id(
            sample["source"], sample["page"], sample["text"] + " edited"
        )
        print("\nStable ID demonstration:")
        print("Original ID:", sample["id"])
        print("Edited chunk ID:", changed_id)
        print("Only changed content gets a different deterministic ID.")

if __name__ == "__main__":
    main()
