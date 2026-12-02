from src.chunking import fixed_chunks, sentence_chunks, recursive_chunks, stable_chunk_id

def test_fixed_chunks_overlap():
    chunks = fixed_chunks(" ".join(str(i) for i in range(20)), size=8, overlap=2)
    assert len(chunks) == 3
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]

def test_sentence_chunks():
    assert sentence_chunks("One. Two!") == ["One.", "Two!"]

def test_recursive_chunking():
    chunks = recursive_chunks("A " * 100, size=30, overlap=5)
    assert len(chunks) > 1
    assert all(len(c) <= 30 for c in chunks)

def test_stable_ids():
    a = stable_chunk_id("doc.txt", 1, "same")
    assert a == stable_chunk_id("doc.txt", 1, "same")
    assert a != stable_chunk_id("doc.txt", 1, "changed")

