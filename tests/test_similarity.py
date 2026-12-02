from src.similarity import cosine_similarity

def test_cosine_examples():
    assert round(cosine_similarity([1,2,3],[2,4,6]), 6) == 1.0
    assert round(cosine_similarity([1,0],[0,1]), 6) == 0.0
    assert round(cosine_similarity([1,0],[-1,0]), 6) == -1.0

def test_zero_vector():
    assert cosine_similarity([0,0],[1,2]) == 0.0
