from pdf_rag.core import reciprocal_rank, rerank_bm25


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], {"b"}) == 0.5
    assert reciprocal_rank(["a"], {"z"}) == 0.0


def test_bm25_reranking():
    hits = [
        {"id": "1", "text": "oranges and apples", "source": "a.pdf", "page": 1, "score": 0.8},
        {"id": "2", "text": "vector databases use indexes", "source": "b.pdf", "page": 2, "score": 0.7},
        {"id": "3", "text": "weather forecasts and clouds", "source": "c.pdf", "page": 3, "score": 0.6},
    ]
    ranked = rerank_bm25("vector databases indexes", hits)
    assert ranked[0]["id"] == "2"
    assert isinstance(ranked[0]["rerank_score"], float)
