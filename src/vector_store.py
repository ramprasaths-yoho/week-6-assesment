from qdrant_client import QdrantClient, models
from .config import QDRANT_PATH, QDRANT_COLLECTION
from .embeddings import embed_texts, embed_query


def get_client():
    return QdrantClient(path=QDRANT_PATH)


def ensure_collection(client, vector_size=384):
    if client.collection_exists(QDRANT_COLLECTION):
        return

    client.create_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE
        ),
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
    )


def upsert_chunks(chunks):
    if not chunks:
        return

    client = get_client()
    try:
        ensure_collection(client)
        vectors = embed_texts([c["text"] for c in chunks])

        points = [
            models.PointStruct(
                id=c["id"],
                vector=v.tolist(),
                payload={k: value for k, value in c.items() if k != "id"}
            )
            for c, v in zip(chunks, vectors)
        ]

        client.upsert(
            collection_name=QDRANT_COLLECTION,
            points=points,
            wait=True
        )
    finally:
        client.close()


def search_chunks(query, top_k=5, doc_type=None, min_score=0.0, min_page=None):
    client = get_client()
    try:
        ensure_collection(client)

        must = []

        if doc_type:
            must.append(
                models.FieldCondition(
                    key="doc_type",
                    match=models.MatchValue(value=doc_type.upper())
                )
            )

        if min_page is not None:
            must.append(
                models.FieldCondition(
                    key="page",
                    range=models.Range(gte=min_page)
                )
            )

        query_filter = models.Filter(must=must) if must else None

        response = client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=embed_query(query),
            limit=top_k,
            query_filter=query_filter,
            score_threshold=min_score,
            with_payload=True
        )

        return [
            {
                "id": str(point.id),
                **(point.payload or {}),
                "score": float(point.score)
            }
            for point in response.points
        ]
    finally:
        client.close()


def count_points():
    client = get_client()
    try:
        ensure_collection(client)
        return client.count(
            collection_name=QDRANT_COLLECTION,
            exact=True
        ).count
    finally:
        client.close()


def delete_source(source):
    client = get_client()
    try:
        client.delete(
            collection_name=QDRANT_COLLECTION,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="source",
                            match=models.MatchValue(value=source)
                        )
                    ]
                )
            ),
            wait=True
        )
    finally:
        client.close()
