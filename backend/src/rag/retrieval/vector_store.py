import uuid
from dataclasses import asdict

from qdrant_client import QdrantClient, models

from rag.models import Chunk


class QdrantStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int):
        self.client, self.collection = client, collection
        if not client.collection_exists(collection):
            client.create_collection(
                collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )
            # index the field we filter on
            client.create_payload_index(collection, "doc_id", models.PayloadSchemaType.KEYWORD)

    @staticmethod
    def _doc_filter(doc_ids):
        return models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids))])

    def upsert(self, chunks, vectors):
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.id)),  # deterministic ID -> re-ingest overwrites
                vector=v,
                payload=asdict(c),
            )
            for c, v in zip(chunks, vectors)
        ]
        self.client.upsert(self.collection, points=points)

    def search(self, query_vector, k=20, doc_ids=None):
        res = self.client.query_points(self.collection, query=query_vector, limit=k,
                                       query_filter=self._doc_filter(doc_ids) if doc_ids else None,
                                       with_payload=True)
        return [(Chunk(**p.payload), p.score) for p in res.points]

    def has_document(self, doc_id):
        return self.client.count(self.collection, count_filter=self._doc_filter([doc_id]), exact=True).count > 0

    def all_chunks(self):
        chunks, offset = [], None
        while True:
            points, offset = self.client.scroll(self.collection, limit=256, offset=offset,
                                                with_payload=True, with_vectors=False)
            chunks.extend(Chunk(**p.payload) for p in points)
            if offset is None:
                return chunks

    def delete_document(self, doc_id):
        self.client.delete(self.collection, points_selector=models.FilterSelector(
            filter=models.Filter(must=[models.FieldCondition(
                key="doc_id", match=models.MatchValue(value=doc_id))])))
