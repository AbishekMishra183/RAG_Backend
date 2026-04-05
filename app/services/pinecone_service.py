from typing import List
from pinecone import Pinecone
from openai import OpenAI
from app.core.config import get_settings

settings = get_settings()
openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
pc = Pinecone(api_key=settings.PINECONE_API_KEY)
pinecone_index = pc.Index(settings.PINECONE_INDEX_NAME)


class PineconeService:

    @staticmethod
    def _embed_query(text: str) -> List[float]:
        response = openai_client.embeddings.create(
            input=[text],
            model=settings.EMBEDDING_MODEL,
        )
        return response.data[0].embedding

    @staticmethod
    async def query(query_text: str, top_k: int = 5) -> str:
        vector = PineconeService._embed_query(query_text)
        results = pinecone_index.query(
            vector=vector,
            top_k=top_k,
            include_metadata=True,
        )

        if not results.matches:
            return "No relevant context found in the knowledge base."

        passages: List[str] = []
        for i, match in enumerate(results.matches, start=1):
            source = match.metadata.get("source", "unknown")
            text = match.metadata.get("text", "")
            score = round(match.score, 4)
            passages.append(f"[{i}] (source: {source}, score: {score})\n{text}")

        return "\n\n".join(passages)