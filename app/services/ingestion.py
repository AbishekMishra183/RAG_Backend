import uuid
import io
from typing import List

import pdfplumber
from pinecone import Pinecone
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter
from openai import OpenAI
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.schema import ChunkStrategy
from app.models.db_models import Document

settings = get_settings()
openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
pc = Pinecone(api_key=settings.PINECONE_API_KEY)
pinecone_index = pc.Index(settings.PINECONE_INDEX_NAME)


class IngestionService:

    @staticmethod
    def extract_text(file_bytes: bytes, filename: str) -> str:
        if filename.lower().endswith(".txt"):
            return file_bytes.decode("utf-8", errors="ignore")

        if filename.lower().endswith(".pdf"):
            text_parts: List[str] = []
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
            return "\n".join(text_parts)

        raise ValueError(f"Unsupported file type: '{filename}'. Only .pdf and .txt accepted.")

    @staticmethod
    def get_chunks(text: str, strategy: ChunkStrategy) -> List[str]:
        if strategy == ChunkStrategy.FIXED:
            splitter = CharacterTextSplitter(
                chunk_size=500, chunk_overlap=50, separator="\n"
            )
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,
                chunk_overlap=100,
                separators=["\n\n", "\n", ". ", " ", ""],
            )
        chunks = splitter.split_text(text)
        return [c.strip() for c in chunks if c.strip()]

    @staticmethod
    def _embed_chunks(chunks: List[str]) -> List[List[float]]:
        response = openai_client.embeddings.create(
            input=chunks,
            model=settings.EMBEDDING_MODEL,
        )
        return [item.embedding for item in response.data]

    @staticmethod
    def _upsert_to_pinecone(chunks: List[str], embeddings: List[List[float]], filename: str) -> None:
        vectors = [
            {
                "id": str(uuid.uuid4()),
                "values": embedding,
                "metadata": {"text": chunk, "source": filename},
            }
            for chunk, embedding in zip(chunks, embeddings)
        ]
        for i in range(0, len(vectors), 100):
            pinecone_index.upsert(vectors=vectors[i: i + 100])

    @staticmethod
    def _save_metadata(db: Session, filename: str, strategy: ChunkStrategy, num_chunks: int, file_type: str) -> Document:
        doc = Document(
            filename=filename,
            chunk_strategy=strategy.value,
            num_chunks=num_chunks,
            file_type=file_type,
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)
        return doc

    @staticmethod
    async def process_and_store(file_bytes: bytes, filename: str, strategy: ChunkStrategy, db: Session) -> int:
        file_type = "pdf" if filename.lower().endswith(".pdf") else "txt"
        text = IngestionService.extract_text(file_bytes, filename)

        if not text.strip():
            raise ValueError("No extractable text found in the uploaded file.")

        chunks = IngestionService.get_chunks(text, strategy)
        embeddings = IngestionService._embed_chunks(chunks)
        IngestionService._upsert_to_pinecone(chunks, embeddings, filename)
        IngestionService._save_metadata(db, filename, strategy, len(chunks), file_type)

        return len(chunks)