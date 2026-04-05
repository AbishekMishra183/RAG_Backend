import json
from typing import Optional

import redis
from openai import OpenAI
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.schema import BookingInfo, ChatResponse
from app.models.db_models import Booking
from app.services.pinecone_service import PineconeService

settings = get_settings()
redis_client = redis.Redis(host=settings.REDIS_HOST, port=settings.REDIS_PORT, decode_responses=True)
openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)

BOOKING_TOOL = {
    "type": "function",
    "function": {
        "name": "save_booking_info",
        "description": "Extract interview booking details from user message. Only populate fields explicitly mentioned.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Full name of the candidate"},
                "email": {"type": "string", "description": "Email address"},
                "date": {"type": "string", "description": "Preferred interview date e.g. 2025-06-15"},
                "time": {"type": "string", "description": "Preferred interview time e.g. 10:00 AM"},
            },
            "required": [],
        },
    },
}

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using the provided context
and also helps users schedule interviews.

When a user wants to book an interview, collect:
- Full name
- Email address
- Preferred date
- Preferred time

Ask for missing fields one at a time conversationally.
Once all four are collected, confirm the booking politely.
Use the retrieved context to answer non-booking questions accurately.
If context doesn't contain the answer, say so honestly.
"""


class RAGService:

    @staticmethod
    def _get_history(session_id: str) -> list[dict]:
        raw = redis_client.lrange(f"chat:{session_id}", -settings.MAX_HISTORY_TURNS * 2, -1)
        messages = []
        for entry in raw:
            role, _, content = entry.partition(": ")
            if role in ("user", "assistant"):
                messages.append({"role": role, "content": content})
        return messages

    @staticmethod
    def _save_to_history(session_id: str, user_input: str, ai_response: str) -> None:
        key = f"chat:{session_id}"
        redis_client.rpush(key, f"user: {user_input}", f"assistant: {ai_response}")
        redis_client.ltrim(key, -20, -1)

    @staticmethod
    def _get_booking(session_id: str, db: Session) -> Optional[Booking]:
        return (
            db.query(Booking)
            .filter(Booking.session_id == session_id)
            .order_by(Booking.id.desc())
            .first()
        )

    @staticmethod
    def _upsert_booking(session_id: str, extracted: dict, db: Session) -> BookingInfo:
        booking = RAGService._get_booking(session_id, db)
        if booking is None:
            booking = Booking(session_id=session_id)
            db.add(booking)

        if extracted.get("name"):
            booking.name = extracted["name"]
        if extracted.get("email"):
            booking.email = extracted["email"]
        if extracted.get("date"):
            booking.date = extracted["date"]
        if extracted.get("time"):
            booking.time = extracted["time"]

        booking.is_complete = all([booking.name, booking.email, booking.date, booking.time])
        db.commit()
        db.refresh(booking)

        return BookingInfo(
            name=booking.name,
            email=booking.email,
            date=booking.date,
            time=booking.time,
            is_complete=booking.is_complete,
        )

    @staticmethod
    def _extract_booking_info(user_input: str, history: list[dict]) -> dict:
        messages = [
            {"role": "system", "content": "Extract interview booking details. Only call the tool if you find at least one booking field."},
            *history,
            {"role": "user", "content": user_input},
        ]
        response = openai_client.chat.completions.create(
            model=settings.CHAT_MODEL,
            messages=messages,
            tools=[BOOKING_TOOL],
            tool_choice="auto",
        )
        msg = response.choices[0].message
        if msg.tool_calls:
            try:
                return json.loads(msg.tool_calls[0].function.arguments)
            except json.JSONDecodeError:
                return {}
        return {}

    @staticmethod
    async def handle_chat(session_id: str, user_input: str, db: Session) -> ChatResponse:
        # 1. Load history
        history = RAGService._get_history(session_id)

        # 2. Extract booking fields
        extracted = RAGService._extract_booking_info(user_input, history)
        booking_info: Optional[BookingInfo] = None
        if extracted:
            booking_info = RAGService._upsert_booking(session_id, extracted, db)

        if booking_info is None:
            existing = RAGService._get_booking(session_id, db)
            if existing:
                booking_info = BookingInfo(
                    name=existing.name,
                    email=existing.email,
                    date=existing.date,
                    time=existing.time,
                    is_complete=existing.is_complete,
                )

        # 3. Retrieve context from Pinecone
        context_text = await PineconeService.query(user_input, top_k=5)

        # 4. Build prompt and call LLM
        messages = [
            {"role": "system", "content": f"{SYSTEM_PROMPT}\n\n--- Retrieved Context ---\n{context_text}"},
            *history,
            {"role": "user", "content": user_input},
        ]
        response = openai_client.chat.completions.create(
            model=settings.CHAT_MODEL,
            messages=messages,
            temperature=0.7,
        )
        answer = response.choices[0].message.content

        # 5. Save turn to Redis
        RAGService._save_to_history(session_id, user_input, answer)

        return ChatResponse(response=answer, booking_status=booking_info)