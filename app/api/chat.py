from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.models.schema import ChatRequest, ChatResponse, BookingResponse
from app.models.db_models import Booking
from app.services.rag import RAGService

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("/", response_model=ChatResponse)
async def chat(request: ChatRequest, db: Session = Depends(get_db)):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        response = await RAGService.handle_chat(
            session_id=request.session_id,
            user_input=request.message,
            db=db,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Chat error: {str(exc)}")

    return response


@router.get("/booking/{session_id}", response_model=BookingResponse)
def get_booking(session_id: str, db: Session = Depends(get_db)):
    booking = (
        db.query(Booking)
        .filter(Booking.session_id == session_id)
        .order_by(Booking.id.desc())
        .first()
    )
    if not booking:
        raise HTTPException(status_code=404, detail=f"No booking found for session '{session_id}'.")
    return booking