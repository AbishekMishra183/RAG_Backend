from pydantic import BaseModel, EmailStr
from typing import Optional
from enum import Enum


class ChunkStrategy(str, Enum):
    FIXED = "fixed"
    RECURSIVE = "recursive"


class BookingInfo(BaseModel):
    name: Optional[str] = None
    email: Optional[EmailStr] = None
    date: Optional[str] = None
    time: Optional[str] = None
    is_complete: bool = False


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    response: str
    booking_status: Optional[BookingInfo] = None


class IngestResponse(BaseModel):
    message: str
    filename: str
    num_chunks: int
    strategy: ChunkStrategy


class BookingResponse(BaseModel):
    id: int
    session_id: str
    name: Optional[str]
    email: Optional[str]
    date: Optional[str]
    time: Optional[str]
    is_complete: bool

    class Config:
        from_attributes = True