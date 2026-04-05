from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.models.schema import ChunkStrategy, IngestResponse
from app.services.ingestion import IngestionService

router = APIRouter(prefix="/ingest", tags=["Ingestion"])
ALLOWED_EXTENSIONS = {".pdf", ".txt"}


@router.post("/", response_model=IngestResponse)
async def upload_document(
    strategy: ChunkStrategy = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    filename = file.filename or ""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'. Allowed: .pdf, .txt")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        num_chunks = await IngestionService.process_and_store(
            file_bytes=file_bytes,
            filename=filename,
            strategy=strategy,
            db=db,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return IngestResponse(
        message=f"Successfully ingested '{filename}'.",
        filename=filename,
        num_chunks=num_chunks,
        strategy=strategy,
    )