from fastapi import FastAPI
from contextlib import asynccontextmanager

from app.db.database import init_db
from app.api.ingestion import router as ingestion_router
from app.api.chat import router as chat_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()   # creates all SQL tables on startup
    yield


app = FastAPI(
    title="Pro RAG Backend",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(ingestion_router)
app.include_router(chat_router)


@app.get("/health", tags=["Health"])
def health_check():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)