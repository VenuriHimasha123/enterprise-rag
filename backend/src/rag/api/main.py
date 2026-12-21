import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from rag.config import settings
from rag.ingestion.loaders import UnsupportedFileType
from rag.pipeline import build_pipeline

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("rag.api")

pipeline = None


@asynccontextmanager
async def lifespan(app):
    global pipeline
    if pipeline is None:                     # tests may inject their own pipeline
        pipeline = build_pipeline(settings)  # load models once, not per request
    yield


app = FastAPI(title="Enterprise RAG", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                   allow_methods=["*"], allow_headers=["*"])


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    doc_ids: list[str] | None = None


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents")
async def upload(file: UploadFile):
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File too large (max {settings.max_upload_mb}MB)")
    if not data:
        raise HTTPException(400, "Empty file")
    try:
        # sync, CPU-heavy work (embedding) -> run it off the event loop
        return await run_in_threadpool(pipeline.ingest, data, file.filename or "upload.txt")
    except UnsupportedFileType as e:
        raise HTTPException(415, str(e))


@app.get("/documents")
def list_documents():
    return pipeline.list_documents()


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    if not pipeline.delete(doc_id):
        raise HTTPException(404, "Document not found")
    return {"deleted": doc_id}


@app.post("/query")
def query(req: QueryRequest):
    return pipeline.query(req.question, req.doc_ids)


@app.post("/query/stream")
def query_stream(req: QueryRequest):
    def events():
        try:
            for event, data in pipeline.stream_query(req.question, req.doc_ids):
                yield sse(event, data)
        except Exception as e:   # headers are already sent, so report the failure as an SSE event
            log.exception("stream failed")
            yield sse("error", {"message": f"{type(e).__name__}: {e}"})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
