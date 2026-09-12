"""
FastAPI application — routes, lifecycle, and static file serving.

Endpoints:
  POST /api/upload          Upload a PDF document to the knowledge base
  POST /api/ask             Ask a question (returns summary + full answer)
  GET  /api/documents       List all uploaded documents
  DELETE /api/documents/{id} Remove a document and its chunks
  GET  /api/chats           List all chats
  DELETE /api/chats/{id} Delete a chat
  GET  /api/stats           Application-wide statistics
"""

import os
import uuid
import shutil
from datetime import datetime, date, timezone
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Query, Depends
from contextlib import asynccontextmanager
from app.config import settings
from app.database import connect_to_mongo, close_mongo_connection, get_db
from app.document_processor import document_processor
from app.rag_pipeline import rag_pipeline
from app.qdrant_service import qdrant_service
from app.auth import get_current_user, UserIdentity
from app.models import (
    QuestionRequest,
    AnswerResponse,
    DocumentUploadResponse,
    DocumentInfo,
    ChatInfo,
    StatsResponse,
)
from typing import List, Optional
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(name)-24s │ %(levelname)-5s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Application Lifecycle ──────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: connect to MongoDB, initialize Qdrant, create upload dir. Shutdown: close connections."""
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    await connect_to_mongo()
    # Initialize Qdrant collection (creates it if it doesn't exist)
    qdrant_service.initialize_collection()
    logger.info("🚀 RAG Application started")
    yield
    await close_mongo_connection()
    logger.info("👋 RAG Application stopped")


app = FastAPI(
    title="RAG Application",
    description="Cost-optimized RAG with MongoDB context management",
    version="1.0.0",
    lifespan=lifespan,
)

# ── Profiling Middleware ──────────────────────────────────────────
from fastapi.responses import HTMLResponse

@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": "RAG API is running. Please use the Streamlit UI on port 8501."}


# ── Document Endpoints ─────────────────────────────────────────────

@app.post("/api/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    # ── Banking Compliance Metadata ─────────────────────────────────
    clearance_level: str = Query(default="Internal", description="Document clearance level: Public, Internal, Restricted"),
    department: str = Query(default="Retail", description="Originating department: Retail, Lending, Compliance, Wealth"),
    effective_date: Optional[str] = Query(default=None, description="Date document becomes active (ISO: YYYY-MM-DD)"),
    expiry_date: Optional[str] = Query(default=None, description="Date document expires (ISO: YYYY-MM-DD)"),
    # ── Server-side identity (derived from Bearer token) ─────────────
    current_user: UserIdentity = Depends(get_current_user),
):
    """Upload and process a document into the knowledge base in the background."""
    if not file.filename or not file.filename.lower().endswith((".pdf", ".xlsx", ".xls", ".docx", ".doc")):
        raise HTTPException(
            status_code=400,
            detail="Only PDF, Excel, and Word files are supported.",
        )

    # Default dates if not supplied
    eff_date = effective_date or date.today().isoformat()     # e.g. "2026-08-22"
    exp_date = expiry_date or "2099-12-31"

    document_id = str(uuid.uuid4())
    file_path = os.path.join(settings.UPLOAD_DIR, f"{document_id}_{file.filename}")

    try:
        # Save uploaded file temporarily
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        db = get_db()

        # Create an initial document metadata entry with "processing" status
        doc_record = {
            "document_id": document_id,
            "filename": file.filename,
            "total_pages": 0,
            "chunk_count": 0,
            "parent_chunk_count": 0,
            "file_hash": "",
            "status": "processing",
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            # Banking compliance metadata
            "clearance_level": clearance_level,
            "department":      department,
            "effective_date":  eff_date,
            "expiry_date":     exp_date,
            "doc_status":      "Active",
        }
        await db.documents.insert_one(doc_record)

        # Trigger background processing
        background_tasks.add_task(
            document_processor.process_document_async,
            file_path,
            file.filename,
            document_id,
            clearance_level,
            department,
            eff_date,
            exp_date,
        )

        return DocumentUploadResponse(
            document_id=document_id,
            filename=file.filename,
            chunk_count=0,
            total_pages=0,
            status="processing",
            clearance_level=clearance_level,
            department=department,
            effective_date=eff_date,
            expiry_date=exp_date,
            doc_status="Active",
        )

    except Exception as e:
        # Clean up temp file on failure
        if os.path.exists(file_path):
            os.remove(file_path)


@app.get("/api/documents", response_model=List[DocumentInfo])
async def list_documents():
    """List all documents in the knowledge base."""
    db = get_db()
    docs = await db.documents.find({}, {"_id": 0}).to_list(length=100)
    return [DocumentInfo(**doc) for doc in docs]


@app.delete("/api/documents/{document_id}")
async def delete_document(document_id: str):
    """Remove a document and all its chunks from the knowledge base."""
    db = get_db()

    result = await db.documents.delete_one({"document_id": document_id})
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Document not found")

    chunk_result = await db.chunks.delete_many({"document_id": document_id})
    logger.info(
        f"Deleted document {document_id} and {chunk_result.deleted_count} chunks"
    )

    return {
        "status": "deleted",
        "document_id": document_id,
        "chunks_removed": chunk_result.deleted_count,
    }


# ── /api/me — read-only identity probe ─────────────────────────────────────

@app.get("/api/me")
async def get_me(current_user: UserIdentity = Depends(get_current_user)):
    """Return the server-resolved identity for the caller.
    Used by the Streamlit UI (in production mode) to display a read-only
    role badge. The role/department here come from the Bearer token,
    never from the request body.
    """
    return {
        "role":       current_user.role,
        "department": current_user.department,
        "mode":       settings.DEPLOYMENT_MODE,
    }


from fastapi.responses import StreamingResponse

# ── Question / Answer Endpoints ──────────────────────────────────

@app.post("/api/ask")
async def ask_question(
    request: QuestionRequest,
    current_user: UserIdentity = Depends(get_current_user),
):
    """Ask a question against the knowledge base (Streaming SSE).

    SECURITY: role and department are derived EXCLUSIVELY from the server-side
    Bearer token lookup (current_user). The user_role / user_department fields
    in the request body are intentionally IGNORED to prevent role self-elevation.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        # Return the async generator wrapped in a StreamingResponse
        return StreamingResponse(
            rag_pipeline.ask_stream(
                question=request.question.strip(),
                chat_id=request.chat_id,
                # ⚠️ Always use server-resolved identity, never request.user_role
                user_role=current_user.role,
                user_department=current_user.department,
                user_id=current_user.token,   # truncated token prefix as session ID
            ),
            media_type="text/event-stream"
        )

    except Exception as e:
        logger.error(f"Error processing question: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ── Chat Endpoints ─────────────────────────────────────────

@app.get("/api/chats", response_model=List[ChatInfo])
async def list_chats():
    """List all chats with their token savings stats."""
    db = get_db()
    chats = await db.chats.find({}, {"_id": 0}).to_list(length=100)
    return [
        ChatInfo(
            chat_id=c["chat_id"],
            turn_count=c["turn_count"],
            created_at=c["created_at"],
            updated_at=c["updated_at"],
            total_tokens_saved=c.get("total_tokens_saved", 0),
        )
        for c in chats
    ]


@app.delete("/api/chats/{chat_id}")
async def delete_chat(chat_id: str):
    """Delete a chat and its context."""
    db = get_db()
    result = await db.chats.delete_one(
        {"chat_id": chat_id}
    )
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Chat not found")

    return {"status": "deleted", "chat_id": chat_id}


# ── Stats Endpoint ─────────────────────────────────────────────────

@app.get("/api/stats", response_model=StatsResponse)
async def get_stats():
    """Get application-wide statistics."""
    db = get_db()

    total_docs = await db.documents.count_documents({})
    total_chunks = await db.chunks.count_documents({})
    total_chats = await db.chats.count_documents({})

    # Sum total tokens saved across all chats
    pipeline = [
        {"$group": {"_id": None, "total": {"$sum": "$total_tokens_saved"}}}
    ]
    agg_result = await db.chats.aggregate(pipeline).to_list(length=1)
    total_saved = agg_result[0]["total"] if agg_result else 0

    return StatsResponse(
        total_documents=total_docs,
        total_chunks=total_chunks,
        total_chats=total_chats,
        total_tokens_saved=total_saved,
    )


# ── Audit Log Endpoint ─────────────────────────────────────────────────────

from app.access_audit import AUDIT_COLLECTION


@app.get("/api/audit/access-log")
async def get_access_log(
    current_user: UserIdentity = Depends(get_current_user),
    # ── Pagination ──────────────────────────────────────────────────────
    page: int = Query(default=1, ge=1, description="Page number (1-based)"),
    page_size: int = Query(default=50, ge=1, le=200, description="Results per page"),
    # ── Filters ─────────────────────────────────────────────────────────
    date_from: Optional[str] = Query(default=None, description="ISO date lower bound (YYYY-MM-DD)"),
    date_to:   Optional[str] = Query(default=None, description="ISO date upper bound (YYYY-MM-DD)"),
    user_id:   Optional[str] = Query(default=None, description="Filter by user_id token prefix"),
    withheld_only: bool      = Query(default=False, description="Only show queries where docs were withheld"),
):
    """
    Paginated compliance audit log — Admin access only.

    Returns access_audit_log entries with optional filters:
      - date_from / date_to  : ISO date bounds (inclusive, on the 'timestamp' field)
      - user_id              : partial match on session token prefix
      - withheld_only        : show only queries where restricted docs were withheld

    RBAC: Only callers whose server-resolved role is 'Admin' may access this
    endpoint.  All others receive HTTP 403.  The role comes from the Bearer
    token lookup — never from the request body.
    """
    # ── Admin-only guard (real RBAC, not dropdown) ───────────────────────
    if current_user.role != "Admin":
        logger.warning(
            f"🚫 [Audit] Access denied to /api/audit/access-log — "
            f"user_id={current_user.token} role={current_user.role} "
            f"(Admin required)"
        )
        raise HTTPException(
            status_code=403,
            detail="Access denied. Admin role required to view the audit log.",
        )

    db = get_db()

    # ── Build MongoDB filter ─────────────────────────────────────────────
    mongo_filter: dict = {}

    if date_from or date_to:
        ts_filter: dict = {}
        if date_from:
            ts_filter["$gte"] = date_from    # ISO string comparison works lexicographically
        if date_to:
            # Append T23:59:59Z so the upper bound is inclusive for the whole day
            ts_filter["$lte"] = date_to + "T23:59:59Z"
        mongo_filter["timestamp"] = ts_filter

    if user_id:
        mongo_filter["user_id"] = {"$regex": user_id, "$options": "i"}

    if withheld_only:
        mongo_filter["restricted_documents_withheld"] = {"$ne": [], "$exists": True}

    # ── Paginate ─────────────────────────────────────────────────────────
    skip = (page - 1) * page_size
    total_count = await db[AUDIT_COLLECTION].count_documents(mongo_filter)

    cursor = (
        db[AUDIT_COLLECTION]
        .find(mongo_filter, {"_id": 0})
        .sort("timestamp", -1)        # most recent first
        .skip(skip)
        .limit(page_size)
    )
    entries = await cursor.to_list(length=page_size)

    logger.info(
        f"📋 [Audit] Admin query by {current_user.token} — "
        f"filter={mongo_filter} total={total_count} page={page}"
    )

    return {
        "total": total_count,
        "page": page,
        "page_size": page_size,
        "entries": entries,
    }
