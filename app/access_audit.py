"""
Access Audit Logger — NatWest Compliance RAG Assistant.

Writes to the `access_audit_log` MongoDB collection on every query,
regardless of whether the query produced an answer or an abstention.

Schema (access_audit_log):
  timestamp                         ISO-8601 UTC string
  user_id                           Token prefix used as session identifier
  role                              Server-resolved RBAC role
  department                        Server-resolved department
  query_text                        PII-redacted query string
  documents_matched_pre_rbac        int — chunks matching the query vector
                                    before any clearance filter is applied
  documents_returned_post_rbac      int — parent chunks ultimately returned
                                    to the pipeline after all filters
  restricted_documents_withheld     list of {document_id, document_name,
                                    clearance_level} — docs that matched the
                                    query vector but were blocked by RBAC.
                                    NEVER includes chunk text or content.
  abstained                         bool — True if pipeline triggered an
                                    abstention (Gate 1 or Gate 2)
  chat_id                           str — for cross-referencing with chat history

Security note:
  `restricted_documents_withheld` contains ONLY metadata (doc ID, title,
  required clearance level).  Chunk text, embeddings, and parent content
  are NEVER stored here — the audit log must not become a data leak.
"""

import logging
from datetime import datetime, timezone
from typing import List, Optional

from app.database import get_db

logger = logging.getLogger(__name__)

# Collection name — referenced here and in tests
AUDIT_COLLECTION = "access_audit_log"


async def log_access_event(
    *,
    user_id: str,
    role: str,
    department: str,
    query_text: str,                           # already PII-redacted by the time it arrives
    documents_matched_pre_rbac: int,
    documents_returned_post_rbac: int,
    restricted_documents_withheld: List[dict], # [{document_id, document_name, clearance_level}]
    abstained: bool,
    chat_id: Optional[str] = None,
) -> None:
    """
    Persist an access audit event to MongoDB.

    Called by the RAG pipeline on every query — successful answers,
    abstentions, and clearance denials are all recorded.

    This is fire-and-forget: exceptions are caught and logged but never
    propagated back to the caller so the audit logger can never crash
    the main request path.
    """
    try:
        db = get_db()
        record = {
            "timestamp":                    datetime.now(timezone.utc).isoformat(),
            "user_id":                      user_id,
            "role":                         role,
            "department":                   department,
            "query_text":                   query_text,
            "documents_matched_pre_rbac":   documents_matched_pre_rbac,
            "documents_returned_post_rbac": documents_returned_post_rbac,
            "restricted_documents_withheld": restricted_documents_withheld,
            "abstained":                    abstained,
            "chat_id":                      chat_id,
        }
        await db[AUDIT_COLLECTION].insert_one(record)
        logger.info(
            f"📋 [Audit] Logged query | user={user_id} role={role} dept={department} "
            f"pre_rbac={documents_matched_pre_rbac} post_rbac={documents_returned_post_rbac} "
            f"withheld={len(restricted_documents_withheld)} abstained={abstained}"
        )
    except Exception as exc:
        # Never let audit failures crash the main request path
        logger.error(f"❌ [Audit] Failed to write audit log: {exc}", exc_info=True)
