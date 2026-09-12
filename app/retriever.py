"""
Hybrid retriever using Qdrant for vector search and MongoDB for BM25 keyword search.

Flow:
  1. Query Qdrant (unfiltered) to count pre-RBAC matches for audit.
  2. Query Qdrant (RBAC-filtered) for actual candidates.
  3. Diff the two sets to identify withheld higher-clearance documents.
  4. Load child chunk tokens from MongoDB for BM25 scoring.
  5. Merge both rankings using Reciprocal Rank Fusion (RRF).
  6. Fetch full Parent chunk text from MongoDB for LLM context.

Returns an AuditableSearchResult carrying both the ranked chunks and
the audit metadata needed to populate the access_audit_log collection.
"""

import re
import numpy as np
from typing import List, Dict, Optional
from dataclasses import dataclass, field
from rank_bm25 import BM25Okapi
from app.database import get_db
from app.embeddings import embedding_service
from app.qdrant_service import qdrant_service
from app.pii_utils import redact_query
from app.config import settings
import logging

logger = logging.getLogger(__name__)


@dataclass
class AuditableSearchResult:
    """
    Carries the retrieval output alongside all data needed to write an
    access_audit_log entry.

    chunks                      — ranked parent chunks to feed to the LLM
    documents_matched_pre_rbac  — count of Qdrant hits before clearance filter
    documents_returned_post_rbac— count of parent chunks returned to pipeline
    restricted_documents_withheld — metadata-only list of docs blocked by RBAC
                                    [{document_id, document_name, clearance_level}]
                                    NEVER includes chunk text
    safe_query                  — PII-redacted query for audit log storage
    """
    chunks: List[Dict] = field(default_factory=list)
    documents_matched_pre_rbac: int = 0
    documents_returned_post_rbac: int = 0
    restricted_documents_withheld: List[Dict] = field(default_factory=list)
    safe_query: str = ""


class Retriever:
    """Retrieves the most relevant document chunks for a query via Hybrid Search."""

    def _tokenize(self, text: str) -> List[str]:
        """Convert text into lowercase word tokens, filtering out punctuation."""
        return re.findall(r'\w+', text.lower())

    def _identify_withheld_docs(
        self,
        unfiltered_hits: List[Dict],
        allowed_chunk_ids: set,
        user_role: str,
    ) -> List[Dict]:
        """
        Compare the unfiltered Qdrant hits against the RBAC-filtered set.
        Return metadata for any document that was matched by the query vector
        but whose clearance_level exceeds the user's role permission.

        Returns a deduplicated list of:
            {document_id, document_name, clearance_level}

        SECURITY: chunk text is deliberately excluded.
        """
        allowed_levels = qdrant_service.ROLE_CLEARANCE_MAP.get(user_role, ["Public"])
        seen_doc_ids: set = set()
        withheld: List[Dict] = []

        for hit in unfiltered_hits:
            chunk_id = hit.get("chunk_id", "")
            clearance = hit.get("clearance_level", "Internal")
            doc_id    = hit.get("document_id", "")

            # A document is withheld if:
            #   - it is NOT in the RBAC-filtered result set, AND
            #   - its clearance level is above what the user is allowed
            if chunk_id not in allowed_chunk_ids and clearance not in allowed_levels:
                if doc_id not in seen_doc_ids:
                    seen_doc_ids.add(doc_id)
                    withheld.append({
                        "document_id":    doc_id,
                        "document_name":  hit.get("document_name", "Unknown"),
                        "clearance_level": clearance,
                    })

        return withheld

    async def search(
        self,
        query: str,
        top_k: int = None,
        user_role: str = "Admin",
        user_department: Optional[str] = None,
    ) -> AuditableSearchResult:
        """
        Find the top-k most relevant Parent chunks using Hybrid Search (BM25 + Qdrant + RRF).

        Returns an AuditableSearchResult containing:
          - The ranked parent chunks (for the LLM)
          - Pre/post RBAC counts and withheld doc metadata (for the audit log)

        Two Qdrant queries are run:
          1. Unfiltered (doc_status + date only) → establishes pre-RBAC count
          2. RBAC-filtered (+ clearance_level)   → the actual result set
        The diff produces the restricted_documents_withheld list.
        """
        if top_k is None:
            top_k = settings.TOP_K

        db = get_db()
        candidate_count = min(top_k * 4, 100)

        # ── 1. Redact PII from query, then embed ───────────────────────
        safe_query = redact_query(query)
        query_embedding = await embedding_service.get_embedding(
            safe_query, is_query=True
        )

        # ── 2a. Unfiltered search (for audit pre-RBAC count) ───────────
        # Runs WITHOUT clearance filter to see everything that matched.
        import asyncio
        unfiltered_hits = await asyncio.to_thread(
            qdrant_service.search_vectors_unfiltered,
            query_embedding,
            candidate_count,
        )
        pre_rbac_count = len(unfiltered_hits)
        unfiltered_chunk_ids = {h["chunk_id"] for h in unfiltered_hits}

        # ── 2b. RBAC-filtered search (actual candidates) ───────────────
        qdrant_hits = await asyncio.to_thread(
            qdrant_service.search_vectors,
            query_embedding,
            candidate_count,
            user_role,
            user_department,
        )

        if not qdrant_hits:
            logger.warning("Qdrant returned 0 vector results — no documents indexed yet.")
            withheld = self._identify_withheld_docs(
                unfiltered_hits, set(), user_role
            )
            return AuditableSearchResult(
                chunks=[],
                documents_matched_pre_rbac=pre_rbac_count,
                documents_returned_post_rbac=0,
                restricted_documents_withheld=withheld,
                safe_query=safe_query,
            )

        # Build a quick lookup: chunk_id → qdrant_score
        qdrant_score_map: Dict[str, float] = {
            chunk_id: score for chunk_id, score in qdrant_hits
        }
        qdrant_chunk_ids = list(qdrant_score_map.keys())
        allowed_chunk_ids = set(qdrant_chunk_ids)

        # ── 3. Identify withheld higher-clearance documents ────────────
        withheld = self._identify_withheld_docs(
            unfiltered_hits, allowed_chunk_ids, user_role
        )

        # ── 4. Fetch matching child chunk metadata from MongoDB ─────────
        cursor = db.chunks.find(
            {"chunk_id": {"$in": qdrant_chunk_ids}},
            {
                "_id": 0,
                "chunk_id": 1,
                "parent_id": 1,
                "text": 1,
                "tokens": 1,
                "document_id": 1,
                "document_name": 1,
                "page_number": 1,
            },
        )
        children = await cursor.to_list(length=None)

        if not children:
            logger.warning("Qdrant returned hits but MongoDB has no matching chunk metadata.")
            return AuditableSearchResult(
                chunks=[],
                documents_matched_pre_rbac=pre_rbac_count,
                documents_returned_post_rbac=0,
                restricted_documents_withheld=withheld,
                safe_query=safe_query,
            )

        # ── 5. BM25 Keyword Search ──────────────────────────────────────
        tokenized_corpus = [c.get("tokens") or self._tokenize(c["text"]) for c in children]
        bm25 = BM25Okapi(tokenized_corpus)
        tokenized_query = self._tokenize(query)
        bm25_scores = bm25.get_scores(tokenized_query)

        # ── 6. Build rank maps for both algorithms ──────────────────────
        qdrant_scores_ordered = np.array(
            [qdrant_score_map.get(c["chunk_id"], 0.0) for c in children],
            dtype=np.float32,
        )
        qdrant_rankings = np.argsort(qdrant_scores_ordered)[::-1]
        qdrant_rank_map = {idx: rank for rank, idx in enumerate(qdrant_rankings)}

        bm25_rankings = np.argsort(bm25_scores)[::-1]
        bm25_rank_map = {idx: rank for rank, idx in enumerate(bm25_rankings)}

        # ── 7. Reciprocal Rank Fusion (RRF) ────────────────────────────
        rrf_scores = np.array([
            (1.0 / (60.0 + qdrant_rank_map[idx])) + (1.0 / (60.0 + bm25_rank_map[idx]))
            for idx in range(len(children))
        ])

        # ── 8. Filter & Deduplicate by Parent ──────────────────────────
        top_rrf_indices = np.argsort(rrf_scores)[::-1]

        seen_parent_ids = []
        best_score_for_parent: Dict[str, float] = {}
        best_vector_similarity: Dict[str, float] = {}

        for idx in top_rrf_indices:
            v_score = float(qdrant_scores_ordered[idx])
            b_score = float(bm25_scores[idx])

            if v_score < settings.SIMILARITY_THRESHOLD and b_score <= 0:
                continue

            child = children[idx]
            parent_id = child.get("parent_id")

            if parent_id and parent_id not in best_score_for_parent:
                seen_parent_ids.append(parent_id)
                best_score_for_parent[parent_id] = float(rrf_scores[idx])
                best_vector_similarity[parent_id] = v_score

            if len(seen_parent_ids) >= top_k:
                break

        if not seen_parent_ids:
            logger.info("No chunks passed the similarity or lexical threshold")
            return AuditableSearchResult(
                chunks=[],
                documents_matched_pre_rbac=pre_rbac_count,
                documents_returned_post_rbac=0,
                restricted_documents_withheld=withheld,
                safe_query=safe_query,
            )

        # ── 9. Fetch Parent chunks from MongoDB ────────────────────────
        parent_cursor = db.parent_chunks.find(
            {"parent_id": {"$in": seen_parent_ids}},
            {"_id": 0, "parent_id": 1, "text": 1, "document_name": 1,
             "document_id": 1, "page_number": 1,
             "effective_date": 1, "doc_status": 1},
        )
        parent_docs = await parent_cursor.to_list(length=None)
        parent_map = {p["parent_id"]: p for p in parent_docs}

        # ── 10. Build final ranked results ─────────────────────────────
        chunks = []
        for parent_id in seen_parent_ids:
            parent = parent_map.get(parent_id)
            if not parent:
                continue
            chunks.append({
                "text":              parent["text"],
                "document_name":     parent["document_name"],
                "document_id":       parent["document_id"],
                "page_number":       parent.get("page_number"),
                "score":             best_score_for_parent[parent_id],
                "vector_similarity": best_vector_similarity[parent_id],
                "effective_date":    parent.get("effective_date", ""),
                "doc_status":        parent.get("doc_status", "Active"),
            })

        logger.info(
            f"✓ Retrieved {len(chunks)} parent chunks via Qdrant+BM25+RRF "
            f"| pre_rbac={pre_rbac_count} post_rbac={len(chunks)} "
            f"withheld={len(withheld)} "
            f"(top scores: {[round(r['score'], 4) for r in chunks[:3]]})"
        )

        return AuditableSearchResult(
            chunks=chunks,
            documents_matched_pre_rbac=pre_rbac_count,
            documents_returned_post_rbac=len(chunks),
            restricted_documents_withheld=withheld,
            safe_query=safe_query,
        )


retriever = Retriever()
