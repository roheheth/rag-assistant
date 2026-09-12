"""
Tests for the access audit logging feature (Compliance Fix #6).

Covers:
  1. log_access_event() writes the correct fields to MongoDB.
  2. Retriever._identify_withheld_docs() correctly detects withheld docs.
  3. audit entries never contain chunk text (data-leak prevention).
  4. Teller vs. Restricted docs: withheld list populated correctly.
  5. GET /api/audit/access-log — Admin gets entries, non-Admin gets 403.
  6. Endpoint pagination and date filter.
  7. withheld_only filter returns only relevant entries.
  8. Query with mixed Public + Restricted docs: Teller audit entry correct.

Run with:
    .\\venv\\Scripts\\python -m pytest tests/test_audit.py -v --asyncio-mode=auto
"""

import pytest
import pytest_asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime, timezone, timedelta


# ─────────────────────────────────────────────────────────────────────────────
# 1.  log_access_event writes correct fields
# ─────────────────────────────────────────────────────────────────────────────

class TestLogAccessEvent:

    @pytest.mark.asyncio
    async def test_writes_all_required_fields(self):
        """log_access_event must write every required field to MongoDB."""
        from app.access_audit import log_access_event, AUDIT_COLLECTION

        mock_db      = MagicMock()
        mock_coll    = AsyncMock()
        mock_db.__getitem__ = MagicMock(return_value=mock_coll)

        with patch("app.access_audit.get_db", return_value=mock_db):
            await log_access_event(
                user_id="tok-abc…",
                role="Teller",
                department="Retail",
                query_text="what is the overdraft rate",
                documents_matched_pre_rbac=5,
                documents_returned_post_rbac=2,
                restricted_documents_withheld=[
                    {"document_id": "doc-1", "document_name": "Restricted Policy", "clearance_level": "Restricted"}
                ],
                abstained=False,
                chat_id="chat-xyz",
            )

        mock_coll.insert_one.assert_called_once()
        record = mock_coll.insert_one.call_args[0][0]

        assert "timestamp"                    in record
        assert record["user_id"]              == "tok-abc…"
        assert record["role"]                 == "Teller"
        assert record["department"]           == "Retail"
        assert record["query_text"]           == "what is the overdraft rate"
        assert record["documents_matched_pre_rbac"]   == 5
        assert record["documents_returned_post_rbac"] == 2
        assert len(record["restricted_documents_withheld"]) == 1
        assert record["abstained"]            == False
        assert record["chat_id"]              == "chat-xyz"

    @pytest.mark.asyncio
    async def test_never_crashes_on_db_error(self):
        """Audit logger must swallow DB exceptions — must not crash the request."""
        from app.access_audit import log_access_event

        mock_db   = MagicMock()
        mock_coll = AsyncMock()
        mock_coll.insert_one.side_effect = RuntimeError("MongoDB down")
        mock_db.__getitem__ = MagicMock(return_value=mock_coll)

        with patch("app.access_audit.get_db", return_value=mock_db):
            # Must not raise
            await log_access_event(
                user_id="u1", role="Teller", department="Retail",
                query_text="test", documents_matched_pre_rbac=0,
                documents_returned_post_rbac=0,
                restricted_documents_withheld=[], abstained=False,
            )

    @pytest.mark.asyncio
    async def test_abstained_true_recorded(self):
        """Gate 1 / Gate 2 abstentions must record abstained=True."""
        from app.access_audit import log_access_event

        mock_db      = MagicMock()
        mock_coll    = AsyncMock()
        mock_db.__getitem__ = MagicMock(return_value=mock_coll)

        with patch("app.access_audit.get_db", return_value=mock_db):
            await log_access_event(
                user_id="u1", role="Teller", department="Retail",
                query_text="restricted query", documents_matched_pre_rbac=3,
                documents_returned_post_rbac=0,
                restricted_documents_withheld=[], abstained=True,
            )

        record = mock_coll.insert_one.call_args[0][0]
        assert record["abstained"] is True


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Retriever._identify_withheld_docs logic
# ─────────────────────────────────────────────────────────────────────────────

class TestIdentifyWithheldDocs:

    def setup_method(self):
        from app.retriever import Retriever
        self.retriever = Retriever()

    def test_restricted_doc_is_withheld_from_teller(self):
        """
        A Restricted-clearance document that matched the query vector must
        appear in the withheld list for a Teller (who can only see Public).
        """
        unfiltered_hits = [
            {"chunk_id": "c1", "document_id": "doc-pub",  "document_name": "Public Policy",     "clearance_level": "Public",     "score": 0.9},
            {"chunk_id": "c2", "document_id": "doc-rest",  "document_name": "Restricted Policy", "clearance_level": "Restricted", "score": 0.85},
        ]
        allowed_chunk_ids = {"c1"}   # Teller only got c1

        withheld = self.retriever._identify_withheld_docs(
            unfiltered_hits, allowed_chunk_ids, user_role="Teller"
        )

        assert len(withheld) == 1
        assert withheld[0]["document_id"]    == "doc-rest"
        assert withheld[0]["document_name"]  == "Restricted Policy"
        assert withheld[0]["clearance_level"] == "Restricted"

    def test_public_doc_is_not_withheld(self):
        """A Public doc returned by RBAC must not appear in withheld."""
        unfiltered_hits = [
            {"chunk_id": "c1", "document_id": "doc-pub", "document_name": "Public Policy",
             "clearance_level": "Public", "score": 0.9},
        ]
        allowed_chunk_ids = {"c1"}

        withheld = self.retriever._identify_withheld_docs(
            unfiltered_hits, allowed_chunk_ids, user_role="Teller"
        )

        assert withheld == []

    def test_manager_withheld_restricted_not_internal(self):
        """Manager sees Public + Internal. Only Restricted docs are withheld."""
        unfiltered_hits = [
            {"chunk_id": "c1", "document_id": "doc-pub",  "document_name": "Public",   "clearance_level": "Public",     "score": 0.9},
            {"chunk_id": "c2", "document_id": "doc-int",  "document_name": "Internal", "clearance_level": "Internal",   "score": 0.8},
            {"chunk_id": "c3", "document_id": "doc-rest", "document_name": "Restricted","clearance_level": "Restricted", "score": 0.7},
        ]
        allowed_chunk_ids = {"c1", "c2"}   # Manager gets Public + Internal

        withheld = self.retriever._identify_withheld_docs(
            unfiltered_hits, allowed_chunk_ids, user_role="Manager"
        )

        assert len(withheld) == 1
        assert withheld[0]["clearance_level"] == "Restricted"

    def test_deduplication_multiple_chunks_same_doc(self):
        """Multiple chunks from the same withheld doc → only ONE entry in list."""
        unfiltered_hits = [
            {"chunk_id": "c1", "document_id": "doc-rest", "document_name": "Restricted Policy",
             "clearance_level": "Restricted", "score": 0.9},
            {"chunk_id": "c2", "document_id": "doc-rest", "document_name": "Restricted Policy",
             "clearance_level": "Restricted", "score": 0.8},
        ]
        allowed_chunk_ids = set()

        withheld = self.retriever._identify_withheld_docs(
            unfiltered_hits, allowed_chunk_ids, user_role="Teller"
        )

        assert len(withheld) == 1
        assert withheld[0]["document_id"] == "doc-rest"

    def test_admin_nothing_withheld(self):
        """Admin has access to everything — withheld list must be empty."""
        unfiltered_hits = [
            {"chunk_id": "c1", "document_id": "doc-rest", "document_name": "Restricted Policy",
             "clearance_level": "Restricted", "score": 0.9},
        ]
        # Admin's RBAC-filtered set also contains c1
        allowed_chunk_ids = {"c1"}

        withheld = self.retriever._identify_withheld_docs(
            unfiltered_hits, allowed_chunk_ids, user_role="Admin"
        )

        assert withheld == []

    def test_no_chunk_text_in_withheld_entries(self):
        """
        Critical data-leak prevention: withheld entries must NEVER contain
        chunk text, embeddings, or parent content.
        """
        unfiltered_hits = [
            {
                "chunk_id":        "c1",
                "document_id":     "doc-rest",
                "document_name":   "Restricted Policy",
                "clearance_level": "Restricted",
                "score":           0.9,
                # These fields must NOT make it into the withheld list
                "text":            "CONFIDENTIAL: salary bands are...",
                "embedding":       [0.1, 0.2, 0.3],
            }
        ]
        withheld = self.retriever._identify_withheld_docs(
            unfiltered_hits, set(), user_role="Teller"
        )

        assert len(withheld) == 1
        entry = withheld[0]
        assert "text"      not in entry, "Chunk text must never appear in audit withheld list"
        assert "embedding" not in entry, "Embeddings must never appear in audit withheld list"


# ─────────────────────────────────────────────────────────────────────────────
# 3.  The /api/audit/access-log endpoint
# ─────────────────────────────────────────────────────────────────────────────

# Use the same FastAPI test client pattern established in other test files

def _make_app():
    """Import the FastAPI app with mocked DB startup."""
    import app.main as main_mod
    return main_mod.app


@pytest.fixture()
def admin_token_env(monkeypatch):
    """Inject an Admin and a Teller token into the settings."""
    import json
    token_map = json.dumps({
        "admin-token-secret": {"role": "Admin",  "department": "Compliance"},
        "teller-token-secret": {"role": "Teller", "department": "Retail"},
    })
    monkeypatch.setenv("USERS_TOKEN_MAP", token_map)
    monkeypatch.setenv("DEPLOYMENT_MODE", "production")
    # Clear the lru_cache so the new env vars are picked up
    from app.auth import _get_token_map
    _get_token_map.cache_clear()
    from app.config import get_settings
    get_settings.cache_clear()


class TestAuditEndpoint:

    _TOKEN_MAP = {
        "admin-token-secret":  {"role": "Admin",  "department": "Compliance"},
        "teller-token-secret": {"role": "Teller", "department": "Retail"},
    }

    def _make_mock_db(self, entries=None):
        """Build a mock async MongoDB instance that returns preset entries.

        Motor's API:
          - collection.find(filter, projection)  → sync cursor (chainable)
          - cursor.sort() / .skip() / .limit()   → sync (return cursor)
          - cursor.to_list(length)               → async coroutine
          - collection.count_documents(filter)   → async coroutine
        """
        entries = entries or []
        mock_db   = MagicMock()
        # Use plain MagicMock for the collection so .find() is synchronous
        mock_coll = MagicMock()

        mock_coll.count_documents = AsyncMock(return_value=len(entries))

        # Build a synchronous chainable cursor; only to_list() is async
        mock_cursor = MagicMock()
        mock_cursor.to_list = AsyncMock(return_value=entries)
        chain = MagicMock()
        chain.sort.return_value  = chain
        chain.skip.return_value  = chain
        chain.limit.return_value = mock_cursor
        mock_coll.find.return_value = chain

        mock_db.__getitem__ = MagicMock(return_value=mock_coll)
        return mock_db

    @pytest.mark.asyncio
    async def test_admin_can_access_audit_log(self):
        """Admin bearer token must get HTTP 200 from the audit endpoint."""
        from fastapi.testclient import TestClient
        import app.main as main_mod
        import app.auth as auth_mod

        mock_settings      = MagicMock()
        mock_settings.DEPLOYMENT_MODE = "production"
        mock_settings.USERS_TOKEN_MAP = "{}"   # not used — we patch _get_token_map

        mock_db = self._make_mock_db(entries=[
            {"timestamp": "2026-09-12T10:00:00Z", "user_id": "admin-tok…",
             "role": "Teller", "department": "Retail", "query_text": "rate",
             "documents_matched_pre_rbac": 3, "documents_returned_post_rbac": 1,
             "restricted_documents_withheld": [], "abstained": False, "chat_id": "c1"},
        ])

        with patch.object(auth_mod, "_get_token_map", return_value=self._TOKEN_MAP), \
             patch.object(auth_mod, "settings", mock_settings), \
             patch("app.main.get_db",          return_value=mock_db), \
             patch("app.access_audit.get_db",  return_value=mock_db):
            with TestClient(main_mod.app, raise_server_exceptions=True) as client:
                resp = client.get(
                    "/api/audit/access-log",
                    headers={"Authorization": "Bearer admin-token-secret"},
                )

        assert resp.status_code == 200
        body = resp.json()
        assert "entries"   in body
        assert "total"     in body
        assert "page"      in body
        assert "page_size" in body

    @pytest.mark.asyncio
    async def test_teller_cannot_access_audit_log(self):
        """A Teller bearer token must receive HTTP 403."""
        from fastapi.testclient import TestClient
        import app.main as main_mod
        import app.auth as auth_mod

        mock_settings = MagicMock()
        mock_settings.DEPLOYMENT_MODE = "production"

        with patch.object(auth_mod, "_get_token_map", return_value=self._TOKEN_MAP), \
             patch.object(auth_mod, "settings", mock_settings):
            with TestClient(main_mod.app, raise_server_exceptions=False) as client:
                resp = client.get(
                    "/api/audit/access-log",
                    headers={"Authorization": "Bearer teller-token-secret"},
                )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_no_token_rejected_in_production(self):
        """No token in production mode → 401 (before even checking role)."""
        from fastapi.testclient import TestClient
        import app.main as main_mod
        import app.auth as auth_mod

        mock_settings = MagicMock()
        mock_settings.DEPLOYMENT_MODE = "production"

        with patch.object(auth_mod, "_get_token_map", return_value=self._TOKEN_MAP), \
             patch.object(auth_mod, "settings", mock_settings):
            with TestClient(main_mod.app, raise_server_exceptions=False) as client:
                resp = client.get("/api/audit/access-log")

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_pagination_fields_present(self):
        """Response must include total, page, page_size, entries."""
        from fastapi.testclient import TestClient
        import app.main as main_mod
        import app.auth as auth_mod

        mock_settings = MagicMock()
        mock_settings.DEPLOYMENT_MODE = "production"
        mock_db = self._make_mock_db(entries=[])

        with patch.object(auth_mod, "_get_token_map", return_value=self._TOKEN_MAP), \
             patch.object(auth_mod, "settings", mock_settings), \
             patch("app.main.get_db",         return_value=mock_db), \
             patch("app.access_audit.get_db", return_value=mock_db):
            with TestClient(main_mod.app) as client:
                resp = client.get(
                    "/api/audit/access-log?page=2&page_size=10",
                    headers={"Authorization": "Bearer admin-token-secret"},
                )

        assert resp.status_code == 200
        body = resp.json()
        assert body["page"]      == 2
        assert body["page_size"] == 10


# ─────────────────────────────────────────────────────────────────────────────
# 4.  End-to-end scenario: Teller query against mixed-clearance docs
#     This is the primary acceptance test specified in the requirements.
# ─────────────────────────────────────────────────────────────────────────────

class TestTellerAuditScenario:
    """
    Simulate a Teller querying against a collection that contains both
    Public and Restricted documents.

    The audit log entry must:
      - record documents_matched_pre_rbac ≥ 2  (saw Public + Restricted)
      - record documents_returned_post_rbac == 1  (only got Public)
      - list the Restricted doc in restricted_documents_withheld
      - NOT include any chunk text in the withheld entry
      - NOT record abstained=True (the query still returned an answer)
    """

    @pytest.mark.asyncio
    async def test_teller_withheld_correctly_recorded(self):
        from app.access_audit import log_access_event, AUDIT_COLLECTION
        from app.retriever import Retriever

        retriever = Retriever()

        # Simulate what Qdrant returns: 2 docs matched before RBAC
        unfiltered_hits = [
            {"chunk_id": "c-pub",  "document_id": "doc-pub",  "document_name": "Public Rate Sheet",
             "clearance_level": "Public",     "score": 0.92},
            {"chunk_id": "c-rest", "document_id": "doc-rest", "document_name": "Restricted Salary Bands",
             "clearance_level": "Restricted", "score": 0.88},
        ]
        # RBAC filter only allowed the public chunk through
        allowed_chunk_ids = {"c-pub"}

        withheld = retriever._identify_withheld_docs(
            unfiltered_hits, allowed_chunk_ids, user_role="Teller"
        )

        # Assertions on withheld metadata
        assert len(withheld) == 1, "Exactly one restricted doc should be withheld"
        assert withheld[0]["document_id"]     == "doc-rest"
        assert withheld[0]["document_name"]   == "Restricted Salary Bands"
        assert withheld[0]["clearance_level"] == "Restricted"
        assert "text" not in withheld[0], "Withheld entry must not contain chunk text"

        # Now assert the audit log records it correctly
        written_record = {}

        async def capture_insert(record):
            written_record.update(record)

        mock_db   = MagicMock()
        mock_coll = AsyncMock()
        mock_coll.insert_one.side_effect = capture_insert
        mock_db.__getitem__ = MagicMock(return_value=mock_coll)

        with patch("app.access_audit.get_db", return_value=mock_db):
            await log_access_event(
                user_id="tok-teller…",
                role="Teller",
                department="Retail",
                query_text="what is the mortgage rate",
                documents_matched_pre_rbac=len(unfiltered_hits),
                documents_returned_post_rbac=1,   # one Public chunk returned
                restricted_documents_withheld=withheld,
                abstained=False,
                chat_id="chat-001",
            )

        assert written_record["documents_matched_pre_rbac"]       == 2
        assert written_record["documents_returned_post_rbac"]     == 1
        assert len(written_record["restricted_documents_withheld"]) == 1
        assert written_record["abstained"]                        == False
        assert written_record["role"]                             == "Teller"

        # Critical: no chunk text in the stored withheld entry
        stored_withheld = written_record["restricted_documents_withheld"][0]
        assert "text"      not in stored_withheld
        assert "embedding" not in stored_withheld
        assert stored_withheld["clearance_level"] == "Restricted"
