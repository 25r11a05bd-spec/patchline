import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Allow running tests even in environments where `pinecone` isn't installed yet.
if "pinecone" not in sys.modules:
    _fake_pinecone = types.ModuleType("pinecone")

    class _FakeServerlessSpec:
        def __init__(self, cloud: str, region: str):
            self.cloud = cloud
            self.region = region

    _fake_pinecone.Pinecone = MagicMock()
    _fake_pinecone.ServerlessSpec = _FakeServerlessSpec
    sys.modules["pinecone"] = _fake_pinecone

from app.config import Settings
from app.core import memory_store, pinecone_client


def _make_settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


@pytest.fixture(autouse=True)
def _reset_pinecone():
    pinecone_client.reset()
    yield
    pinecone_client.reset()


# ── pinecone_client tests ─────────────────────────────────────────────────────


def test_is_configured():
    with patch.object(pinecone_client, "get_settings", return_value=_make_settings()):
        assert pinecone_client.is_configured() is False

    with patch.object(
        pinecone_client,
        "get_settings",
        return_value=_make_settings(pinecone_api_key="pcsk_test", pinecone_index="finding-memory"),
    ):
        assert pinecone_client.is_configured() is True


async def test_get_index_uses_direct_host():
    settings = _make_settings(
        pinecone_api_key="pcsk_test",
        pinecone_host="https://finding-memory-abc.svc.pinecone.io",
    )
    mock_pc = MagicMock()
    mock_index = MagicMock()
    mock_pc.Index.return_value = mock_index

    with (
        patch.object(pinecone_client, "get_settings", return_value=settings),
        patch.object(pinecone_client, "Pinecone", return_value=mock_pc),
    ):
        idx = await pinecone_client.get_index()
        assert idx is mock_index
        mock_pc.Index.assert_called_once_with(host="https://finding-memory-abc.svc.pinecone.io")
        mock_pc.list_indexes.assert_not_called()


async def test_get_index_auto_creates_serverless_when_dimension_given():
    settings = _make_settings(
        pinecone_api_key="pcsk_test",
        pinecone_index="finding-memory",
        pinecone_cloud="aws",
        pinecone_region="us-east-1",
    )
    mock_pc = MagicMock()
    mock_listed = MagicMock()
    mock_listed.names.return_value = []
    mock_pc.list_indexes.return_value = mock_listed
    mock_index = MagicMock()
    mock_pc.Index.return_value = mock_index

    with (
        patch.object(pinecone_client, "get_settings", return_value=settings),
        patch.object(pinecone_client, "Pinecone", return_value=mock_pc),
    ):
        idx = await pinecone_client.get_index(dimension=256)
        assert idx is mock_index
        mock_pc.create_index.assert_called_once()
        kwargs = mock_pc.create_index.call_args.kwargs
        assert kwargs["name"] == "finding-memory"
        assert kwargs["dimension"] == 256
        assert kwargs["metric"] == "cosine"


async def test_get_index_raises_when_missing_and_no_dimension():
    settings = _make_settings(pinecone_api_key="pcsk_test", pinecone_index="missing-index")
    mock_pc = MagicMock()
    mock_listed = MagicMock()
    mock_listed.names.return_value = []
    mock_pc.list_indexes.return_value = mock_listed

    with (
        patch.object(pinecone_client, "get_settings", return_value=settings),
        patch.object(pinecone_client, "Pinecone", return_value=mock_pc),
    ):
        with pytest.raises(RuntimeError, match="missing-index"):
            await pinecone_client.get_index()


# ── memory_store tests ────────────────────────────────────────────────────────


async def test_index_finding_upserts_vector_with_clean_metadata():
    settings = _make_settings(rag_memory_enabled=True, pinecone_api_key="pcsk_test", pinecone_namespace="prod")
    mock_index = MagicMock()

    with (
        patch.object(memory_store, "get_settings", return_value=settings),
        patch.object(pinecone_client, "get_settings", return_value=settings),
        patch.object(pinecone_client, "get_index", new=AsyncMock(return_value=mock_index)),
        patch.object(memory_store.embeddings, "embed", new=AsyncMock(return_value=[0.1, 0.2, 0.3])),
    ):
        await memory_store.index_finding(
            owner_id="user-1",
            scan_id="scan-1",
            repo="org/repo",
            finding={"id": "f-1", "title": "SQLi", "category": None, "severity": "HIGH", "file": "db.py"},
        )

    mock_index.upsert.assert_called_once()
    kwargs = mock_index.upsert.call_args.kwargs
    assert kwargs["namespace"] == "prod"
    vec = kwargs["vectors"][0]
    assert vec["id"] == "scan-1:f-1"
    assert vec["values"] == [0.1, 0.2, 0.3]
    assert vec["metadata"]["ownerId"] == "user-1"
    assert vec["metadata"]["hasFix"] is False
    assert all(v is not None for v in vec["metadata"].values())


async def test_record_fix_outcome_updates_existing_vector():
    settings = _make_settings(rag_memory_enabled=True, pinecone_api_key="pcsk_test")
    mock_index = MagicMock()
    mock_index.fetch.return_value = {"vectors": {"scan-1:f-1": {"metadata": {"ownerId": "user-1"}}}}

    with (
        patch.object(memory_store, "get_settings", return_value=settings),
        patch.object(pinecone_client, "get_settings", return_value=settings),
        patch.object(pinecone_client, "get_index", new=AsyncMock(return_value=mock_index)),
    ):
        await memory_store.record_fix_outcome(
            scan_id="scan-1",
            finding_id="f-1",
            summary="Use parameterized queries",
            verified=True,
            method="semgrep_rescan",
        )

    mock_index.update.assert_called_once()
    kwargs = mock_index.update.call_args.kwargs
    assert kwargs["id"] == "scan-1:f-1"
    assert kwargs["set_metadata"]["hasFix"] is True
    assert kwargs["set_metadata"]["fixSummary"] == "Use parameterized queries"
    assert kwargs["set_metadata"]["fixVerified"] is True
    mock_index.upsert.assert_not_called()


async def test_record_fix_outcome_upserts_when_missing():
    settings = _make_settings(rag_memory_enabled=True, pinecone_api_key="pcsk_test")
    mock_index = MagicMock()
    mock_index.fetch.return_value = {"vectors": {}}

    with (
        patch.object(memory_store, "get_settings", return_value=settings),
        patch.object(pinecone_client, "get_settings", return_value=settings),
        patch.object(pinecone_client, "get_index", new=AsyncMock(return_value=mock_index)),
        patch.object(memory_store.embeddings, "embed", new=AsyncMock(return_value=[0.5, 0.5])),
    ):
        await memory_store.record_fix_outcome(
            scan_id="scan-2",
            finding_id="f-2",
            summary="Escape HTML output",
            verified=False,
            method="ai_verify",
            finding={"id": "f-2", "title": "XSS", "file": "view.tsx"},
            owner_id="user-2",
            repo="org/web",
        )

    mock_index.upsert.assert_called_once()
    vec = mock_index.upsert.call_args.kwargs["vectors"][0]
    assert vec["id"] == "scan-2:f-2"
    assert vec["metadata"]["hasFix"] is True
    assert vec["metadata"]["title"] == "XSS"


async def test_retrieve_similar_owner_scoped_and_threshold():
    settings = _make_settings(
        rag_memory_enabled=True,
        embedding_provider="azure_openai",
        pinecone_api_key="pcsk_test",
    )
    mock_index = MagicMock()
    mock_index.query.return_value = {
        "matches": [
            {
                "score": 0.88,
                "metadata": {
                    "scanId": "scan-1",
                    "findingId": "f-1",
                    "repo": "org/repo",
                    "title": "SQL Injection",
                    "hasFix": True,
                    "fixSummary": "Parameterized query",
                    "fixVerified": True,
                },
            },
            {
                "score": 0.15,  # below MIN_SIMILARITY_THRESHOLD (0.35)
                "metadata": {
                    "scanId": "scan-9",
                    "findingId": "f-9",
                    "title": "Unrelated",
                    "hasFix": True,
                    "fixSummary": "Something else",
                    "fixVerified": True,
                },
            },
        ]
    }

    with (
        patch.object(memory_store, "get_settings", return_value=settings),
        patch.object(pinecone_client, "get_settings", return_value=settings),
        patch.object(pinecone_client, "get_index", new=AsyncMock(return_value=mock_index)),
        patch.object(memory_store.embeddings, "embed", new=AsyncMock(return_value=[0.1, 0.2])),
    ):
        results = await memory_store.retrieve_similar("user-1", {"id": "f-new", "title": "SQLi"}, top_k=3)

    assert len(results) == 1
    assert results[0]["source"] == "owner"
    assert results[0]["similarity"] == 0.88
    assert results[0]["fixSummary"] == "Parameterized query"


async def test_retrieve_similar_falls_back_to_community():
    settings = _make_settings(
        rag_memory_enabled=True,
        embedding_provider="azure_openai",
        pinecone_api_key="pcsk_test",
    )
    mock_index = MagicMock()
    # First two calls are owner-scoped (empty), third is community (match)
    mock_index.query.side_effect = [
        {"matches": []},
        {"matches": []},
        {
            "matches": [
                {
                    "score": 0.72,
                    "metadata": {
                        "scanId": "scan-comm",
                        "findingId": "f-comm",
                        "repo": "other/repo",
                        "title": "Command Injection",
                        "hasFix": True,
                        "fixSummary": "Use subprocess list args",
                        "fixVerified": True,
                    },
                }
            ]
        },
    ]

    with (
        patch.object(memory_store, "get_settings", return_value=settings),
        patch.object(pinecone_client, "get_settings", return_value=settings),
        patch.object(pinecone_client, "get_index", new=AsyncMock(return_value=mock_index)),
        patch.object(memory_store.embeddings, "embed", new=AsyncMock(return_value=[0.1, 0.2])),
    ):
        results = await memory_store.retrieve_similar("user-1", {"id": "f-new", "title": "CMDi"}, top_k=3)

    assert len(results) == 1
    assert results[0]["source"] == "community"
    assert results[0]["findingId"] == "f-comm"
