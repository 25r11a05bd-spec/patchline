from unittest.mock import patch

from app.config import Settings
from app.core import es_client


def _make_settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_unconfigured_returns_none():
    with patch.object(es_client, "get_settings", return_value=_make_settings()):
        assert es_client._build_client() is None


def test_endpoint_and_encoded_api_key():
    settings = _make_settings(
        es_endpoint="  https://my-project.es.us-east-1.aws.elastic.cloud/  ",
        es_api_key="  VnVhQ2ZHY0JDZGJrU0tFUnI  ",
    )
    with (
        patch.object(es_client, "get_settings", return_value=settings),
        patch.object(es_client, "AsyncElasticsearch") as mock_es,
    ):
        es_client._build_client()
        mock_es.assert_called_once_with(
            hosts=["https://my-project.es.us-east-1.aws.elastic.cloud"],
            api_key="VnVhQ2ZHY0JDZGJrU0tFUnI",
        )


def test_endpoint_and_id_secret_api_key():
    settings = _make_settings(
        es_endpoint="https://my-deployment.es.region.elastic-cloud.com:443",
        es_api_key="key_id_123:super_secret_456",
    )
    with (
        patch.object(es_client, "get_settings", return_value=settings),
        patch.object(es_client, "AsyncElasticsearch") as mock_es,
    ):
        es_client._build_client()
        mock_es.assert_called_once_with(
            hosts=["https://my-deployment.es.region.elastic-cloud.com:443"],
            api_key=("key_id_123", "super_secret_456"),
        )


def test_es_url_and_elasticsearch_aliases():
    settings = _make_settings(
        elasticsearch_url="https://alias.es.region.elastic.cloud/",
        elasticsearch_api_key="encoded_alias_key",
    )
    with (
        patch.object(es_client, "get_settings", return_value=settings),
        patch.object(es_client, "AsyncElasticsearch") as mock_es,
    ):
        es_client._build_client()
        mock_es.assert_called_once_with(
            hosts=["https://alias.es.region.elastic.cloud"],
            api_key="encoded_alias_key",
        )


def test_basic_auth_fallback_when_no_api_key():
    settings = _make_settings(
        es_url="http://localhost:9200",
        es_username="elastic",
        es_password="changeme",
    )
    with (
        patch.object(es_client, "get_settings", return_value=settings),
        patch.object(es_client, "AsyncElasticsearch") as mock_es,
    ):
        es_client._build_client()
        mock_es.assert_called_once_with(
            hosts=["http://localhost:9200"],
            basic_auth=("elastic", "changeme"),
        )


def test_cloud_id_fallback():
    settings = _make_settings(
        es_cloud_id="deployment:dXMtZWFzdC0x...",
        es_api_key="encoded_cloud_key",
    )
    with (
        patch.object(es_client, "get_settings", return_value=settings),
        patch.object(es_client, "AsyncElasticsearch") as mock_es,
    ):
        es_client._build_client()
        mock_es.assert_called_once_with(
            cloud_id="deployment:dXMtZWFzdC0x...",
            api_key="encoded_cloud_key",
        )
