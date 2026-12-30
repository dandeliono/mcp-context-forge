# -*- coding: utf-8 -*-
"""Location: ./tests/unit/mcpgateway/services/test_gateway_health_oauth_refresh.py
Copyright contributors to the MCP-CONTEXT-FORGE project
SPDX-License-Identifier: Apache-2.0

Unit tests for HEALTH_CHECK_OAUTH_REFRESH_ENABLED behavior on authorization_code gateways.
"""

# Standard
from contextlib import asynccontextmanager, contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

# Third-Party
import pytest

# First-Party
from mcpgateway.config import Settings
from mcpgateway.services.gateway_service import GatewayService
from mcpgateway.services.token_backends.base import ValidationToken


def _make_auth_code_gateway() -> MagicMock:
    """Create a minimal authorization_code gateway stub for health checks.

    Returns:
        Configured MagicMock gateway.
    """
    gateway = MagicMock()
    gateway.id = "gw-ibkr"
    gateway.name = "IBKR"
    gateway.url = "https://api.ibkr.com/v1/api/mcp-public"
    gateway.transport = "sse"
    gateway.enabled = True
    gateway.reachable = True
    gateway.ca_certificate = None
    gateway.ca_certificate_sig = None
    gateway.auth_type = "oauth"
    gateway.oauth_config = {"grant_type": "authorization_code"}
    gateway.auth_value = None
    gateway.auth_query_params = None
    gateway.sigv4_config = None
    gateway.client_cert = None
    gateway.client_key = None
    gateway.refresh_interval_seconds = None
    gateway.last_refresh_at = None
    return gateway


def _make_pinned_target(captured_headers: list[dict[str, str]]) -> MagicMock:
    """Create a fake pinned target that records request headers sent by SSE probe.

    Args:
        captured_headers: Mutable list receiving header dicts per probe.

    Returns:
        Mock pinned target object.
    """
    response = MagicMock()
    response.status_code = 200
    response.raise_for_status = MagicMock()

    @asynccontextmanager
    async def _stream_async(_client, _method, _url, *, headers=None, **_kwargs):
        """Record request headers and yield a stub HTTP response."""
        captured_headers.append(dict(headers or {}))
        yield response

    target = MagicMock()
    target.stream_async = _stream_async
    return target


@contextmanager
def _fake_db_session():
    """Yield a dummy SQLAlchemy session object."""
    yield MagicMock()


@asynccontextmanager
async def _fake_isolated_client(**_kwargs):
    """Yield a dummy async HTTP client."""
    yield MagicMock()


def test_health_check_oauth_refresh_enabled_defaults_true():
    """Default configuration keeps upstream refresh behavior enabled."""
    assert Settings.model_fields["health_check_oauth_refresh_enabled"].default is True


@pytest.mark.asyncio
async def test_health_check_skips_refresh_and_uses_valid_stored_token():
    """When disabled, a valid stored token is sent without calling get_user_token."""
    service = GatewayService()
    gateway = _make_auth_code_gateway()
    captured_headers: list[dict[str, str]] = []

    token_storage = MagicMock()
    token_storage.get_user_token = AsyncMock(return_value="should-not-be-called")
    token_storage.read_validation_token = AsyncMock(return_value=ValidationToken("valid", "valid-tok"))

    with (
        patch("mcpgateway.services.gateway_service.gateway_requires_credentials", return_value=False),
        patch("mcpgateway.services.gateway_service.fresh_db_session", side_effect=_fake_db_session),
        patch("mcpgateway.services.gateway_service.get_isolated_http_client", side_effect=_fake_isolated_client),
        patch("mcpgateway.services.gateway_service.build_client_ssl_context", return_value=None),
        patch("mcpgateway.services.gateway_service.resolve_pinned_target", new=AsyncMock(return_value=_make_pinned_target(captured_headers))),
        patch("mcpgateway.services.gateway_service.settings.health_check_oauth_refresh_enabled", False),
        patch("mcpgateway.services.token_storage_service.build_token_user_context", return_value={"email": "admin@example.com"}),
        patch("mcpgateway.services.token_storage_service.TokenStorageService", return_value=token_storage),
        patch.object(service, "_mark_gateway_reachable", new=AsyncMock()),
    ):
        await service._check_single_gateway_health(gateway, user_email="admin@example.com")

    token_storage.get_user_token.assert_not_awaited()
    token_storage.read_validation_token.assert_awaited_once_with("gw-ibkr", "admin@example.com")
    assert captured_headers == [{"Authorization": "Bearer valid-tok"}]


@pytest.mark.asyncio
async def test_health_check_skips_refresh_when_stored_token_expired():
    """When disabled and the access token is expired, probe unauthenticated without refreshing."""
    service = GatewayService()
    gateway = _make_auth_code_gateway()
    captured_headers: list[dict[str, str]] = []

    token_storage = MagicMock()
    token_storage.get_user_token = AsyncMock(return_value="should-not-be-called")
    token_storage.read_validation_token = AsyncMock(return_value=ValidationToken("expired"))

    with (
        patch("mcpgateway.services.gateway_service.gateway_requires_credentials", return_value=False),
        patch("mcpgateway.services.gateway_service.fresh_db_session", side_effect=_fake_db_session),
        patch("mcpgateway.services.gateway_service.get_isolated_http_client", side_effect=_fake_isolated_client),
        patch("mcpgateway.services.gateway_service.build_client_ssl_context", return_value=None),
        patch("mcpgateway.services.gateway_service.resolve_pinned_target", new=AsyncMock(return_value=_make_pinned_target(captured_headers))),
        patch("mcpgateway.services.gateway_service.settings.health_check_oauth_refresh_enabled", False),
        patch("mcpgateway.services.token_storage_service.build_token_user_context", return_value={"email": "admin@example.com"}),
        patch("mcpgateway.services.token_storage_service.TokenStorageService", return_value=token_storage),
        patch.object(service, "_mark_gateway_reachable", new=AsyncMock()),
    ):
        await service._check_single_gateway_health(gateway, user_email="admin@example.com")

    token_storage.get_user_token.assert_not_awaited()
    token_storage.read_validation_token.assert_awaited_once_with("gw-ibkr", "admin@example.com")
    assert captured_headers == [{}]


@pytest.mark.asyncio
async def test_health_check_refreshes_when_switch_enabled():
    """When enabled, health checks continue to call get_user_token."""
    service = GatewayService()
    gateway = _make_auth_code_gateway()
    captured_headers: list[dict[str, str]] = []

    token_storage = MagicMock()
    token_storage.get_user_token = AsyncMock(return_value="refreshed-tok")
    token_storage.read_validation_token = AsyncMock(return_value=None)

    with (
        patch("mcpgateway.services.gateway_service.gateway_requires_credentials", return_value=False),
        patch("mcpgateway.services.gateway_service.fresh_db_session", side_effect=_fake_db_session),
        patch("mcpgateway.services.gateway_service.get_isolated_http_client", side_effect=_fake_isolated_client),
        patch("mcpgateway.services.gateway_service.build_client_ssl_context", return_value=None),
        patch("mcpgateway.services.gateway_service.resolve_pinned_target", new=AsyncMock(return_value=_make_pinned_target(captured_headers))),
        patch("mcpgateway.services.gateway_service.settings.health_check_oauth_refresh_enabled", True),
        patch("mcpgateway.services.token_storage_service.build_token_user_context", return_value={"email": "admin@example.com"}),
        patch("mcpgateway.services.token_storage_service.TokenStorageService", return_value=token_storage),
        patch.object(service, "_mark_gateway_reachable", new=AsyncMock()),
    ):
        await service._check_single_gateway_health(gateway, user_email="admin@example.com")

    token_storage.get_user_token.assert_awaited_once_with("gw-ibkr", "admin@example.com")
    token_storage.read_validation_token.assert_not_awaited()
    assert captured_headers == [{"Authorization": "Bearer refreshed-tok"}]
