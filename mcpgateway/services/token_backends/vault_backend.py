# -*- coding: utf-8 -*-
"""Location: ./mcpgateway/services/token_backends/vault_backend.py
Copyright contributors to the MCP-CONTEXT-FORGE project
SPDX-License-Identifier: Apache-2.0

Vault token storage backend.

Stores OAuth tokens in HashiCorp Vault KV v2 using httpx for HTTP API calls.
Path structure: {mount}/data/{prefix}/{team_id}/{server_id}/{url-encoded-email}
where server_id is SHA-256 hash of gateways.url (mcp_url).
"""

import asyncio
from contextvars import ContextVar
import hashlib
import logging
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from urllib.parse import quote

import httpx
from sqlalchemy.orm import Session

from mcpgateway.common.validators import SecurityValidator
from mcpgateway.config import Settings
from mcpgateway.db import Gateway, fresh_db_session
from mcpgateway.services.oauth_manager import OAuthError, OAuthInvalidGrantError, OAuthManager, parse_expires_in

from .base import AbstractTokenBackend, AccessTokenDetails, TokenReauthorizationRequired, TokenRecord, ValidationToken
from .refresh_helpers import apply_omit_resource_and_normalize, check_private_gateway_access, compute_effective_refresh_threshold, compute_prior_ttl

logger = logging.getLogger(__name__)
_VaultRefreshResult = tuple[Optional[str], Optional[str], Optional[BaseException]]
_vault_inflight_refreshes: dict[tuple[asyncio.AbstractEventLoop, str, str | None, str], asyncio.Task[_VaultRefreshResult]] = {}
_last_vault_refresh_outcome: ContextVar[str | None] = ContextVar("_vault_last_refresh_outcome", default=None)


def _parse_expires_at(raw: str) -> datetime:
    """Parse a stored ISO-8601 expiry as a timezone-aware UTC datetime.

    Args:
        raw: ISO-8601 timestamp, optionally ending in ``Z``.

    Returns:
        A timezone-aware datetime. A naive value is read as UTC.

    Examples:
        >>> _parse_expires_at("2030-01-01T00:00:00Z").tzinfo is not None
        True
        >>> _parse_expires_at("2030-01-01T00:00:00").utcoffset().total_seconds()
        0.0
    """
    expires_at = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    return expires_at


class VaultConnectionError(Exception):
    """Raised when Vault is unreachable or returns server errors."""


class VaultAuthError(Exception):
    """Raised when Vault authentication fails (403)."""


class VaultTokenBackend(AbstractTokenBackend):
    """
    Vault KV v2 token storage backend.

    Features:
    - Resolves gateway_id → gateways.url → server_id (SHA-256 hash)
    - Constructs path: {mount}/data/{prefix}/{team_id}/{server_id}/{url-encoded-email}
    - Stores tokens plain-text in Vault (Vault encrypts at rest)
    - Retry logic (3 attempts with exponential backoff)
    - Optional in-memory token cache with TTL (class-level so it persists across requests)
    """

    # Class-level token cache shared across all instances in the process.
    # Keyed by (team_id, server_id, email); values are {token, cache_expires}.
    # Must be class-level: VaultTokenBackend is instantiated per-request, so an
    # instance-level cache would be discarded at the end of every request.
    # OrderedDict preserves insertion order AND supports move_to_end(), which is
    # required for correct LRU eviction (popitem(last=False) removes the entry
    # that was accessed least recently).
    _token_cache: OrderedDict[tuple[str, str, str], dict[str, Any]] = OrderedDict()

    # Sentinel to log the cleanup no-op warning only once per process.
    _cleanup_warned: bool = False

    # Per-(gateway_id, team_id, email) asyncio locks that serialise concurrent
    # near-expiry refresh calls.  Without this, two concurrent requests that both
    # see a near-expiry token both call the IdP; against a rotating-refresh-token
    # IdP the losing call receives invalid_grant and then calls revoke_user_tokens(),
    # deleting the token the winning call just stored.
    #
    # _refresh_locks_mutex guards mutations to the dict itself; individual per-key
    # locks are asyncio.Lock() instances that serialise the refresh critical section.
    _refresh_locks: dict[tuple[str, str, str], "asyncio.Lock"] = {}
    _refresh_locks_mutex: "asyncio.Lock | None" = None

    def __init__(self, db: Session, settings: Settings):
        """Initialize Vault backend.

        Args:
            db: SQLAlchemy session (for gateway_id → gateways.url resolution)
            settings: Application settings
        """
        self.db = db
        self.settings = settings

        # Vault connection
        self.vault_addr = settings.vault_addr
        self.vault_token = settings.vault_token.get_secret_value() if settings.vault_token else None
        self.vault_namespace = settings.vault_namespace or None
        self.mount = settings.vault_kv_mount
        self.prefix = settings.vault_kv_path_prefix
        self.tls_verify = settings.vault_tls_verify

        if not self.vault_token:
            raise ValueError("VAULT_TOKEN is required when OAUTH_TOKEN_BACKEND=vault")

        # Cache configuration — always initialised so attribute access is safe
        # regardless of whether the cache is currently enabled.
        self.cache_enabled = settings.vault_token_cache_enabled
        self.cache_ttl = settings.vault_token_cache_ttl
        self.cache_max_size = settings.vault_token_cache_max_size

    def _hash_server_id(self, mcp_url: str) -> str:
        """Hash mcp_url to stable server_id (first 16 hex chars of SHA-256).

        16 hex characters = 64-bit prefix, which provides ~2^32 birthday-collision
        resistance (i.e., collisions become probable only around 4 billion distinct
        gateway URLs). The previous 8-char (32-bit) truncation became probable
        around 65,536 URLs for large deployments.

        Args:
            mcp_url: Gateway URL (e.g., https://mcp.github.acme.com)

        Returns:
            16-character hex string
        """
        return hashlib.sha256(mcp_url.encode()).hexdigest()[:16]

    def _construct_vault_path(self, team_id: str | None, mcp_url: str, app_user_email: str) -> str:
        """Construct full Vault KV v2 path.

        Args:
            team_id: Team identifier (or None for shared fallback path)
            mcp_url: Gateway URL (will be hashed to server_id)
            app_user_email: User email (will be URL-encoded)

        Returns:
            Full Vault path (e.g., secret/data/contextforge/oauth/engineering/647ad7b3/alice%40example.com)
            or shared fallback path when team_id is None: secret/data/contextforge/oauth/shared/647ad7b3/alice%40example.com
        """
        server_id = self._hash_server_id(mcp_url)
        email_encoded = quote(app_user_email, safe="")
        # URL-encode team_id to prevent path traversal if a future caller passes a slug
        # or display name containing '/' or other path separators. UUIDs (current callers)
        # are unaffected — quote("uuid-string", safe="") is a no-op for hex-dash strings.
        team_segment = quote(team_id, safe="") if team_id else "shared"
        return f"{self.mount}/data/{self.prefix}/{team_segment}/{server_id}/{email_encoded}"

    def _construct_metadata_path(self, team_id: str | None, mcp_url: str, app_user_email: str) -> str:
        """Construct Vault KV v2 metadata path (for hard delete).

        Args:
            team_id: Team identifier (or None for shared fallback path)
            mcp_url: Gateway URL
            app_user_email: User email

        Returns:
            Metadata path (e.g., secret/metadata/contextforge/oauth/engineering/647ad7b3/alice%40example.com)
            or shared fallback path when team_id is None
        """
        server_id = self._hash_server_id(mcp_url)
        email_encoded = quote(app_user_email, safe="")
        # URL-encode team_id for the same reason as _construct_vault_path above.
        team_segment = quote(team_id, safe="") if team_id else "shared"
        return f"{self.mount}/metadata/{self.prefix}/{team_segment}/{server_id}/{email_encoded}"

    def _construct_credentials_path(self, team_id: str | None, mcp_url: str) -> str:
        """Construct Vault KV v2 path for OAuth credentials.

        OAuth credentials (client_id/client_secret/etc) are stored per team to enable
        multi-team same-URL scenarios where each team has independent OAuth apps.

        Args:
            team_id: Team identifier (or None for shared fallback path)
            mcp_url: Gateway URL (will be hashed to server_id)

        Returns:
            Vault path (e.g., secret/data/contextforge/oauth/credentials/engineering/647ad7b3)
            or shared fallback path when team_id is None
        """
        server_id = self._hash_server_id(mcp_url)
        # URL-encode team_id for the same reason as _construct_vault_path and
        # _construct_metadata_path — future callers passing slugs/display names
        # instead of UUIDs cannot inject path separators. No-op for current callers.
        team_segment = quote(team_id, safe="") if team_id else "shared"
        return f"{self.mount}/data/{self.prefix}/credentials/{team_segment}/{server_id}"

    async def _vault_request(self, method: str, path: str, data: dict | None = None) -> dict | None:
        """Make HTTP request to Vault with retry logic.

        Args:
            method: HTTP method (GET, POST, DELETE)
            path: Vault API path (relative to /v1/)
            data: Request body (for POST)

        Returns:
            JSON response or None if 404

        Raises:
            VaultConnectionError: If Vault unreachable after retries
            VaultAuthError: If authentication fails (403)
        """
        headers = {"X-Vault-Token": self.vault_token}
        if self.vault_namespace:
            headers["X-Vault-Namespace"] = self.vault_namespace

        url = f"{self.vault_addr}/v1/{path}"

        for attempt in range(3):
            try:
                async with httpx.AsyncClient(verify=self.tls_verify, timeout=10.0) as client:
                    if method == "GET":
                        resp = await client.get(url, headers=headers)
                    elif method == "POST":
                        resp = await client.post(url, headers=headers, json=data)
                    elif method == "DELETE":
                        resp = await client.delete(url, headers=headers)
                    else:
                        raise ValueError(f"Unsupported HTTP method: {method}")

                    # Handle 404 as "not found" (expected for missing tokens)
                    if resp.status_code == 404:
                        return None

                    # Raise for other errors
                    resp.raise_for_status()

                    # Return JSON response, or empty dict for DELETE / no-body responses.
                    # Log a warning when a non-404 success has no body — this usually
                    # means a misconfigured mount path or an unexpected Vault response.
                    if not resp.content:
                        if method != "DELETE":
                            logger.warning(
                                "Vault returned empty body for %s %s (status=%d); check mount path and path prefix configuration",
                                method,
                                SecurityValidator.sanitize_log_message(path),
                                resp.status_code,
                            )
                        return {}
                    return resp.json()

            except (httpx.ConnectTimeout, httpx.ConnectError, httpx.ReadTimeout) as e:
                # Retry on network errors
                if attempt < 2:
                    logger.warning(
                        "Vault request attempt %d failed with %s: %s",
                        attempt + 1,
                        type(e).__name__,
                        SecurityValidator.sanitize_log_message(str(e)),
                    )
                    await asyncio.sleep(2**attempt)  # 1s, 2s
                    continue
                logger.error(
                    "Vault unreachable after 3 attempts: %s. Error: %s: %s",
                    SecurityValidator.sanitize_log_message(url),
                    type(e).__name__,
                    SecurityValidator.sanitize_log_message(str(e)),
                )
                raise VaultConnectionError("Credential storage unavailable") from e

            except httpx.HTTPStatusError as e:
                # Retry on 5xx server errors
                if e.response.status_code >= 500 and attempt < 2:
                    logger.warning(
                        "Vault returned %d on attempt %d: %s",
                        e.response.status_code,
                        attempt + 1,
                        SecurityValidator.sanitize_log_message(str(e)),
                    )
                    await asyncio.sleep(2**attempt)  # 1s, 2s
                    continue
                # Don't retry 4xx client errors
                if e.response.status_code == 403:
                    logger.critical("Vault auth failure - VAULT_TOKEN invalid or expired")
                    raise VaultAuthError("VAULT_TOKEN invalid or expired") from e
                # Wrap all terminal HTTP errors (non-403 4xx, or exhausted 5xx) as
                # VaultConnectionError so every caller gets one of the two declared
                # exception types — no raw httpx.HTTPStatusError escapes to callers
                # that only catch (VaultConnectionError, VaultAuthError).
                logger.error(
                    "Vault returned HTTP %d for %s %s",
                    e.response.status_code,
                    method,
                    SecurityValidator.sanitize_log_message(path),
                )
                raise VaultConnectionError(f"Vault returned HTTP {e.response.status_code}") from e

        # Should never reach here due to raise in loop, but make mypy happy
        raise VaultConnectionError("Unexpected error in Vault request retry logic")

    async def store_tokens(
        self,
        gateway_id: str,
        team_id: str,
        user_id: str,
        app_user_email: str,
        access_token: str,
        refresh_token: str | None,
        expires_in: int | None,
        scopes: list[str],
        learned_aud: str | None = None,
        learned_iss: str | None = None,
    ) -> TokenRecord:
        """Store OAuth tokens in Vault.

        Args:
            gateway_id: Gateway ID (resolved to mcp_url)
            team_id: Team identifier (used in Vault path)
            user_id: OAuth provider user ID
            app_user_email: ContextForge user email
            access_token: Access token (stored plain-text in Vault)
            refresh_token: Refresh token (stored plain-text in Vault)
            expires_in: Token expiration in seconds, or None
            scopes: OAuth scopes
            learned_aud: Learned JWT audience from token introspection (stored in Vault)
            learned_iss: Learned JWT issuer from token introspection (stored in Vault)

        Returns:
            TokenRecord with plain-text tokens
        """
        mcp_url = self._resolve_mcp_url(gateway_id)
        path = self._construct_vault_path(team_id, mcp_url, app_user_email)

        # Calculate expiration
        expires_at = None
        if expires_in is not None:
            expires_at = datetime.now(timezone.utc) + timedelta(seconds=expires_in)

        now = datetime.now(timezone.utc)

        # Preserve created_at and learned_aud/learned_iss from any existing record.
        # created_at: audit history and max-age policies see the original issuance timestamp.
        # learned_aud/iss: avoid erasing previously-learned values when caller passes None
        # (matches the DB backend's conditional-update pattern for consistency).
        existing = await self._vault_request("GET", path)
        original_created_at: str | None = None
        existing_learned_aud: str | None = None
        existing_learned_iss: str | None = None
        if existing and "data" in existing and "data" in existing["data"]:
            existing_data = existing["data"]["data"]
            original_created_at = existing_data.get("created_at")
            existing_learned_aud = existing_data.get("learned_aud")
            existing_learned_iss = existing_data.get("learned_iss")

        # Build payload (nested token object for cleaner structure)
        payload = {
            "data": {
                "gateway_id": gateway_id,
                "email": app_user_email,
                "team_id": team_id,
                "mcp_url": mcp_url,  # ← Key difference: store mcp_url, not gateway_id
                "token": {
                    "access_token": access_token,
                    "refresh_token": refresh_token,
                    "scopes": scopes,
                },
                "user_id": user_id,
                "token_type": "Bearer",  # nosec B105 - OAuth token_type constant, not a password
                "expires_at": expires_at.isoformat() if expires_at else None,
                # Preserve existing learned values when caller passes None (matches DB backend)
                "learned_aud": learned_aud if learned_aud is not None else existing_learned_aud,
                "learned_iss": learned_iss if learned_iss is not None else existing_learned_iss,
                "created_at": original_created_at or now.isoformat(),
                "updated_at": now.isoformat(),
            }
        }

        # Write to Vault — treat a None return (404 from _vault_request) as a
        # misconfigured mount: raise so the caller gets a hard failure rather than
        # a silent no-op that logs "Stored OAuth tokens in Vault" but writes nothing.
        # Also wraps unexpected exceptions to keep the declared exception contract.
        try:
            write_result = await self._vault_request("POST", path, payload)
        except (VaultConnectionError, VaultAuthError):
            raise  # already the right type; propagate directly
        except Exception as e:
            logger.error(
                "Vault write failed for gateway %s, user %s: %s",
                SecurityValidator.sanitize_log_message(gateway_id),
                SecurityValidator.sanitize_log_message(app_user_email),
                SecurityValidator.sanitize_log_message(str(e)),
            )
            raise VaultConnectionError("Token write to Vault failed") from e

        if write_result is None:
            # _vault_request returns None on 404 — the KV mount path is wrong.
            # Do NOT log success or return a TokenRecord; surface the misconfiguration.
            logger.error(
                "Vault write returned 404 for gateway %s (path=%s) — check VAULT_KV_MOUNT and VAULT_PATH_PREFIX configuration",
                SecurityValidator.sanitize_log_message(gateway_id),
                SecurityValidator.sanitize_log_message(path),
            )
            raise VaultConnectionError("Vault mount not found (404) — check VAULT_KV_MOUNT configuration")

        # Mark the cache entry as immediately expired rather than deleting it.
        # Deleting only clears this worker's copy; other workers in a multi-pod
        # deployment would continue serving the pre-store token until their own
        # TTL elapsed.  Writing an already-expired timestamp makes the entry stale
        # on the very next read in all workers, bounding the stale-window to at
        # most one cache-hit cycle (< cache_ttl seconds).
        # This is the same expire-in-place pattern used by revoke_user_tokens().
        if self.cache_enabled:
            server_id = self._hash_server_id(mcp_url)
            cache_key = (team_id, server_id, app_user_email)
            if cache_key in VaultTokenBackend._token_cache:
                VaultTokenBackend._token_cache[cache_key]["cache_expires"] = datetime.now(timezone.utc) - timedelta(seconds=1)

        logger.info(
            "Stored OAuth tokens in Vault for gateway %s (mcp_url=%s), team=%s, user=%s",
            SecurityValidator.sanitize_log_message(gateway_id),
            SecurityValidator.sanitize_log_message(mcp_url),
            SecurityValidator.sanitize_log_message(team_id),
            SecurityValidator.sanitize_log_message(app_user_email),
        )

        return TokenRecord(
            gateway_id=gateway_id,
            mcp_url=mcp_url,
            team_id=team_id,
            user_id=user_id,
            app_user_email=app_user_email,
            access_token=access_token,
            refresh_token=refresh_token,
            token_type="Bearer",  # nosec B106 - OAuth token_type constant, not a password
            expires_at=expires_at,
            scopes=scopes,
            created_at=now,
            updated_at=now,
            learned_aud=learned_aud,
            learned_iss=learned_iss,
        )

    async def get_user_token_details(self, gateway_id: str, team_id: str | None, app_user_email: str, threshold_seconds: int = 300) -> AccessTokenDetails | None:
        """Read token metadata together, bypassing the token-only cache.

        Args:
            gateway_id: Gateway identifier.
            team_id: Token storage team scope.
            app_user_email: Authenticated caller's email.
            threshold_seconds: Refresh window in seconds.

        Returns:
            Access token details, or None when no record exists.

        Raises:
            TokenReauthorizationRequired: The stored grant needs authorization.
            OAuthError: The provider cannot refresh an expired token.
            ValueError: Stored token expiry is invalid.
        """
        mcp_url = self._resolve_mcp_url(gateway_id)
        path = self._construct_vault_path(team_id, mcp_url, app_user_email)
        lock = await self._get_refresh_lock(gateway_id, team_id, app_user_email)
        async with lock:
            result = await self._vault_request("GET", path)
            if result is None:
                return None
            data = result["data"]["data"]
            token = data.get("token")
            if not isinstance(token, dict) or not token.get("access_token"):
                return None
            token_type = data.get("token_type") or "Bearer"
            if token_type.lower() != "bearer":
                raise TokenReauthorizationRequired("Stored token is not a Bearer token")
            expires_at = _parse_expires_at(data["expires_at"]) if data.get("expires_at") else None
            effective_threshold = compute_effective_refresh_threshold(expires_at, data.get("updated_at"), threshold_seconds)
            if expires_at and (expires_at - datetime.now(timezone.utc)).total_seconds() < effective_threshold and token.get("refresh_token"):
                try:
                    return await self._refresh_token_details(gateway_id, team_id, app_user_email, token["refresh_token"], data)
                except OAuthInvalidGrantError as exc:
                    await self.revoke_user_tokens(gateway_id, team_id, app_user_email)
                    raise TokenReauthorizationRequired() from exc
                except TokenReauthorizationRequired:
                    raise
                except Exception as exc:
                    if expires_at <= datetime.now(timezone.utc):
                        raise
                    logger.warning(
                        "OAuth token refresh failed for gateway %s, user %s; returning the current token: %s",
                        SecurityValidator.sanitize_log_message(gateway_id),
                        SecurityValidator.sanitize_log_message(app_user_email),
                        type(exc).__name__,
                    )
            if expires_at and expires_at <= datetime.now(timezone.utc):
                raise TokenReauthorizationRequired()
            return AccessTokenDetails(access_token=token["access_token"], expires_at=expires_at, scopes=token.get("scopes", []), token_type=token_type)

    async def get_user_token(
        self,
        gateway_id: str,
        team_id: str,
        app_user_email: str,
        threshold_seconds: int = 300,
    ) -> str | None:
        """Get valid access token from Vault, refreshing if necessary.

        Args:
            gateway_id: Gateway ID (resolved to mcp_url)
            team_id: Team identifier
            app_user_email: ContextForge user email
            threshold_seconds: Seconds before expiry to consider token expired

        Returns:
            Plain-text access token or None
        """
        try:
            mcp_url = self._resolve_mcp_url(gateway_id)
            server_id = self._hash_server_id(mcp_url)
            cache_key = (team_id, server_id, app_user_email)

            # Check cache first (class-level OrderedDict — persists across requests).
            # Move accessed entry to the end so the front always holds the LRU entry.
            if self.cache_enabled and cache_key in VaultTokenBackend._token_cache:
                cached = VaultTokenBackend._token_cache[cache_key]
                if datetime.now(timezone.utc) < cached["cache_expires"]:
                    logger.debug(
                        "Cache hit for token: team=%s, server_id=%s, email=%s",
                        SecurityValidator.sanitize_log_message(team_id),
                        SecurityValidator.sanitize_log_message(server_id),
                        SecurityValidator.sanitize_log_message(app_user_email),
                    )
                    VaultTokenBackend._token_cache.move_to_end(cache_key)
                    return cached["token"]
                # Expired cache entry — remove it proactively
                VaultTokenBackend._token_cache.pop(cache_key, None)

            # Fetch from Vault
            path = self._construct_vault_path(team_id, mcp_url, app_user_email)
            result = await self._vault_request("GET", path)

            if not result or "data" not in result:
                logger.debug(
                    "No OAuth tokens found in Vault for gateway %s (mcp_url=%s), team=%s, user=%s",
                    SecurityValidator.sanitize_log_message(gateway_id),
                    SecurityValidator.sanitize_log_message(mcp_url),
                    SecurityValidator.sanitize_log_message(team_id),
                    SecurityValidator.sanitize_log_message(app_user_email),
                )
                return None

            data = result["data"]["data"]
            token_data = data.get("token")
            if not token_data or not isinstance(token_data, dict):
                # Record exists but has no OAuth token shape (e.g. ICA-written
                # header-only record with only a "headers" field).  Return None
                # so the caller falls through to the "please authorize" path
                # rather than raising a raw KeyError that surfaces as a
                # confusing ToolInvocationError("... 'token'").
                logger.debug(
                    "Vault record for gateway %s, team=%s, user=%s has no 'token' field — not an OAuth record",
                    SecurityValidator.sanitize_log_message(gateway_id),
                    SecurityValidator.sanitize_log_message(team_id),
                    SecurityValidator.sanitize_log_message(app_user_email),
                )
                return None
            access_token = token_data.get("access_token")
            if not access_token:
                # Malformed record: has a 'token' dict but no 'access_token' inside.
                logger.debug(
                    "Vault record for gateway %s, team=%s, user=%s has 'token' but no 'access_token'",
                    SecurityValidator.sanitize_log_message(gateway_id),
                    SecurityValidator.sanitize_log_message(team_id),
                    SecurityValidator.sanitize_log_message(app_user_email),
                )
                return None
            refresh_token = token_data.get("refresh_token")
            expires_at_str = data.get("expires_at")

            # Check expiry and refresh if needed (using adaptive threshold for short-lived tokens)
            if expires_at_str:
                expires_at = _parse_expires_at(expires_at_str)
                effective_threshold = compute_effective_refresh_threshold(expires_at, data.get("updated_at"), threshold_seconds)
                now = datetime.now(timezone.utc)
                if (expires_at - now).total_seconds() < effective_threshold:
                    if not refresh_token:
                        if expires_at > now:
                            logger.debug(
                                "OAuth token near expiry without refresh_token in Vault for gateway %s, team=%s, user=%s; returning current valid token",
                                SecurityValidator.sanitize_log_message(gateway_id),
                                SecurityValidator.sanitize_log_message(team_id),
                                SecurityValidator.sanitize_log_message(app_user_email),
                            )
                            return access_token
                        return None

                    logger.info(
                        "OAuth token near expiry in Vault for gateway %s, team=%s, user=%s (effective_threshold=%ss)",
                        SecurityValidator.sanitize_log_message(gateway_id),
                        SecurityValidator.sanitize_log_message(team_id),
                        SecurityValidator.sanitize_log_message(app_user_email),
                        effective_threshold,
                    )
                    outcome_ctx = _last_vault_refresh_outcome.set(None)
                    try:
                        new_token = await self._refresh_access_token(gateway_id, team_id, app_user_email, refresh_token, data, threshold_seconds=threshold_seconds)
                        outcome = _last_vault_refresh_outcome.get()
                    finally:
                        _last_vault_refresh_outcome.reset(outcome_ctx)
                    if new_token:
                        # Cache the freshly-refreshed token before returning
                        self._write_token_cache(cache_key, new_token)
                        return new_token
                    if outcome == "invalid_grant_deleted":
                        return None
                    if expires_at > datetime.now(timezone.utc):
                        logger.warning(
                            "OAuth token refresh failed in Vault for gateway %s, user %s; falling back to current unexpired access token",
                            SecurityValidator.sanitize_log_message(gateway_id),
                            SecurityValidator.sanitize_log_message(app_user_email),
                        )
                        return access_token
                    return None  # Expired and refresh failed

            # Cache token (class-level OrderedDict — persists across requests).
            self._write_token_cache(cache_key, access_token)

            return access_token

        except (VaultConnectionError, VaultAuthError) as e:
            logger.warning(
                "Vault unavailable in get_user_token for gateway %s, user %s: %s",
                SecurityValidator.sanitize_log_message(gateway_id),
                SecurityValidator.sanitize_log_message(app_user_email),
                str(e),
            )
            return None

    async def get_user_auth_headers(
        self,
        gateway_id: str,
        team_id: str,
        app_user_email: str,
    ) -> dict | None:
        """Get per-user non-OAuth auth headers from Vault.

        For non-OAuth credential types (bearer / basic / authheaders) ICA writes the
        credential as a plain ``{header: value}`` dict under a ``headers`` field at the
        SAME per-user Vault path used for OAuth tokens. This returns that dict so the
        caller can merge it into the upstream request headers, exactly like the
        gateway-wide static auth path does.

        Args:
            gateway_id: Gateway ID (resolved to mcp_url)
            team_id: Team identifier
            app_user_email: ContextForge user email

        Returns:
            The ``{header: value}`` dict, or None if no per-user record / no headers field.
        """
        try:
            mcp_url = self._resolve_mcp_url(gateway_id)
            path = self._construct_vault_path(team_id, mcp_url, app_user_email)
            result = await self._vault_request("GET", path)
            if not result or "data" not in result:
                return None
            data = result["data"]["data"]
            headers = data.get("headers")
            if isinstance(headers, dict) and headers:
                return {str(k): str(v) for k, v in headers.items() if k and v}
            return None
        except (VaultConnectionError, VaultAuthError) as e:
            # Re-raise so _resolve_vault_auth_headers in tool_service.py fails closed
            # rather than silently falling back to the shared gateway credential during
            # a Vault outage — preserves per-user credential isolation (CWE-284).
            logger.warning(
                "Vault unavailable in get_user_auth_headers for gateway %s, user %s: %s — failing closed to protect per-user credential isolation",
                SecurityValidator.sanitize_log_message(gateway_id),
                SecurityValidator.sanitize_log_message(app_user_email),
                str(e),
            )
            raise

    async def read_validation_token(self, gateway_id: str, team_id: str | None, app_user_email: str) -> ValidationToken | None:
        """Read an explicitly bound Vault token without refresh or cache access.

        Args:
            gateway_id: Exact gateway identifier.
            team_id: Authenticated token storage path context.
            app_user_email: Authenticated caller identity.

        Returns:
            Token status and valid access token, or None when authorization is absent.
        """
        mcp_url = self._resolve_mcp_url(gateway_id)
        result = await self._vault_request("GET", self._construct_vault_path(team_id, mcp_url, app_user_email))
        if not result or "data" not in result:
            return None
        data = result["data"]["data"]
        if data.get("gateway_id") != gateway_id or data.get("email") != app_user_email or data.get("mcp_url") != mcp_url:
            return ValidationToken("unbound")
        if data.get("expires_at"):
            if _parse_expires_at(data["expires_at"]) <= datetime.now(timezone.utc):
                return ValidationToken("expired")
        token = data.get("token", {}).get("access_token")
        if not isinstance(token, str) or not token or data.get("token_type", "Bearer").lower() != "bearer":
            return ValidationToken("invalid")
        return ValidationToken("valid", token)

    async def get_token_info(
        self,
        gateway_id: str,
        team_id: str,
        app_user_email: str,
    ) -> dict | None:
        """Get non-sensitive token metadata from Vault.

        Returns ``None`` only when no token record exists for this
        (gateway_id, app_user_email) pair. A Vault connectivity/auth failure
        is logged and re-raised rather than swallowed to ``None``, matching
        ``DatabaseTokenBackend.get_token_info`` - so callers exposing this
        through a user-facing status field (see
        ``mcpgateway.routers.oauth_router._get_caller_token_status``) can
        distinguish "never authorized" from "lookup failed" instead of both
        collapsing to the same "missing" state during an outage.

        Args:
            gateway_id: Gateway ID
            team_id: Team identifier
            app_user_email: ContextForge user email

        Returns:
            Token info dict, or None if no token is stored.

        Raises:
            VaultConnectionError: Propagated when Vault is unreachable.
            VaultAuthError: Propagated when Vault authentication fails.
        """
        try:
            mcp_url = self._resolve_mcp_url(gateway_id)
            path = self._construct_vault_path(team_id, mcp_url, app_user_email)
            result = await self._vault_request("GET", path)

            if not result or "data" not in result:
                return None

            data = result["data"]["data"]
            expires_at_str = data.get("expires_at")
            updated_at_str = data.get("updated_at")

            # Determine status
            status = "valid"
            if expires_at_str:
                expires_at = _parse_expires_at(expires_at_str)
                now = datetime.now(timezone.utc)
                near_threshold = compute_effective_refresh_threshold(expires_at, updated_at_str, 300)
                if expires_at <= now:
                    status = "expired"
                elif (expires_at - now).total_seconds() < near_threshold:
                    status = "near_expiry"

            return {
                "scopes": data["token"]["scopes"],
                "expires_at": expires_at_str,
                "status": status,
                "updated_at": updated_at_str,
            }

        except (VaultConnectionError, VaultAuthError) as e:
            logger.warning(
                "Vault unavailable in get_token_info for gateway %s, user %s: %s — re-raising so callers can distinguish this from a genuinely missing token",
                SecurityValidator.sanitize_log_message(gateway_id),
                SecurityValidator.sanitize_log_message(app_user_email),
                str(e),
            )
            raise

    async def revoke_user_tokens(
        self,
        gateway_id: str,
        team_id: str,
        app_user_email: str,
    ) -> bool:
        """Delete tokens from Vault (hard delete via metadata endpoint).

        Args:
            gateway_id: Gateway ID
            team_id: Team identifier
            app_user_email: ContextForge user email

        Returns:
            True if deleted, False if not found
        """
        mcp_url = self._resolve_mcp_url(gateway_id)
        metadata_path = self._construct_metadata_path(team_id, mcp_url, app_user_email)

        try:
            result = await self._vault_request("DELETE", metadata_path)

            # Mark the cache entry as immediately expired rather than deleting it.
            # Deleting would only clear this worker's copy; other workers in a
            # multi-worker / multi-pod deployment would continue serving the revoked
            # token until their own TTL elapsed.  By writing an already-expired
            # timestamp the entry is treated as stale on the very next read in all
            # workers that share the class-level cache, bounding the post-revocation
            # window to at most one cache-hit cycle (< cache_ttl seconds).
            if self.cache_enabled:
                server_id = self._hash_server_id(mcp_url)
                cache_key = (team_id, server_id, app_user_email)
                if cache_key in VaultTokenBackend._token_cache:
                    VaultTokenBackend._token_cache[cache_key]["cache_expires"] = datetime.now(timezone.utc) - timedelta(seconds=1)

            logger.info(
                "Revoked OAuth tokens in Vault for gateway %s (mcp_url=%s), team=%s, user=%s",
                SecurityValidator.sanitize_log_message(gateway_id),
                SecurityValidator.sanitize_log_message(mcp_url),
                SecurityValidator.sanitize_log_message(team_id),
                SecurityValidator.sanitize_log_message(app_user_email),
            )
            return result is not None  # None = 404 (not found)

        except (VaultConnectionError, VaultAuthError):
            # Vault is unhealthy — re-raise so the caller knows revocation may
            # have failed.  Returning False is unsafe here: it reads as "token
            # not found" when the token may still be live in Vault.
            raise
        except Exception as e:
            logger.error("Failed to revoke OAuth tokens in Vault: %s", str(e))
            return False

    def _write_token_cache(self, cache_key: tuple[str, str, str], token: str) -> None:
        """Write a token to the class-level LRU cache, evicting the LRU entry if full.

        Args:
            cache_key: (team_id, server_id, email) tuple
            token: Plain-text access token to cache
        """
        VaultTokenBackend._token_cache[cache_key] = {
            "token": token,
            "cache_expires": datetime.now(timezone.utc) + timedelta(seconds=self.cache_ttl),
        }
        # Move to end (most-recently-used position)
        VaultTokenBackend._token_cache.move_to_end(cache_key)
        # Evict least-recently-used entry (front of OrderedDict) if over capacity
        if len(VaultTokenBackend._token_cache) > self.cache_max_size:
            VaultTokenBackend._token_cache.popitem(last=False)

    async def cleanup_expired_tokens(
        self,
        max_age_days: int = 30,
    ) -> int:
        """No-op for Vault backend.

        Vault KV TTL or operator-configured cleanup policies handle expiration.
        Logs at INFO level only once per process lifetime to avoid log spam when
        the maintenance job runs periodically.

        Args:
            max_age_days: Ignored (for interface compatibility)

        Returns:
            0 (no tokens cleaned)
        """
        if not VaultTokenBackend._cleanup_warned:
            VaultTokenBackend._cleanup_warned = True
            logger.info(
                "cleanup_expired_tokens is a no-op for Vault backend. Configure Vault KV TTL or retention policies to handle cleanup. This warning is logged only once per process.",
            )
        return 0

    async def get_user_learned_audience(
        self,
        gateway_id: str,
        team_id: str,
        app_user_email: str,
    ) -> tuple[str | None, str | None]:
        """Return the per-user learned JWT audience and issuer for a gateway-user pair.

        Retrieves learned_aud and learned_iss from the Vault token record for this
        gateway-team-user combination. These values are captured at OAuth callback time
        and used by token_validation_service to validate tokens against the IdP's actual
        audience/issuer rather than gateway.oauth_config defaults.

        Args:
            gateway_id: ID of the gateway
            team_id: Team identifier (used in Vault path construction)
            app_user_email: ContextForge user email

        Returns:
            Tuple of (learned_aud, learned_iss). Either element may be None if
            no token record exists or if the fields were never populated.
        """
        try:
            mcp_url = self._resolve_mcp_url(gateway_id)
            path = self._construct_vault_path(team_id, mcp_url, app_user_email)
            result = await self._vault_request("GET", path)

            if not result or "data" not in result:
                logger.debug(
                    "No token record found in Vault for gateway %s, team=%s, user=%s",
                    SecurityValidator.sanitize_log_message(gateway_id),
                    SecurityValidator.sanitize_log_message(team_id),
                    SecurityValidator.sanitize_log_message(app_user_email),
                )
                return (None, None)

            data = result["data"]["data"]
            learned_aud = data.get("learned_aud")
            learned_iss = data.get("learned_iss")

            logger.debug(
                "Retrieved learned audience for gateway %s, team=%s, user=%s: aud=%s, iss=%s",
                SecurityValidator.sanitize_log_message(gateway_id),
                SecurityValidator.sanitize_log_message(team_id),
                SecurityValidator.sanitize_log_message(app_user_email),
                SecurityValidator.sanitize_log_message(str(learned_aud)),
                SecurityValidator.sanitize_log_message(str(learned_iss)),
            )

            return (learned_aud, learned_iss)

        except Exception as e:
            logger.debug(
                "Failed to retrieve learned audience for gateway %s, team=%s, user=%s: %s",
                SecurityValidator.sanitize_log_message(gateway_id),
                SecurityValidator.sanitize_log_message(team_id),
                SecurityValidator.sanitize_log_message(app_user_email),
                SecurityValidator.sanitize_log_message(str(e)),
            )
            return (None, None)

    # NOTE (Phase 2): wire get_oauth_credentials / store_oauth_credentials into the
    # authorize/refresh flow so that teams can override the per-gateway oauth_config
    # stored in the database with team-scoped credentials kept in Vault.  Both methods
    # are fully implemented below but have no call sites in the current Phase 1 scope.
    async def get_oauth_credentials(self, team_id: str, mcp_url: str) -> dict | None:
        """Retrieve team-scoped OAuth credentials from Vault.

        This enables multi-team same-URL scenarios where each team registers
        the same MCP server with independent OAuth apps and credentials.

        Args:
            team_id: Team identifier from JWT 'teams' claim
            mcp_url: Gateway URL

        Returns:
            OAuth config dict (client_id, client_secret, authorization_url, etc.)
            or None if not found in Vault

        Example Vault path:
            secret/data/contextforge/oauth/credentials/engineering/647ad7b3
        """
        path = self._construct_credentials_path(team_id, mcp_url)

        try:
            result = await self._vault_request("GET", path)

            if not result or "data" not in result:
                logger.debug(
                    "No OAuth credentials found in Vault for team=%s, mcp_url=%s. Will fall back to gateway.oauth_config from database.",
                    SecurityValidator.sanitize_log_message(team_id),
                    SecurityValidator.sanitize_log_message(mcp_url),
                )
                return None

            credentials = result["data"]["data"]
            logger.info(
                "Retrieved OAuth credentials from Vault for team=%s, mcp_url=%s",
                SecurityValidator.sanitize_log_message(team_id),
                SecurityValidator.sanitize_log_message(mcp_url),
            )
            return credentials

        except Exception as e:
            logger.warning(
                "Failed to retrieve OAuth credentials from Vault for team=%s, mcp_url=%s: %s. Will fall back to gateway.oauth_config from database.",
                SecurityValidator.sanitize_log_message(team_id),
                SecurityValidator.sanitize_log_message(mcp_url),
                SecurityValidator.sanitize_log_message(str(e)),
            )
            return None

    async def store_oauth_credentials(
        self,
        team_id: str,
        mcp_url: str,
        credentials: dict,
    ) -> bool:
        """Store team-scoped OAuth credentials in Vault.

        Args:
            team_id: Team identifier
            mcp_url: Gateway URL
            credentials: OAuth config dict (client_id, client_secret, etc.)

        Returns:
            True if stored successfully, False otherwise

        Example Vault path:
            secret/data/contextforge/oauth/credentials/engineering/647ad7b3
        """
        path = self._construct_credentials_path(team_id, mcp_url)

        payload = {
            "data": {
                "team_id": team_id,
                "mcp_url": mcp_url,
                **credentials,  # Include all OAuth config fields
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        }

        try:
            await self._vault_request("POST", path, payload)
            logger.info(
                "Stored OAuth credentials in Vault for team=%s, mcp_url=%s",
                SecurityValidator.sanitize_log_message(team_id),
                SecurityValidator.sanitize_log_message(mcp_url),
            )
            return True

        except Exception as e:
            logger.error(
                "Failed to store OAuth credentials in Vault for team=%s, mcp_url=%s: %s",
                SecurityValidator.sanitize_log_message(team_id),
                SecurityValidator.sanitize_log_message(mcp_url),
                SecurityValidator.sanitize_log_message(str(e)),
            )
            return False

    # ──────────────────────────────────────────────────────────────────────
    # Private helper methods
    # ──────────────────────────────────────────────────────────────────────

    async def _get_refresh_lock(self, gateway_id: str, team_id: str, app_user_email: str) -> "asyncio.Lock":
        """Return (creating on first use) the per-key asyncio.Lock for refresh serialisation.

        The mutex guard is itself lazy-initialised because asyncio.Lock() must be
        created inside a running event loop (Python 3.10+).

        Args:
            gateway_id: Gateway ID
            team_id: Team identifier
            app_user_email: ContextForge user email

        Returns:
            asyncio.Lock scoped to this (gateway_id, team_id, app_user_email) triple.
        """
        if VaultTokenBackend._refresh_locks_mutex is None:
            VaultTokenBackend._refresh_locks_mutex = asyncio.Lock()
        key = (gateway_id, team_id, app_user_email)
        async with VaultTokenBackend._refresh_locks_mutex:  # pylint: disable=not-async-context-manager
            if key not in VaultTokenBackend._refresh_locks:
                if len(VaultTokenBackend._refresh_locks) >= self.cache_max_size:
                    # Evict the oldest IDLE (unlocked) entry to bound dict size,
                    # mirroring the LRU cap already on _token_cache.
                    # NEVER evict a held lock: a concurrent _get_refresh_lock call
                    # for the same key would receive a fresh lock object and run a
                    # duplicate IdP refresh while the original holder still owns the
                    # old object — defeating serialisation and triggering invalid_grant
                    # on rotating-refresh-token IdPs.
                    for oldest_key, oldest_lock in VaultTokenBackend._refresh_locks.items():
                        if not oldest_lock.locked():
                            del VaultTokenBackend._refresh_locks[oldest_key]
                            break
                    # If every entry is currently held, allow temporary growth —
                    # correctness takes priority over a strict size bound during bursts.
                VaultTokenBackend._refresh_locks[key] = asyncio.Lock()
            return VaultTokenBackend._refresh_locks[key]

    def _build_oauth_manager(self) -> OAuthManager:
        """Build an OAuthManager using configured timeout and retry settings.

        Returns:
            Configured OAuthManager instance.
        """
        raw_timeout = getattr(self.settings, "oauth_request_timeout", 30)
        raw_retries = getattr(self.settings, "oauth_max_retries", 3)
        request_timeout = int(raw_timeout) if isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool) and raw_timeout > 0 else 30
        max_retries = raw_retries if isinstance(raw_retries, int) and not isinstance(raw_retries, bool) and raw_retries > 0 else 3
        return OAuthManager(request_timeout=request_timeout, max_retries=max_retries)

    def _load_gateway_for_refresh(self, gateway_id: str) -> Gateway | None:
        """Load gateway metadata using a short-lived session when using real SQLAlchemy sessions.

        Args:
            gateway_id: Gateway identifier.

        Returns:
            Gateway record or None.
        """
        if isinstance(self.db, Session):
            with fresh_db_session() as read_db:
                gateway = read_db.query(Gateway).filter(Gateway.id == gateway_id).first()
                if gateway is not None:
                    read_db.expunge(gateway)
                return gateway
        return self.db.query(Gateway).filter(Gateway.id == gateway_id).first()

    async def _run_refresh_with_lock(
        self,
        gateway_id: str,
        team_id: str,
        app_user_email: str,
        refresh_token: str,
        vault_data: dict,
        threshold_seconds: int = 300,
    ) -> _VaultRefreshResult:
        """Execute a locked Vault refresh and return the outcome tuple.

        Args:
            gateway_id: Gateway ID.
            team_id: Team identifier.
            app_user_email: ContextForge user email.
            refresh_token: Plain-text refresh token.
            vault_data: Current Vault token data.
            threshold_seconds: Near-expiry threshold in seconds.

        Returns:
            Tuple of ``(new_access_token, outcome, error)``.
        """
        outcome_ctx = _last_vault_refresh_outcome.set(None)
        try:
            lock = await self._get_refresh_lock(gateway_id, team_id, app_user_email)
            async with lock:
                mcp_url_check = self._resolve_mcp_url(gateway_id)
                path_check = self._construct_vault_path(team_id, mcp_url_check, app_user_email)
                fresh_result = await self._vault_request("GET", path_check)
                if fresh_result and "data" in fresh_result:
                    fresh_data = fresh_result["data"]["data"]
                    fresh_token = fresh_data.get("token", {}).get("access_token")
                    fresh_expires_str = fresh_data.get("expires_at")
                    if fresh_token:
                        if not fresh_expires_str:
                            logger.debug(
                                "Token already refreshed (no expiry) by a concurrent waiter for gateway %s, user %s",
                                SecurityValidator.sanitize_log_message(gateway_id),
                                SecurityValidator.sanitize_log_message(app_user_email),
                            )
                            return (fresh_token, None, None)
                        fresh_expires = _parse_expires_at(fresh_expires_str)
                        fresh_threshold = compute_effective_refresh_threshold(fresh_expires, fresh_data.get("updated_at"), threshold_seconds)
                        if (fresh_expires - datetime.now(timezone.utc)).total_seconds() >= fresh_threshold:
                            logger.debug(
                                "Token already refreshed by a concurrent waiter for gateway %s, user %s",
                                SecurityValidator.sanitize_log_message(gateway_id),
                                SecurityValidator.sanitize_log_message(app_user_email),
                            )
                            return (fresh_token, None, None)
                        latest_refresh = fresh_data.get("token", {}).get("refresh_token")
                        if latest_refresh:
                            refresh_token = latest_refresh
                            vault_data = fresh_data

                new_token = await self._do_refresh_access_token(gateway_id, team_id, app_user_email, refresh_token, vault_data)
                return (new_token, _last_vault_refresh_outcome.get(), None)
        except Exception as exc:
            return (None, _last_vault_refresh_outcome.get(), exc)
        finally:
            _last_vault_refresh_outcome.reset(outcome_ctx)

    async def _refresh_access_token(
        self,
        gateway_id: str,
        team_id: str,
        app_user_email: str,
        refresh_token: str,
        vault_data: dict,
        threshold_seconds: int = 300,
    ) -> str | None:
        """Refresh an expired access token using a shielded single-flight task.

        Deduplicates concurrent refreshes per ``(event_loop, gateway_id, team_id,
        app_user_email)`` and shields the running task so caller cancellation does
        not drop a rotated refresh token before it is written back to Vault.

        Args:
            gateway_id: Gateway ID
            team_id: Team identifier
            app_user_email: ContextForge user email
            refresh_token: Plain-text refresh token
            vault_data: Current Vault token data (for preserving metadata)
            threshold_seconds: Seconds before expiry to consider token near-expiry.

        Returns:
            New access token or None if refresh failed
        """
        key = (asyncio.get_running_loop(), gateway_id, team_id, app_user_email)
        task = _vault_inflight_refreshes.get(key)
        if task is None or task.done():
            task = asyncio.create_task(self._run_refresh_with_lock(gateway_id, team_id, app_user_email, refresh_token, vault_data, threshold_seconds=threshold_seconds))
            _vault_inflight_refreshes[key] = task

            def _cleanup(finished: asyncio.Task[_VaultRefreshResult]) -> None:
                """Drop finished task references and consume unexpected exceptions.

                Args:
                    finished: Completed refresh task.
                """
                if _vault_inflight_refreshes.get(key) is finished:
                    _vault_inflight_refreshes.pop(key, None)
                if not finished.cancelled():
                    finished.exception()

            task.add_done_callback(_cleanup)

        try:
            new_token, outcome, err = await asyncio.shield(task)
        except asyncio.CancelledError:
            logger.warning(
                "Caller cancelled while awaiting Vault OAuth token refresh for gateway %s, user %s; allowing background refresh to finish",
                SecurityValidator.sanitize_log_message(gateway_id),
                SecurityValidator.sanitize_log_message(app_user_email),
            )
            raise

        if outcome is not None:
            _last_vault_refresh_outcome.set(outcome)
        if err is not None:
            raise err
        return new_token

    async def _do_refresh_access_token(
        self,
        gateway_id: str,
        team_id: str,
        app_user_email: str,
        refresh_token: str,
        vault_data: dict,
    ) -> str | None:
        """Inner refresh logic — called only while the per-key lock is held.

        Args:
            gateway_id: Gateway ID
            team_id: Team identifier
            app_user_email: ContextForge user email
            refresh_token: Plain-text refresh token
            vault_data: Current Vault token data (for preserving metadata)

        Returns:
            New access token or None if refresh failed
        """
        try:
            details = await self._refresh_token_details(gateway_id, team_id, app_user_email, refresh_token, vault_data)
            return details.access_token

        except OAuthInvalidGrantError as e:
            # RFC 6749 §5.2: invalid_grant is a permanent failure unless another
            # worker already rotated and saved a newer refresh token.
            error_code = getattr(e, "provider_error_code", None) or getattr(e, "error_code", "invalid_grant")
            http_status = getattr(e, "status_code", None)
            try:
                mcp_url_check = self._resolve_mcp_url(gateway_id)
                path_check = self._construct_vault_path(team_id, mcp_url_check, app_user_email)
                latest_result = await self._vault_request("GET", path_check)
                if isinstance(latest_result, dict) and isinstance(latest_result.get("data"), dict):
                    latest_data = latest_result["data"].get("data")
                    if isinstance(latest_data, dict):
                        latest_token_dict = latest_data.get("token")
                        if isinstance(latest_token_dict, dict):
                            latest_refresh = latest_token_dict.get("refresh_token")
                            if isinstance(latest_refresh, str) and latest_refresh and latest_refresh != refresh_token:
                                logger.warning(
                                    "Skipping Vault token deletion after invalid_grant for gateway %s, user %s (error_code=%s, http_status=%s): refresh_token was updated concurrently",
                                    SecurityValidator.sanitize_log_message(gateway_id),
                                    SecurityValidator.sanitize_log_message(app_user_email),
                                    error_code,
                                    http_status,
                                )
                                latest_access = latest_token_dict.get("access_token")
                                latest_exp_str = latest_data.get("expires_at")
                                if latest_access and (not latest_exp_str or _parse_expires_at(latest_exp_str) > datetime.now(timezone.utc)):
                                    return latest_access
                                return None
            except Exception:
                pass

            logger.warning(
                "Refresh token is permanently invalid for gateway %s, user %s (error_code=%s, http_status=%s). Deleting token to force re-authorization.",
                SecurityValidator.sanitize_log_message(gateway_id),
                SecurityValidator.sanitize_log_message(app_user_email),
                error_code,
                http_status,
            )
            await self.revoke_user_tokens(gateway_id, team_id, app_user_email)
            _last_vault_refresh_outcome.set("invalid_grant_deleted")
            return None
        except OAuthError as e:
            error_code = getattr(e, "provider_error_code", None) or getattr(e, "error_code", "oauth_error")
            http_status = getattr(e, "status_code", None)
            # All other OAuth errors (invalid_client, invalid_request, network
            # failures wrapped as OAuthError, etc.).
            # These are configuration or transient errors — NOT a permanent
            # token failure.  Preserve the token so a later retry can succeed.
            logger.error(
                "Token refresh failed in Vault for gateway %s, user %s (error_code=%s, http_status=%s, error_type=%s). Preserving token for retry.",
                SecurityValidator.sanitize_log_message(gateway_id),
                SecurityValidator.sanitize_log_message(app_user_email),
                error_code,
                http_status,
                type(e).__name__,
            )
            return None
        except Exception as e:
            http_status = getattr(getattr(e, "response", None), "status_code", None)
            # Non-OAuth errors (network, parsing, Vault connectivity, etc.)
            logger.error(
                "Unexpected error refreshing token in Vault for gateway %s, user %s (http_status=%s, error_type=%s). Preserving token for retry.",
                SecurityValidator.sanitize_log_message(gateway_id),
                SecurityValidator.sanitize_log_message(app_user_email),
                http_status,
                type(e).__name__,
            )
            # Preserve token - this is likely a transient or configuration issue
            return None

    async def _refresh_token_details(
        self,
        gateway_id: str,
        team_id: str,
        app_user_email: str,
        refresh_token: str,
        vault_data: dict,
    ) -> AccessTokenDetails:
        """Inner refresh logic — called only while the per-key lock is held.

        Args:
            gateway_id: Gateway ID
            team_id: Team identifier
            app_user_email: ContextForge user email
            refresh_token: Plain-text refresh token
            vault_data: Current Vault token data (for preserving metadata)

        Returns:
            Access token and metadata after a successful refresh
        """
        # Get the gateway configuration
        gateway = self._load_gateway_for_refresh(gateway_id)

        if not gateway or not gateway.oauth_config:
            logger.error("No OAuth configuration found for gateway %s", SecurityValidator.sanitize_log_message(gateway_id))
            raise TokenReauthorizationRequired()

        # PR #4341: Refuse refresh on private gateway whose owner != token owner
        if not check_private_gateway_access(
            gateway_visibility=getattr(gateway, "visibility", "public"),
            gateway_owner_email=getattr(gateway, "owner_email", None),
            token_owner_email=app_user_email,
            gateway_id=gateway_id,
        ):
            raise TokenReauthorizationRequired()

        oauth_config = gateway.oauth_config.copy()

        # Decrypt client_secret before calling the token endpoint.
        # The gateway record stores client_secret encrypted at rest (same as DB backend).
        # Sending an encrypted ciphertext envelope to the IdP causes repeated
        # invalid_client errors that can trigger IdP rate-limiting / account lockout.
        # Fail closed: raise OAuthError so the outer handler preserves the stored
        # token for a later retry (same behaviour as DatabaseTokenBackend:436-446).
        if "client_secret" in oauth_config and oauth_config["client_secret"]:
            encryption_secret = getattr(self.settings, "auth_encryption_secret", None)
            if encryption_secret:
                try:
                    from mcpgateway.services.encryption_service import get_encryption_service  # pylint: disable=import-outside-toplevel

                    encryption = get_encryption_service(encryption_secret)
                    decrypted_secret = await encryption.decrypt_secret_async(oauth_config["client_secret"])
                    if decrypted_secret is None:
                        raise OAuthError(
                            f"client_secret decryption failed for gateway {gateway_id}: "
                            "decrypt_secret_async returned None (wrong AUTH_ENCRYPTION_SECRET or corrupted ciphertext). "
                            "Check that AUTH_ENCRYPTION_SECRET matches the value used when the gateway was stored."
                        )
                    oauth_config["client_secret"] = decrypted_secret
                except OAuthError:
                    raise
                except Exception as enc_err:
                    # Fail closed: raise so the outer OAuthError handler preserves
                    # the stored token for a later retry rather than sending the
                    # raw ciphertext envelope as the literal client_secret to the IdP
                    # (same behaviour as DatabaseTokenBackend lines 436-446).
                    raise OAuthError(f"client_secret decryption setup failed for gateway {gateway_id}: {enc_err}") from enc_err

        # RFC 8707: Set resource parameter for JWT access tokens during refresh
        # PR #5244: Apply omit_resource flag and normalize resource parameter
        apply_omit_resource_and_normalize(oauth_config, gateway.url, gateway_id)

        # Use OAuthManager to refresh the token
        oauth_manager = self._build_oauth_manager()

        logger.info(
            "Attempting to refresh token in Vault for gateway %s, user %s",
            SecurityValidator.sanitize_log_message(gateway_id),
            SecurityValidator.sanitize_log_message(app_user_email),
        )
        token_response = await oauth_manager.refresh_token(
            refresh_token,
            oauth_config,
            ca_certificate=gateway.ca_certificate,
            client_cert=gateway.client_cert,
            client_key=gateway.client_key,
        )

        # Extract new tokens
        new_access_token = token_response["access_token"]
        rotated = "refresh_token" in token_response and bool(token_response.get("refresh_token")) and token_response.get("refresh_token") != refresh_token
        new_refresh_token = token_response.get("refresh_token") or refresh_token
        raw_expires_in = parse_expires_in(token_response)
        expires_in = raw_expires_in

        # PR #5244: Preserve prior TTL if refresh response omits expires_in
        if expires_in is None:
            expires_in = compute_prior_ttl(
                vault_data.get("expires_at"),
                vault_data.get("updated_at"),
                gateway_id,
            )
            if expires_in is None:
                logger.info(
                    "No expires_in on refresh response for gateway %s; no prior TTL to preserve",
                    SecurityValidator.sanitize_log_message(gateway_id),
                )

        # Store refreshed tokens back to Vault.
        # Round-trip the previously-learned audience/issuer so they are not
        # erased by the refresh cycle — the refresh response never carries
        # aud/iss, and store_tokens guards with `if not None`.
        stored = await self.store_tokens(
            gateway_id=gateway_id,
            team_id=team_id,
            user_id=vault_data.get("user_id", ""),
            app_user_email=app_user_email,
            access_token=new_access_token,
            refresh_token=new_refresh_token,
            expires_in=expires_in,
            scopes=vault_data["token"]["scopes"],
            learned_aud=vault_data.get("learned_aud"),
            learned_iss=vault_data.get("learned_iss"),
        )

        logger.info(
            "Successfully refreshed token in Vault for gateway %s, user %s (expires_in=%s, effective_ttl=%s, refresh_token_rotated=%s)",
            SecurityValidator.sanitize_log_message(gateway_id),
            SecurityValidator.sanitize_log_message(app_user_email),
            raw_expires_in,
            expires_in,
            rotated,
        )

        return AccessTokenDetails(access_token=stored.access_token, expires_at=stored.expires_at, scopes=stored.scopes, token_type=stored.token_type)
