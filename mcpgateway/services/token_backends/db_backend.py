# -*- coding: utf-8 -*-
"""Location: ./mcpgateway/services/token_backends/db_backend.py
Copyright contributors to the MCP-CONTEXT-FORGE project
SPDX-License-Identifier: Apache-2.0

Database token storage backend.

Phase 1: Minimal extraction (copy-paste from existing token_storage_service.py).
Accepts team_id parameter but COMPLETELY IGNORES it - no database schema changes.
This is purely code reorganization to enable the façade pattern.

Phase 2 (future): Add team_id column to oauth_tokens table and use it in queries.
"""

import asyncio
from contextvars import ContextVar
import logging
from weakref import WeakValueDictionary
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import and_, delete, or_, select
from sqlalchemy.orm import Session
from sqlalchemy.orm.exc import StaleDataError

from mcpgateway.common.validators import SecurityValidator
from mcpgateway.config import Settings
from mcpgateway.db import Gateway, OAuthToken, fresh_db_session
from mcpgateway.services.encryption_service import get_encryption_service
from mcpgateway.services.oauth_manager import OAuthError, OAuthInvalidGrantError, OAuthManager, parse_expires_in

from .base import AbstractTokenBackend, AccessTokenDetails, TokenReauthorizationRequired, TokenRecord, ValidationToken
from .refresh_helpers import apply_omit_resource_and_normalize, check_private_gateway_access, compute_effective_refresh_threshold, compute_prior_ttl

logger = logging.getLogger(__name__)
_RefreshResult = tuple[Optional[str], Optional[str], Optional[BaseException]]
_refresh_locks: WeakValueDictionary[tuple[asyncio.AbstractEventLoop, str, str], asyncio.Lock] = WeakValueDictionary()
_inflight_refreshes: dict[tuple[asyncio.AbstractEventLoop, str, str], asyncio.Task[_RefreshResult]] = {}
_last_refresh_outcome: ContextVar[str | None] = ContextVar("_db_last_refresh_outcome", default=None)


# Note: _preserve_prior_ttl() has been replaced by compute_prior_ttl() from refresh_helpers.py
# to avoid code duplication between DatabaseTokenBackend and VaultTokenBackend.


class DatabaseTokenBackend(AbstractTokenBackend):
    """
    Database token storage backend (Phase 1 - minimal extraction).

    IMPORTANT: Accepts team_id parameter but COMPLETELY IGNORES it.
    NO database schema changes. SQL queries use (gateway_id, app_user_email) as before.
    This is purely code reorganization to enable the façade pattern.

    Phase 2 will add team_id column and update queries.
    """

    def __init__(self, db: Session, settings: Settings):
        """Initialize database backend.

        Args:
            db: SQLAlchemy database session
            settings: Application settings
        """
        self.db = db
        self.settings = settings
        try:
            self.encryption = get_encryption_service(settings.auth_encryption_secret)
        except (ImportError, AttributeError):
            logger.warning("OAuth encryption not available, using plain text storage")
            self.encryption = None

    async def store_tokens(
        self,
        gateway_id: str,
        team_id: str,  # ← Phase 1: Accepted but NOT used (no DB column yet)
        user_id: str,
        app_user_email: str,
        access_token: str,
        refresh_token: str | None,
        expires_in: int | None,
        scopes: list[str],
        learned_aud: str | None = None,
        learned_iss: str | None = None,
    ) -> TokenRecord:
        """Store OAuth tokens in database.

        Phase 1: team_id parameter is IGNORED. No database schema changes.
        Query uses (gateway_id, app_user_email) as unique key.

        Args:
            gateway_id: Gateway ID (FK to gateways.id)
            team_id: Team identifier (IGNORED in Phase 1)
            user_id: OAuth provider user ID
            app_user_email: ContextForge user email
            access_token: Access token (will be encrypted)
            refresh_token: Refresh token (will be encrypted)
            expires_in: Token expiration in seconds, or None
            scopes: OAuth scopes
            learned_aud: Learned JWT audience from token introspection (stored in DB)
            learned_iss: Learned JWT issuer from token introspection (stored in DB)

        Returns:
            TokenRecord with plain-text tokens

        Raises:
            OAuthError: If storage fails
        """
        try:
            # Encrypt sensitive tokens if encryption is available
            encrypted_access = access_token
            encrypted_refresh = refresh_token

            if self.encryption:
                encrypted_access = await self.encryption.encrypt_secret_async(access_token)
                if refresh_token:
                    encrypted_refresh = await self.encryption.encrypt_secret_async(refresh_token)

            now = datetime.now(timezone.utc)

            # Calculate expiration (None if provider does not specify expires_in)
            if expires_in is not None:
                expires_at = now + timedelta(seconds=expires_in)
            else:
                logger.info(
                    "No expires_in from OAuth provider for gateway %s; token will not auto-expire",
                    SecurityValidator.sanitize_log_message(gateway_id),
                )
                expires_at = None

            # PHASE 1: Query by (gateway_id, app_user_email) - team_id IGNORED
            token_record = self.db.execute(select(OAuthToken).where(OAuthToken.gateway_id == gateway_id, OAuthToken.app_user_email == app_user_email)).scalar_one_or_none()

            if token_record:
                # Update existing record
                token_record.user_id = user_id
                token_record.access_token = encrypted_access
                token_record.refresh_token = encrypted_refresh
                token_record.expires_at = expires_at
                token_record.scopes = scopes
                # Only overwrite when caller supplies a value — never erase a
                # previously-learned audience/issuer with None on re-auth.
                if learned_aud is not None:
                    token_record.learned_aud = learned_aud
                if learned_iss is not None:
                    token_record.learned_iss = learned_iss
                token_record.updated_at = now
                logger.info(
                    "Updated OAuth tokens for gateway %s, app user %s, OAuth user %s (expires_in=%s)",
                    SecurityValidator.sanitize_log_message(gateway_id),
                    SecurityValidator.sanitize_log_message(app_user_email),
                    SecurityValidator.sanitize_log_message(user_id),
                    expires_in,
                )
            else:
                # Create new record with explicit timestamps so expires_at - updated_at matches expires_in
                token_record = OAuthToken(
                    gateway_id=gateway_id,
                    user_id=user_id,
                    app_user_email=app_user_email,
                    access_token=encrypted_access,
                    refresh_token=encrypted_refresh,
                    expires_at=expires_at,
                    scopes=scopes,
                    learned_aud=learned_aud,
                    learned_iss=learned_iss,
                    created_at=now,
                    updated_at=now,
                )
                self.db.add(token_record)
                logger.info(
                    "Stored new OAuth tokens for gateway %s, app user %s, OAuth user %s (expires_in=%s)",
                    SecurityValidator.sanitize_log_message(gateway_id),
                    SecurityValidator.sanitize_log_message(app_user_email),
                    SecurityValidator.sanitize_log_message(user_id),
                    expires_in,
                )

            self.db.commit()

            # Return TokenRecord with plain-text tokens
            return TokenRecord(
                gateway_id=gateway_id,
                mcp_url=self._resolve_mcp_url(gateway_id),
                team_id="default",  # Phase 1: fallback (no DB source)
                user_id=user_id,
                app_user_email=app_user_email,
                access_token=access_token,  # Plain-text in return value
                refresh_token=refresh_token,
                token_type="Bearer",  # nosec B106 - OAuth token_type constant, not a password
                expires_at=expires_at,
                scopes=scopes,
                created_at=token_record.created_at,
                updated_at=now,
            )

        except Exception as e:
            self.db.rollback()
            # Log full detail server-side; surface only a generic message to
            # the caller to avoid leaking DB internals (CWE-209).
            logger.error(
                "Failed to store OAuth tokens for gateway %s: %s",
                SecurityValidator.sanitize_log_message(gateway_id),
                str(e),
                exc_info=True,
            )
            raise OAuthError("Token storage failed")

    @staticmethod
    def _get_refresh_lock(gateway_id: str, app_user_email: str) -> asyncio.Lock:
        """Return the per-loop asyncio lock for a gateway and user.

        Args:
            gateway_id: Gateway identifier.
            app_user_email: Authenticated caller's email.

        Returns:
            An asyncio.Lock shared by concurrent coroutines on the current event loop.
        """
        key = (asyncio.get_running_loop(), gateway_id, app_user_email)
        lock = _refresh_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            _refresh_locks[key] = lock
        return lock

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

    def _uses_detached_db_session(self) -> bool:
        """Return True when background refresh should open its own DB sessions.

        Skips detached sessions when tests supply a mock Session or override
        ``_refresh_access_token`` directly.

        Returns:
            True when real SQLAlchemy sessions and unpatched refresh logic are active.
        """
        return isinstance(self.db, Session) and type(self)._refresh_access_token is DatabaseTokenBackend._refresh_access_token and "_refresh_access_token" not in self.__dict__

    async def _is_same_refresh_token(
        self,
        stored_refresh: str | None,
        attempted_encrypted_refresh: str | None,
        attempted_refresh_token: str | None,
    ) -> bool:
        """Check whether the persisted refresh token matches the one just used.

        Args:
            stored_refresh: Current encrypted or plain refresh token in the database.
            attempted_encrypted_refresh: Encrypted refresh token snapshot sent for refresh.
            attempted_refresh_token: Plain-text refresh token sent for refresh.

        Returns:
            True when the database still holds the same refresh token.
        """
        if not isinstance(stored_refresh, str) or attempted_encrypted_refresh is None:
            return False
        if stored_refresh == attempted_encrypted_refresh:
            return True
        if self.encryption and attempted_refresh_token is not None:
            try:
                return await self.encryption.decrypt_secret_async(stored_refresh) == attempted_refresh_token
            except Exception:
                return False
        return False

    async def _decrypt_access_token(self, token_record: OAuthToken) -> str | None:
        """Return the plain-text access token for a stored record.

        Args:
            token_record: Stored OAuth token row.

        Returns:
            Decrypted access token string, or None when decryption fails.
        """
        if self.encryption:
            return await self.encryption.decrypt_secret_async(token_record.access_token)
        return token_record.access_token

    async def get_user_token_details(self, gateway_id: str, team_id: str | None, app_user_email: str, threshold_seconds: int = 300) -> AccessTokenDetails | None:
        """Return the caller's token and metadata, preserving failure reasons.

        Args:
            gateway_id: Gateway identifier.
            team_id: Storage scope, unused by the database backend.
            app_user_email: Authenticated caller's email.
            threshold_seconds: Refresh window in seconds.

        Returns:
            Access token details, or None when no row exists.

        Raises:
            TokenReauthorizationRequired: The stored grant needs authorization.
            OAuthError: The provider cannot refresh an expired token.
            ValueError: The stored access token cannot be decrypted.
        """
        async with self._get_refresh_lock(gateway_id, app_user_email):
            return await self._get_user_token_details_locked(gateway_id, app_user_email, threshold_seconds)

    async def _get_user_token_details_locked(self, gateway_id: str, app_user_email: str, threshold_seconds: int) -> AccessTokenDetails | None:
        """Read the latest token row and refresh it while holding the in-process lock.

        When using real database sessions, refresh runs in a shielded detached task
        with short-lived sessions so no row lock is held across HTTP calls and caller
        cancellation cannot drop rotated refresh tokens.

        Args:
            gateway_id: Gateway identifier.
            app_user_email: Authenticated caller's email.
            threshold_seconds: Refresh window in seconds.

        Returns:
            Access token details, or None when no row exists.

        Raises:
            TokenReauthorizationRequired: The stored grant needs authorization.
            OAuthError: The provider cannot refresh an expired token.
            ValueError: The stored access token cannot be decrypted.
        """
        use_detached = self._uses_detached_db_session()
        token_record = self._select_token_record(gateway_id, app_user_email, for_update=not use_detached)
        if token_record is None:
            return None
        if self._is_non_bearer(token_record):
            raise TokenReauthorizationRequired("Stored token is not a Bearer token")
        access_token = None
        effective_threshold = compute_effective_refresh_threshold(token_record.expires_at, token_record.updated_at, threshold_seconds)
        if self._is_token_expired(token_record, effective_threshold) and token_record.refresh_token:
            new_token, outcome, err = await self._await_single_flight_refresh(gateway_id, app_user_email, threshold_seconds, token_record)
            if new_token is not None:
                access_token = new_token
                if use_detached:
                    self.db.expire_all()
                    refreshed_record = self._select_token_record(gateway_id, app_user_email)
                    if refreshed_record is not None:
                        token_record = refreshed_record
            elif outcome == "invalid_grant_deleted" or isinstance(err, OAuthInvalidGrantError):
                raise TokenReauthorizationRequired() from err
            elif isinstance(err, TokenReauthorizationRequired):
                raise err
            elif err is not None:
                if self._is_token_expired(token_record, 0):
                    raise err
                logger.warning(
                    "OAuth token refresh failed for gateway %s, user %s; returning the current token: %s",
                    SecurityValidator.sanitize_log_message(gateway_id),
                    SecurityValidator.sanitize_log_message(app_user_email),
                    type(err).__name__,
                )
        if access_token is None:
            if self._is_token_expired(token_record, 0):
                raise TokenReauthorizationRequired()
            access_token = await self._decrypt_access_token(token_record)
        if not access_token:
            raise ValueError("Stored access token cannot be decrypted")
        return AccessTokenDetails(access_token=access_token, expires_at=token_record.expires_at, scopes=token_record.scopes, token_type=token_record.token_type or "Bearer")

    def _select_token_record(self, gateway_id: str, app_user_email: str, for_update: bool = False) -> OAuthToken | None:
        """Load the stored token row for a gateway and user.

        Args:
            gateway_id: Gateway identifier.
            app_user_email: Authenticated caller's email.
            for_update: Re-read the row from the database and lock it where supported.

        Returns:
            The token row, or None when no row exists.
        """
        statement = select(OAuthToken).where(OAuthToken.gateway_id == gateway_id, OAuthToken.app_user_email == app_user_email)
        if for_update:
            statement = statement.with_for_update().execution_options(populate_existing=True)
        return self.db.execute(statement).scalar_one_or_none()

    @staticmethod
    def _is_non_bearer(token_record: OAuthToken) -> bool:
        """Return True when the stored token declares a type other than Bearer.

        Args:
            token_record: OAuth token record to inspect.

        Returns:
            True for a non-empty token type other than ``bearer`` (case-insensitive).
        """
        token_type = getattr(token_record, "token_type", None)
        return bool(token_type) and token_type.lower() != "bearer"

    async def get_user_token(
        self,
        gateway_id: str,
        team_id: str,  # ← Phase 1: Accepted but NOT used
        app_user_email: str,
        threshold_seconds: int = 300,
    ) -> str | None:
        """Get valid access token, refreshing if necessary.

        Phase 1: team_id parameter is IGNORED. Query uses (gateway_id, app_user_email).

        Args:
            gateway_id: Gateway ID
            team_id: Team identifier (IGNORED in Phase 1)
            app_user_email: ContextForge user email
            threshold_seconds: Seconds before expiry to consider token expired

        Returns:
            Plain-text access token or None
        """
        try:
            # PHASE 1: Query by (gateway_id, app_user_email) - team_id IGNORED
            token_record = self._select_token_record(gateway_id, app_user_email)

            if not token_record:
                logger.debug(
                    "No OAuth tokens found for gateway %s, app user %s",
                    SecurityValidator.sanitize_log_message(gateway_id),
                    SecurityValidator.sanitize_log_message(app_user_email),
                )
                return None

            # Verify token_type is Bearer
            if self._is_non_bearer(token_record):
                logger.warning(
                    "Unexpected token_type '%s' for gateway %s, app user %s; expected 'Bearer'",
                    token_record.token_type,
                    SecurityValidator.sanitize_log_message(gateway_id),
                    SecurityValidator.sanitize_log_message(app_user_email),
                )

            # Check if token is expired or within the adaptive proactive-refresh window
            effective_threshold = compute_effective_refresh_threshold(token_record.expires_at, token_record.updated_at, threshold_seconds)
            if self._is_token_expired(token_record, effective_threshold):
                if not token_record.refresh_token:
                    if not self._is_token_expired(token_record, 0):
                        logger.debug(
                            "OAuth token near expiry without refresh_token for gateway %s, app user %s; returning current valid token",
                            SecurityValidator.sanitize_log_message(gateway_id),
                            SecurityValidator.sanitize_log_message(app_user_email),
                        )
                        return await self._decrypt_access_token(token_record)
                    logger.info(
                        "OAuth token expired with no refresh_token for gateway %s, app user %s",
                        SecurityValidator.sanitize_log_message(gateway_id),
                        SecurityValidator.sanitize_log_message(app_user_email),
                    )
                    return None

                async with self._get_refresh_lock(gateway_id, app_user_email):
                    # Re-read the latest row under lock to avoid duplicate refreshes
                    token_record = self._select_token_record(gateway_id, app_user_email, for_update=not self._uses_detached_db_session())
                    if not token_record:
                        return None

                    effective_threshold = compute_effective_refresh_threshold(token_record.expires_at, token_record.updated_at, threshold_seconds)
                    if not self._is_token_expired(token_record, effective_threshold):
                        logger.debug(
                            "OAuth token already refreshed by concurrent request for gateway %s, app user %s",
                            SecurityValidator.sanitize_log_message(gateway_id),
                            SecurityValidator.sanitize_log_message(app_user_email),
                        )
                        return await self._decrypt_access_token(token_record)

                    if not token_record.refresh_token:
                        if not self._is_token_expired(token_record, 0):
                            return await self._decrypt_access_token(token_record)
                        return None

                    logger.info(
                        "OAuth token near expiry or expired for gateway %s, app user %s (effective_threshold=%ss)",
                        SecurityValidator.sanitize_log_message(gateway_id),
                        SecurityValidator.sanitize_log_message(app_user_email),
                        effective_threshold,
                    )
                    new_token, outcome, _err = await self._await_single_flight_refresh(gateway_id, app_user_email, threshold_seconds, token_record)

                    if new_token:
                        return new_token
                    if outcome == "invalid_grant_deleted":
                        return None
                    if not self._is_token_expired(token_record, 0):
                        logger.warning(
                            "OAuth token refresh failed for gateway %s, app user %s; falling back to current unexpired access token",
                            SecurityValidator.sanitize_log_message(gateway_id),
                            SecurityValidator.sanitize_log_message(app_user_email),
                        )
                        return await self._decrypt_access_token(token_record)
                    return None

            # Decrypt and return valid token
            return await self._decrypt_access_token(token_record)

        except Exception as e:
            logger.error("Failed to retrieve OAuth token: %s", str(e))
            return None

    async def read_validation_token(self, gateway_id: str, team_id: str | None, app_user_email: str) -> ValidationToken | None:
        """Read the caller's exact gateway token without refreshing or modifying it.

        Args:
            gateway_id: Exact gateway identifier.
            team_id: Unused database backend path context.
            app_user_email: Authenticated caller identity.

        Returns:
            Token status and valid access token, or None when authorization is absent.
        """
        record = self._select_token_record(gateway_id, app_user_email)
        if record is None:
            return None
        if self._is_token_expired(record, 0):
            return ValidationToken("expired")
        if self._is_non_bearer(record):
            return ValidationToken("invalid")
        token = await self.encryption.decrypt_secret_async(record.access_token) if self.encryption else record.access_token
        return ValidationToken("valid", token) if token else ValidationToken("invalid")

    async def get_token_info(
        self,
        gateway_id: str,
        team_id: str,  # ← Phase 1: Accepted but NOT used
        app_user_email: str,
    ) -> dict | None:
        """Get non-sensitive token metadata.

        Phase 1: team_id parameter is IGNORED.

        Returns ``None`` only when no token record exists for this
        (gateway_id, app_user_email) pair. An unexpected failure (e.g. a DB
        error) is logged and re-raised rather than swallowed to ``None``, so
        callers exposing this through a user-facing status field (see
        ``mcpgateway.routers.oauth_router._get_caller_token_status``) can
        distinguish "never authorized" from "lookup failed" - the two read
        identically to a caller if both collapse to ``None``.

        Args:
            gateway_id: Gateway ID
            team_id: Team identifier (IGNORED in Phase 1)
            app_user_email: ContextForge user email

        Returns:
            Token info dict, or None if no token is stored.

        Raises:
            Exception: Propagated from the underlying database query on failure.
        """
        try:
            # PHASE 1: Query by (gateway_id, app_user_email) - team_id IGNORED
            token_record = self.db.execute(select(OAuthToken).where(OAuthToken.gateway_id == gateway_id, OAuthToken.app_user_email == app_user_email)).scalar_one_or_none()

            if not token_record:
                return None

            # Determine status
            is_expired = self._is_token_expired(token_record, 0)
            near_threshold = compute_effective_refresh_threshold(token_record.expires_at, token_record.updated_at, 300)
            is_near_expiry = not is_expired and self._is_token_expired(token_record, near_threshold)

            if is_expired:
                status = "expired"
            elif is_near_expiry:
                status = "near_expiry"
            else:
                status = "valid"

            return {
                "scopes": token_record.scopes,
                "expires_at": token_record.expires_at.isoformat() if token_record.expires_at else None,
                "status": status,
                "updated_at": token_record.updated_at.isoformat(),
            }

        except Exception as e:
            logger.error("Failed to get token info: %s", str(e))
            raise

    async def get_token_info_bulk(
        self,
        gateway_ids: list[str],
        team_id: str,  # ← Phase 1: Accepted but NOT used
        app_user_email: str,
    ) -> dict[str, dict | Exception | None]:
        """Bulk-lookup non-sensitive token metadata for multiple gateways.

        Overrides the loop-based default in :class:`AbstractTokenBackend` with a
        single ``WHERE gateway_id IN (...) AND app_user_email = :email`` query, so a
        batch status request issues one round trip regardless of how many gateway
        ids it covers.

        Phase 1: team_id parameter is IGNORED (matches get_token_info()).

        Args:
            gateway_ids: Gateway IDs to look up.
            team_id: Team identifier (IGNORED in Phase 1).
            app_user_email: ContextForge user email.

        Returns:
            Mapping of gateway_id to the same dict get_token_info() returns, or
            None for ids with no stored token. Ids with no matching row are simply
            absent from the underlying query result and mapped to None below.

        Raises:
            Exception: Propagated from the underlying database query on failure -
                a single query backs the whole batch, so a DB error is not
                isolated to one id the way the default per-item loop would.
        """
        if not gateway_ids:
            return {}

        try:
            token_records = self.db.execute(select(OAuthToken).where(OAuthToken.gateway_id.in_(gateway_ids), OAuthToken.app_user_email == app_user_email)).scalars().all()
        except Exception as e:
            logger.error("Failed to get bulk token info: %s", str(e))
            raise

        records_by_gateway = {record.gateway_id: record for record in token_records}

        results: dict[str, dict | Exception | None] = {}
        for gateway_id in gateway_ids:
            token_record = records_by_gateway.get(gateway_id)
            if not token_record:
                results[gateway_id] = None
                continue

            is_expired = self._is_token_expired(token_record, 0)
            near_threshold = compute_effective_refresh_threshold(token_record.expires_at, token_record.updated_at, 300)
            is_near_expiry = not is_expired and self._is_token_expired(token_record, near_threshold)

            if is_expired:
                status = "expired"
            elif is_near_expiry:
                status = "near_expiry"
            else:
                status = "valid"

            results[gateway_id] = {
                "scopes": token_record.scopes,
                "expires_at": token_record.expires_at.isoformat() if token_record.expires_at else None,
                "status": status,
                "updated_at": token_record.updated_at.isoformat(),
            }

        return results

    async def revoke_user_tokens(
        self,
        gateway_id: str,
        team_id: str,  # ← Phase 1: Accepted but NOT used
        app_user_email: str,
    ) -> bool:
        """Revoke/delete stored tokens.

        Phase 1: team_id parameter is IGNORED.

        Args:
            gateway_id: Gateway ID
            team_id: Team identifier (IGNORED in Phase 1)
            app_user_email: ContextForge user email

        Returns:
            True if deleted, False if not found
        """
        try:
            # PHASE 1: Query by (gateway_id, app_user_email) - team_id IGNORED
            token_record = self.db.execute(select(OAuthToken).where(OAuthToken.gateway_id == gateway_id, OAuthToken.app_user_email == app_user_email)).scalar_one_or_none()

            if token_record:
                self.db.delete(token_record)
                self.db.commit()
                logger.info(
                    "Revoked OAuth tokens for gateway %s, user %s",
                    SecurityValidator.sanitize_log_message(gateway_id),
                    SecurityValidator.sanitize_log_message(app_user_email),
                )
                return True

            return False

        except Exception as e:
            self.db.rollback()
            logger.error("Failed to revoke OAuth tokens: %s", str(e))
            return False

    async def cleanup_expired_tokens(
        self,
        max_age_days: int = 30,
    ) -> int:
        """Clean up stale OAuth tokens.

        Two cohorts are deleted:
        1. Tokens whose expires_at is older than cutoff
        2. Tokens with expires_at IS NULL whose updated_at is older than cutoff

        Args:
            max_age_days: Maximum age of tokens to keep

        Returns:
            Number of tokens deleted
        """
        try:
            cutoff_date = datetime.now(tz=timezone.utc) - timedelta(days=max_age_days)

            stale_filter = or_(
                OAuthToken.expires_at < cutoff_date,
                and_(OAuthToken.expires_at.is_(None), OAuthToken.updated_at < cutoff_date),
            )
            result = self.db.execute(delete(OAuthToken).where(stale_filter))
            count = result.rowcount

            self.db.commit()

            if count > 0:
                logger.info("Cleaned up %d stale OAuth tokens", count)

            return count

        except Exception as e:
            self.db.rollback()
            logger.error("Failed to cleanup expired tokens: %s", e)
            return 0

    # ──────────────────────────────────────────────────────────────────────
    # Private helper methods (from original token_storage_service.py)
    # ──────────────────────────────────────────────────────────────────────

    async def _refresh_access_token(self, token_record: OAuthToken, raise_errors: bool = False) -> Optional[str]:
        """Refresh an expired access token using refresh token.

        Args:
            token_record: OAuth token record to refresh
            raise_errors: Preserve failure reasons for strict retrieval.

        Returns:
            New access token or None if refresh failed
        """
        attempted_encrypted_refresh: str | None = None
        attempted_refresh_token: str | None = None
        try:
            if not token_record.refresh_token:
                logger.warning("No refresh token available for gateway %s", SecurityValidator.sanitize_log_message(token_record.gateway_id))
                return None

            attempted_encrypted_refresh = token_record.refresh_token

            # Get the gateway configuration
            gateway = self.db.query(Gateway).filter(Gateway.id == token_record.gateway_id).first()

            if not gateway or not gateway.oauth_config:
                if raise_errors:
                    raise OAuthError("Gateway OAuth configuration unavailable")
                logger.error("No OAuth configuration found for gateway %s", SecurityValidator.sanitize_log_message(token_record.gateway_id))
                return None

            # PR #4341: Refuse refresh on private gateway whose owner != token owner
            if not check_private_gateway_access(
                gateway_visibility=getattr(gateway, "visibility", "public"),
                gateway_owner_email=getattr(gateway, "owner_email", None),
                token_owner_email=token_record.app_user_email,
                gateway_id=token_record.gateway_id,
            ):
                if raise_errors:
                    raise TokenReauthorizationRequired()
                return None

            # Decrypt the refresh token
            refresh_token = token_record.refresh_token
            if self.encryption:
                try:
                    refresh_token = await self.encryption.decrypt_secret_async(refresh_token)
                except Exception as e:
                    if raise_errors:
                        raise
                    logger.error("Failed to decrypt refresh token for gateway %s (%s)", SecurityValidator.sanitize_log_message(token_record.gateway_id), type(e).__name__)
                    return None
            attempted_refresh_token = refresh_token

            # Decrypt client_secret if encryption is available.
            # Always attempt decryption rather than using an is_encrypted() heuristic.
            # Fail closed on decryption failure: decrypt_secret_async() is the idempotent
            # wrapper — it returns None (never raises) when decryption fails due to a wrong
            # key or corrupted ciphertext. Sending None or the raw ciphertext envelope as a
            # literal client_secret to an Authorization Server causes repeated invalid_client
            # attempts that can trigger IdP rate-limiting/lockout. We raise OAuthError on
            # None so the outer OAuthError handler preserves the token for a later retry.
            oauth_config = gateway.oauth_config.copy()
            if "client_secret" in oauth_config and oauth_config["client_secret"]:
                if self.encryption:
                    client_secret_value = oauth_config["client_secret"]
                    decrypted_secret = await self.encryption.decrypt_secret_async(client_secret_value)
                    if decrypted_secret is None:
                        raise OAuthError(
                            f"client_secret decryption failed for gateway {token_record.gateway_id}: "
                            "decrypt_secret_async returned None (wrong AUTH_ENCRYPTION_SECRET or corrupted ciphertext). "
                            "Check that AUTH_ENCRYPTION_SECRET matches the value used when the gateway was stored."
                        )
                    oauth_config["client_secret"] = decrypted_secret

            # RFC 8707: Set resource parameter for JWT access tokens during refresh
            # PR #5244: Apply omit_resource flag and normalize resource parameter
            apply_omit_resource_and_normalize(oauth_config, gateway.url, token_record.gateway_id)

            # Use OAuthManager to refresh the token
            oauth_manager = self._build_oauth_manager()

            logger.info(
                "Attempting to refresh token for gateway %s, user %s",
                SecurityValidator.sanitize_log_message(token_record.gateway_id),
                SecurityValidator.sanitize_log_message(token_record.app_user_email),
            )
            token_response = await oauth_manager.refresh_token(
                refresh_token,
                oauth_config,
                ca_certificate=gateway.ca_certificate,
                client_cert=gateway.client_cert,
                client_key=gateway.client_key,
            )

            # Update stored tokens with new values
            new_access_token = token_response["access_token"]
            rotated = "refresh_token" in token_response and bool(token_response.get("refresh_token")) and token_response.get("refresh_token") != refresh_token
            new_refresh_token = token_response.get("refresh_token") or refresh_token
            expires_in = parse_expires_in(token_response)

            # Encrypt new tokens
            encrypted_access = new_access_token
            encrypted_refresh = new_refresh_token
            if self.encryption:
                encrypted_access = await self.encryption.encrypt_secret_async(new_access_token)
                encrypted_refresh = await self.encryption.encrypt_secret_async(new_refresh_token)

            # Update the token record
            token_record.access_token = encrypted_access
            token_record.refresh_token = encrypted_refresh
            now = datetime.now(timezone.utc)
            effective_ttl = expires_in
            if expires_in is not None:
                token_record.expires_at = now + timedelta(seconds=expires_in)
            else:
                # PR #5244: Preserve prior TTL if available
                preserved_ttl = compute_prior_ttl(token_record.expires_at, token_record.updated_at, token_record.gateway_id)
                if preserved_ttl is not None:
                    token_record.expires_at = now + timedelta(seconds=preserved_ttl)
                    effective_ttl = preserved_ttl
                else:
                    logger.info(
                        "No expires_in on refresh response for gateway %s; no prior TTL to preserve",
                        SecurityValidator.sanitize_log_message(token_record.gateway_id),
                    )
                    token_record.expires_at = None
            token_record.updated_at = now

            self.db.commit()
            logger.info(
                "Successfully refreshed token for gateway %s, user %s (expires_in=%s, effective_ttl=%s, refresh_token_rotated=%s)",
                SecurityValidator.sanitize_log_message(token_record.gateway_id),
                SecurityValidator.sanitize_log_message(token_record.app_user_email),
                expires_in,
                effective_ttl,
                rotated,
            )

            return new_access_token

        except OAuthInvalidGrantError as e:
            # RFC 6749 §5.2: invalid_grant is a permanent failure unless a concurrent
            # worker already rotated and saved a newer refresh token.
            error_code = getattr(e, "provider_error_code", None) or getattr(e, "error_code", "invalid_grant")
            http_status = getattr(e, "status_code", None)

            fresh_record = self._select_token_record(token_record.gateway_id, token_record.app_user_email, for_update=True)
            if fresh_record is None:
                logger.warning(
                    "Refresh token returned invalid_grant for gateway %s, user %s (error_code=%s, http_status=%s), but stored row is already absent",
                    SecurityValidator.sanitize_log_message(token_record.gateway_id),
                    SecurityValidator.sanitize_log_message(token_record.app_user_email),
                    error_code,
                    http_status,
                )
                _last_refresh_outcome.set("invalid_grant_deleted")
                if raise_errors:
                    raise
                return None

            stored_refresh = getattr(fresh_record, "refresh_token", None)
            if isinstance(stored_refresh, str) and attempted_encrypted_refresh is not None:
                if not await self._is_same_refresh_token(stored_refresh, attempted_encrypted_refresh, attempted_refresh_token):
                    logger.warning(
                        "Skipping token deletion after invalid_grant for gateway %s, user %s (error_code=%s, http_status=%s): refresh_token was updated by a concurrent refresh",
                        SecurityValidator.sanitize_log_message(token_record.gateway_id),
                        SecurityValidator.sanitize_log_message(token_record.app_user_email),
                        error_code,
                        http_status,
                    )
                    if not self._is_token_expired(fresh_record, 0):
                        return await self._decrypt_access_token(fresh_record)
                    if raise_errors:
                        raise
                    return None

            target_record = fresh_record if isinstance(stored_refresh, str) else token_record
            logger.warning(
                "Refresh token is permanently invalid for gateway %s, user %s (error_code=%s, http_status=%s). Deleting token to force re-authorization.",
                SecurityValidator.sanitize_log_message(token_record.gateway_id),
                SecurityValidator.sanitize_log_message(token_record.app_user_email),
                error_code,
                http_status,
            )
            try:
                self.db.delete(target_record)
                self.db.commit()
            except StaleDataError:
                self.db.rollback()
                logger.warning(
                    "Token row already removed concurrently during invalid_grant cleanup for gateway %s, user %s",
                    SecurityValidator.sanitize_log_message(token_record.gateway_id),
                    SecurityValidator.sanitize_log_message(token_record.app_user_email),
                )
            _last_refresh_outcome.set("invalid_grant_deleted")
            if raise_errors:
                raise
            return None
        except OAuthError as e:
            error_code = getattr(e, "provider_error_code", None) or getattr(e, "error_code", "oauth_error")
            http_status = getattr(e, "status_code", None)
            if raise_errors:
                raise
            # All other OAuth errors (invalid_client, invalid_request, network
            # failures wrapped as OAuthError, decryption failure, etc.).
            # These are configuration or transient errors — NOT a permanent
            # token failure.  Preserve the token so a later retry can succeed.
            logger.error(
                "Token refresh failed for gateway %s, user %s (error_code=%s, http_status=%s, error_type=%s). Preserving token for retry.",
                SecurityValidator.sanitize_log_message(token_record.gateway_id),
                SecurityValidator.sanitize_log_message(token_record.app_user_email),
                error_code,
                http_status,
                type(e).__name__,
            )
            return None
        except Exception as e:
            http_status = getattr(getattr(e, "response", None), "status_code", None)
            if raise_errors:
                raise
            # Non-OAuth errors (network, parsing, encryption, etc.)
            logger.error(
                "Unexpected error refreshing token for gateway %s, user %s (http_status=%s, error_type=%s). Preserving token for retry.",
                SecurityValidator.sanitize_log_message(token_record.gateway_id),
                SecurityValidator.sanitize_log_message(token_record.app_user_email),
                http_status,
                type(e).__name__,
            )
            # Preserve token - this is likely a transient or configuration issue
            return None

    async def _await_single_flight_refresh(
        self,
        gateway_id: str,
        app_user_email: str,
        threshold_seconds: int,
        token_record: OAuthToken,
    ) -> _RefreshResult:
        """Join or start a shielded single-flight OAuth refresh task.

        Shielding keeps an in-flight refresh alive even if the caller (such as a
        health check timeout) is cancelled, so rotated refresh tokens are still
        persisted to the database.

        Args:
            gateway_id: Gateway identifier.
            app_user_email: Authenticated caller's email.
            threshold_seconds: Proactive refresh threshold in seconds.
            token_record: Token record snapshot from the caller's session.

        Returns:
            Tuple of ``(new_access_token, outcome, error)``.
        """
        key = (asyncio.get_running_loop(), gateway_id, app_user_email)
        task = _inflight_refreshes.get(key)
        if task is None or task.done():
            if self._uses_detached_db_session():
                coro = self._run_detached_refresh(gateway_id, app_user_email, threshold_seconds)
            else:
                coro = self._run_inline_refresh_compat(token_record)
            task = asyncio.create_task(coro)
            _inflight_refreshes[key] = task

            def _cleanup(finished: asyncio.Task[_RefreshResult]) -> None:
                """Drop finished task references and consume unexpected exceptions.

                Args:
                    finished: Completed refresh task.
                """
                if _inflight_refreshes.get(key) is finished:
                    _inflight_refreshes.pop(key, None)
                if not finished.cancelled():
                    finished.exception()

            task.add_done_callback(_cleanup)

        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            logger.warning(
                "Caller cancelled while awaiting OAuth token refresh for gateway %s, user %s; allowing background refresh to finish",
                SecurityValidator.sanitize_log_message(gateway_id),
                SecurityValidator.sanitize_log_message(app_user_email),
            )
            raise

    async def _run_inline_refresh_compat(self, token_record: OAuthToken) -> _RefreshResult:
        """Run ``_refresh_access_token`` directly for mocked sessions and tests.

        Args:
            token_record: Token record passed from the caller.

        Returns:
            Tuple of ``(new_access_token, outcome, error)``.
        """
        outcome_ctx = _last_refresh_outcome.set(None)
        try:
            new_token = await self._refresh_access_token(token_record)
            return (new_token, _last_refresh_outcome.get(), None)
        except Exception as exc:
            return (None, _last_refresh_outcome.get(), exc)
        finally:
            _last_refresh_outcome.reset(outcome_ctx)

    async def _decrypt_refresh_inputs(
        self,
        gateway_id: str,
        attempted_encrypted_refresh: str,
        oauth_config: dict,
    ) -> tuple[str, dict]:
        """Decrypt the stored refresh token and gateway client secret.

        Args:
            gateway_id: Gateway identifier.
            attempted_encrypted_refresh: Stored refresh token value.
            oauth_config: Copied gateway OAuth config dictionary.

        Returns:
            Tuple of ``(plain_refresh_token, updated_oauth_config)``.

        Raises:
            OAuthError: If client_secret decryption fails.
        """
        refresh_token = attempted_encrypted_refresh
        if self.encryption:
            refresh_token = await self.encryption.decrypt_secret_async(refresh_token)
        if "client_secret" in oauth_config and oauth_config["client_secret"] and self.encryption:
            decrypted_secret = await self.encryption.decrypt_secret_async(oauth_config["client_secret"])
            if decrypted_secret is None:
                raise OAuthError(
                    f"client_secret decryption failed for gateway {gateway_id}: "
                    "decrypt_secret_async returned None (wrong AUTH_ENCRYPTION_SECRET or corrupted ciphertext). "
                    "Check that AUTH_ENCRYPTION_SECRET matches the value used when the gateway was stored."
                )
            oauth_config["client_secret"] = decrypted_secret
        return refresh_token, oauth_config

    def _load_detached_refresh_snapshot(
        self,
        gateway_id: str,
        app_user_email: str,
        threshold_seconds: int,
    ) -> tuple[str, dict | _RefreshResult]:
        """Read token and gateway snapshots in a short-lived database session.

        Args:
            gateway_id: Gateway identifier.
            app_user_email: Authenticated caller's email.
            threshold_seconds: Proactive refresh threshold in seconds.

        Returns:
            ``("early", result)`` when no refresh HTTP call is needed, or
            ``("ready", snapshot_dict)`` when a refresh should be executed.
        """
        with fresh_db_session() as read_db:
            token_record = read_db.execute(select(OAuthToken).where(OAuthToken.gateway_id == gateway_id, OAuthToken.app_user_email == app_user_email)).scalar_one_or_none()
            if token_record is None:
                return ("early", (None, None, None))
            if self._is_non_bearer(token_record):
                return ("early", (None, None, TokenReauthorizationRequired("Stored token is not a Bearer token")))
            effective_threshold = compute_effective_refresh_threshold(token_record.expires_at, token_record.updated_at, threshold_seconds)
            if not self._is_token_expired(token_record, effective_threshold):
                return ("fresh", {"encrypted_access": token_record.access_token})
            if not token_record.refresh_token:
                logger.warning("No refresh token available for gateway %s", SecurityValidator.sanitize_log_message(gateway_id))
                return ("early", (None, None, None))
            gateway = read_db.query(Gateway).filter(Gateway.id == gateway_id).first()
            if not gateway or not gateway.oauth_config:
                logger.error("No OAuth configuration found for gateway %s", SecurityValidator.sanitize_log_message(gateway_id))
                return ("early", (None, None, OAuthError("Gateway OAuth configuration unavailable")))
            if not check_private_gateway_access(
                gateway_visibility=getattr(gateway, "visibility", "public"),
                gateway_owner_email=getattr(gateway, "owner_email", None),
                token_owner_email=app_user_email,
                gateway_id=gateway_id,
            ):
                return ("early", (None, None, TokenReauthorizationRequired()))
            return (
                "ready",
                {
                    "attempted_encrypted_refresh": token_record.refresh_token,
                    "prior_expires_at": token_record.expires_at,
                    "prior_updated_at": token_record.updated_at,
                    "oauth_config": gateway.oauth_config.copy(),
                    "gateway_url": gateway.url,
                    "ca_certificate": gateway.ca_certificate,
                    "client_cert": gateway.client_cert,
                    "client_key": gateway.client_key,
                },
            )

    async def _persist_detached_refresh_success(
        self,
        gateway_id: str,
        app_user_email: str,
        snapshot: dict,
        attempted_refresh_token: str,
        new_access_token: str,
        encrypted_access: str,
        encrypted_refresh: str,
        expires_in: int | None,
        rotated: bool,
    ) -> _RefreshResult:
        """Persist refreshed tokens with compare-and-swap protection.

        Args:
            gateway_id: Gateway identifier.
            app_user_email: Authenticated caller's email.
            snapshot: Pre-refresh database snapshot dictionary.
            attempted_refresh_token: Plain-text refresh token sent to the IdP.
            new_access_token: Plain-text new access token.
            encrypted_access: Encrypted access token to persist.
            encrypted_refresh: Encrypted refresh token to persist.
            expires_in: Provider-supplied TTL in seconds, or None.
            rotated: Whether the IdP rotated the refresh token.

        Returns:
            Tuple of ``(access_token, outcome, error)``.
        """
        attempted_encrypted_refresh = snapshot["attempted_encrypted_refresh"]
        with fresh_db_session() as write_db:
            fresh_record = (
                write_db.execute(
                    select(OAuthToken)
                    .where(OAuthToken.gateway_id == gateway_id, OAuthToken.app_user_email == app_user_email)
                    .with_for_update()
                    .execution_options(populate_existing=True)
                ).scalar_one_or_none()
            )
            if fresh_record is None:
                logger.warning(
                    "Skipping token write after refresh for gateway %s, user %s: token row was deleted concurrently",
                    SecurityValidator.sanitize_log_message(gateway_id),
                    SecurityValidator.sanitize_log_message(app_user_email),
                )
                return (None, None, None)

            if not await self._is_same_refresh_token(fresh_record.refresh_token, attempted_encrypted_refresh, attempted_refresh_token):
                logger.warning(
                    "Skipping token overwrite after refresh for gateway %s, user %s: refresh_token was updated concurrently",
                    SecurityValidator.sanitize_log_message(gateway_id),
                    SecurityValidator.sanitize_log_message(app_user_email),
                )
                if not self._is_token_expired(fresh_record, 0):
                    return (await self._decrypt_access_token(fresh_record), None, None)
                return (None, None, None)

            now = datetime.now(timezone.utc)
            effective_ttl = expires_in
            if expires_in is not None:
                fresh_record.expires_at = now + timedelta(seconds=expires_in)
            else:
                preserved_ttl = compute_prior_ttl(fresh_record.expires_at or snapshot["prior_expires_at"], fresh_record.updated_at or snapshot["prior_updated_at"], gateway_id)
                if preserved_ttl is not None:
                    fresh_record.expires_at = now + timedelta(seconds=preserved_ttl)
                    effective_ttl = preserved_ttl
                else:
                    logger.info(
                        "No expires_in on refresh response for gateway %s; no prior TTL to preserve",
                        SecurityValidator.sanitize_log_message(gateway_id),
                    )
                    fresh_record.expires_at = None

            fresh_record.access_token = encrypted_access
            fresh_record.refresh_token = encrypted_refresh
            fresh_record.updated_at = now
            write_db.commit()

        logger.info(
            "Successfully refreshed token for gateway %s, user %s (expires_in=%s, effective_ttl=%s, refresh_token_rotated=%s)",
            SecurityValidator.sanitize_log_message(gateway_id),
            SecurityValidator.sanitize_log_message(app_user_email),
            expires_in,
            effective_ttl,
            rotated,
        )
        return (new_access_token, None, None)

    async def _handle_detached_invalid_grant(
        self,
        gateway_id: str,
        app_user_email: str,
        error: OAuthInvalidGrantError,
        attempted_encrypted_refresh: str | None,
        attempted_refresh_token: str | None,
    ) -> _RefreshResult:
        """Delete a permanently invalid token unless concurrently rotated.

        Args:
            gateway_id: Gateway identifier.
            app_user_email: Authenticated caller's email.
            error: Invalid grant error returned by the IdP.
            attempted_encrypted_refresh: Encrypted refresh token used in the request.
            attempted_refresh_token: Plain-text refresh token used in the request.

        Returns:
            Tuple of ``(access_token_or_none, outcome, error)``.
        """
        error_code = getattr(error, "provider_error_code", None) or getattr(error, "error_code", "invalid_grant")
        http_status = getattr(error, "status_code", None)
        with fresh_db_session() as write_db:
            fresh_record = (
                write_db.execute(
                    select(OAuthToken)
                    .where(OAuthToken.gateway_id == gateway_id, OAuthToken.app_user_email == app_user_email)
                    .with_for_update()
                    .execution_options(populate_existing=True)
                ).scalar_one_or_none()
            )
            if fresh_record is None:
                logger.warning(
                    "Refresh token returned invalid_grant for gateway %s, user %s (error_code=%s, http_status=%s), but stored row is already absent",
                    SecurityValidator.sanitize_log_message(gateway_id),
                    SecurityValidator.sanitize_log_message(app_user_email),
                    error_code,
                    http_status,
                )
                return (None, "invalid_grant_deleted", error)

            stored_refresh = getattr(fresh_record, "refresh_token", None)
            if isinstance(stored_refresh, str) and attempted_encrypted_refresh is not None:
                if not await self._is_same_refresh_token(stored_refresh, attempted_encrypted_refresh, attempted_refresh_token):
                    logger.warning(
                        "Skipping token deletion after invalid_grant for gateway %s, user %s (error_code=%s, http_status=%s): refresh_token was updated by a concurrent refresh",
                        SecurityValidator.sanitize_log_message(gateway_id),
                        SecurityValidator.sanitize_log_message(app_user_email),
                        error_code,
                        http_status,
                    )
                    if not self._is_token_expired(fresh_record, 0):
                        return (await self._decrypt_access_token(fresh_record), None, None)
                    return (None, None, error)

            logger.warning(
                "Refresh token is permanently invalid for gateway %s, user %s (error_code=%s, http_status=%s). Deleting token to force re-authorization.",
                SecurityValidator.sanitize_log_message(gateway_id),
                SecurityValidator.sanitize_log_message(app_user_email),
                error_code,
                http_status,
            )
            try:
                write_db.delete(fresh_record)
                write_db.commit()
            except StaleDataError:
                write_db.rollback()
                logger.warning(
                    "Token row already removed concurrently during invalid_grant cleanup for gateway %s, user %s",
                    SecurityValidator.sanitize_log_message(gateway_id),
                    SecurityValidator.sanitize_log_message(app_user_email),
                )
            return (None, "invalid_grant_deleted", error)

    async def _run_detached_refresh(self, gateway_id: str, app_user_email: str, threshold_seconds: int) -> _RefreshResult:
        """Execute an OAuth refresh without holding a DB session during HTTP I/O.

        Uses short-lived ``fresh_db_session()`` blocks for the initial read and the
        final compare-and-swap write so caller cancellation or timeout cannot close
        the underlying session or drop a rotated refresh token.

        Args:
            gateway_id: Gateway identifier.
            app_user_email: Authenticated caller's email.
            threshold_seconds: Proactive refresh threshold in seconds.

        Returns:
            Tuple of ``(new_access_token, outcome, error)``.
        """
        attempted_encrypted_refresh: str | None = None
        attempted_refresh_token: str | None = None
        try:
            state, payload = self._load_detached_refresh_snapshot(gateway_id, app_user_email, threshold_seconds)
            if state == "early":
                return payload  # type: ignore[return-value]
            if state == "fresh":
                encrypted_access = payload["encrypted_access"]  # type: ignore[index]
                plain_access = await self.encryption.decrypt_secret_async(encrypted_access) if self.encryption else encrypted_access
                return (plain_access, None, None)

            snapshot: dict = payload  # type: ignore[assignment]
            attempted_encrypted_refresh = snapshot["attempted_encrypted_refresh"]
            refresh_token, oauth_config = await self._decrypt_refresh_inputs(gateway_id, attempted_encrypted_refresh, snapshot["oauth_config"])
            attempted_refresh_token = refresh_token
            apply_omit_resource_and_normalize(oauth_config, snapshot["gateway_url"], gateway_id)

            oauth_manager = self._build_oauth_manager()
            logger.info(
                "Attempting to refresh token for gateway %s, user %s",
                SecurityValidator.sanitize_log_message(gateway_id),
                SecurityValidator.sanitize_log_message(app_user_email),
            )
            token_response = await oauth_manager.refresh_token(
                refresh_token,
                oauth_config,
                ca_certificate=snapshot["ca_certificate"],
                client_cert=snapshot["client_cert"],
                client_key=snapshot["client_key"],
            )

            new_access_token = token_response["access_token"]
            rotated = "refresh_token" in token_response and bool(token_response.get("refresh_token")) and token_response.get("refresh_token") != refresh_token
            new_refresh_token = token_response.get("refresh_token") or refresh_token
            expires_in = parse_expires_in(token_response)

            encrypted_access = new_access_token
            encrypted_refresh = new_refresh_token
            if self.encryption:
                encrypted_access = await self.encryption.encrypt_secret_async(new_access_token)
                encrypted_refresh = await self.encryption.encrypt_secret_async(new_refresh_token)

            return await self._persist_detached_refresh_success(
                gateway_id=gateway_id,
                app_user_email=app_user_email,
                snapshot=snapshot,
                attempted_refresh_token=refresh_token,
                new_access_token=new_access_token,
                encrypted_access=encrypted_access,
                encrypted_refresh=encrypted_refresh,
                expires_in=expires_in,
                rotated=rotated,
            )
        except OAuthInvalidGrantError as exc:
            return await self._handle_detached_invalid_grant(gateway_id, app_user_email, exc, attempted_encrypted_refresh, attempted_refresh_token)
        except OAuthError as exc:
            error_code = getattr(exc, "provider_error_code", None) or getattr(exc, "error_code", "oauth_error")
            http_status = getattr(exc, "status_code", None)
            logger.error(
                "Token refresh failed for gateway %s, user %s (error_code=%s, http_status=%s, error_type=%s). Preserving token for retry.",
                SecurityValidator.sanitize_log_message(gateway_id),
                SecurityValidator.sanitize_log_message(app_user_email),
                error_code,
                http_status,
                type(exc).__name__,
            )
            return (None, None, exc)
        except Exception as exc:
            http_status = getattr(getattr(exc, "response", None), "status_code", None)
            logger.error(
                "Unexpected error refreshing token for gateway %s, user %s (http_status=%s, error_type=%s). Preserving token for retry.",
                SecurityValidator.sanitize_log_message(gateway_id),
                SecurityValidator.sanitize_log_message(app_user_email),
                http_status,
                type(exc).__name__,
            )
            return (None, None, exc)

    async def get_user_learned_audience(
        self,
        gateway_id: str,
        team_id: str,  # ← Phase 1: Accepted but NOT used (no DB column yet)
        app_user_email: str,
    ) -> tuple[str | None, str | None]:
        """Return the per-user learned JWT audience and issuer for a gateway-user pair.

        Used by token_validation_service.validate_oauth_token_claims to authoritatively
        validate a user's token audience against the value learned from their own prior
        OAuth callback, rather than a globally-shared gateway.oauth_config value.

        Phase 1: team_id parameter is IGNORED. Query uses (gateway_id, app_user_email).

        Args:
            gateway_id: ID of the gateway
            team_id: Team identifier (IGNORED in Phase 1 - no DB column yet)
            app_user_email: ContextForge user email

        Returns:
            Tuple of (learned_aud, learned_iss). Either element may be None if
            no token record exists or if the fields were never populated.
        """
        try:
            token_record = self.db.execute(
                select(OAuthToken.learned_aud, OAuthToken.learned_iss).where(
                    OAuthToken.gateway_id == gateway_id,
                    OAuthToken.app_user_email == app_user_email,
                )
            ).one_or_none()
            if token_record is None:
                return (None, None)
            return (token_record.learned_aud, token_record.learned_iss)
        except Exception as e:
            logger.debug(
                "Failed to retrieve learned audience for gateway %s: %s",
                SecurityValidator.sanitize_log_message(gateway_id),
                e,
            )
            return (None, None)

    def _is_token_expired(self, token_record: OAuthToken, threshold_seconds: int = 300) -> bool:
        """Check if token is expired or near expiration.

        Tokens with expires_at IS NULL are returned as non-expired.

        Args:
            token_record: OAuth token record to check
            threshold_seconds: Seconds before expiry to consider token expired

        Returns:
            True if token is expired or near expiration
        """
        if not token_record.expires_at:
            return False  # No provider-supplied lifetime
        expires_at = token_record.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) + timedelta(seconds=threshold_seconds) >= expires_at
