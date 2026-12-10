"""In-memory cache for credential verification decisions.

Credential verification runs before every model invocation. A remote verifier
that takes a few hundred milliseconds per call puts that latency directly on
the request hot path. This module remembers past *allow* decisions keyed by a
hash of the credential so repeated calls resolve locally, in sub-microsecond
lookup time.

The design is driven by two operational requirements:

- **No false denials after credential rotation.** Only allow decisions are
  cached. A rotated credential is a cache miss by construction, and verifier
  failures fail open (configurably) rather than locking holders of valid new
  credentials out. Deny decisions are never remembered, so a verifier that
  recovers is trusted again immediately.
- **Bounded memory and no cache stampede.** The cache is a size-bounded LRU,
  and concurrent misses for the same credential collapse into a single
  verifier call; the other callers wait for the shared result.
"""

from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


class CredentialVerificationError(RuntimeError):
    """Raised when a verifier is unavailable and fail-open behavior is disabled."""


@runtime_checkable
class CredentialVerifier(Protocol):
    """Callable that decides whether a credential is valid.

    Sync verifiers return a truthy value for valid credentials and a falsy
    value for invalid ones. Raising signals an infrastructure failure (the
    verifier could not make a decision), which is distinct from a definitive
    denial and is handled by the fail-open policy.
    """

    def __call__(self, credential: str) -> bool:
        """Verify a credential synchronously."""


@runtime_checkable
class AsyncCredentialVerifier(Protocol):
    """Async counterpart of `CredentialVerifier`."""

    async def __call__(self, credential: str) -> bool:
        """Verify a credential asynchronously."""


@dataclass(frozen=True, slots=True)
class VerificationStats:
    """Snapshot of cache counters for observability.

    Attributes:
        hits: Number of verify calls served from a fresh cached allow entry.
        misses: Number of verify calls that invoked the underlying verifier.
        coalesced: Number of verify calls that waited on another in-flight
            call for the same credential instead of invoking the verifier.
        fail_opens: Number of verifier failures that were treated as allows.
        evictions: Number of entries dropped to enforce the size bound.
        size: Current number of cached entries.
    """

    hits: int
    misses: int
    coalesced: int
    fail_opens: int
    evictions: int
    size: int


@dataclass(slots=True)
class _Entry:
    """A cached allow decision."""

    expires_at: float


@dataclass(slots=True)
class _SyncFlight:
    """Shared state for concurrent sync misses on the same key."""

    event: threading.Event
    allowed: bool = False
    failed: bool = False


@dataclass(slots=True)
class _AsyncFlight:
    """Shared state for concurrent async misses on the same key."""

    event: asyncio.Event
    allowed: bool = False
    failed: bool = False


def _hash_credential(credential: str, scope: str) -> bytes:
    """Return a compact content-addressed key for a credential.

    Raw credentials are never retained: only a 16-byte BLAKE2b digest is kept,
    which bounds per-entry memory and avoids leaving secrets on the heap.

    Args:
        credential: The credential material presented by the caller.
        scope: Namespace separating tenants or credential types so identical
            material in different scopes never shares a decision.

    Returns:
        A 16-byte digest usable directly as a mapping key.
    """
    h = hashlib.blake2b(digest_size=16)
    h.update(scope.encode("utf-8"))
    h.update(b"\x00")
    h.update(credential.encode("utf-8"))
    return h.digest()


class CredentialVerificationCache:
    """Bounded LRU cache of allow decisions with single-flight coalescing.

    Only positive (allow) decisions are cached. Denials and verifier errors
    are never stored, which guarantees that a newly rotated credential cannot
    be rejected based on stale state: its first presentation is a miss that
    goes straight to the verifier.

    The cache is safe for concurrent sync and async use. Sync and async
    callers share the same stored entries but coordinate in-flight calls
    separately so async callers never block an event loop on a lock.

    Args:
        verifier: Underlying sync verification callable. Required for
            `verify`; may be `None` if only `averify` is used.
        async_verifier: Underlying async verification callable. Required for
            `averify`; may be `None` if only `verify` is used.
        ttl_seconds: How long an allow decision remains valid. After expiry
            the entry is treated as a miss and re-verified.
        max_entries: Maximum number of cached credentials. When the bound is
            reached the least recently used entry is evicted.
        fail_open: Verifier failure policy. `True` treats a verifier
            exception as an allow so credential holders are never locked out
            by verifier downtime; `False` raises
            `CredentialVerificationError` instead.
        clock: Injectable monotonic clock, primarily for tests.

    Example:
        ```python
        cache = CredentialVerificationCache(verifier=check_api_key)
        if cache.verify(presented_key):
            await model.ainvoke(...)
        ```
    """

    def __init__(
        self,
        verifier: Callable[[str], bool] | None = None,
        *,
        async_verifier: Callable[[str], Awaitable[bool]] | None = None,
        ttl_seconds: float = 300.0,
        max_entries: int = 200_000,
        fail_open: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Build a verification cache bound to the given verifier(s).

        Args:
            verifier: Underlying sync verification callable. Required for
                `verify`; may be `None` if only `averify` is used.
            async_verifier: Underlying async verification callable. Required
                for `averify`; may be `None` if only `verify` is used.
            ttl_seconds: How long an allow decision remains valid.
            max_entries: Maximum number of cached credentials before LRU
                eviction starts.
            fail_open: Whether verifier exceptions are treated as allows.
            clock: Injectable monotonic clock, primarily for tests.
        """
        if ttl_seconds <= 0:
            msg = "ttl_seconds must be positive"
            raise ValueError(msg)
        if max_entries <= 0:
            msg = "max_entries must be positive"
            raise ValueError(msg)
        self._verifier = verifier
        self._async_verifier = async_verifier
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_entries
        self._fail_open = fail_open
        self._clock = clock

        self._lock = threading.RLock()
        self._entries: OrderedDict[bytes, _Entry] = OrderedDict()
        self._sync_flights: dict[bytes, _SyncFlight] = {}
        self._async_flights: dict[bytes, _AsyncFlight] = {}

        self._hits = 0
        self._misses = 0
        self._coalesced = 0
        self._fail_opens = 0
        self._evictions = 0

    @property
    def stats(self) -> VerificationStats:
        """Return a point-in-time snapshot of cache counters."""
        with self._lock:
            return VerificationStats(
                hits=self._hits,
                misses=self._misses,
                coalesced=self._coalesced,
                fail_opens=self._fail_opens,
                evictions=self._evictions,
                size=len(self._entries),
            )

    def verify(self, credential: str, *, scope: str = "default") -> bool:
        """Verify a credential, serving fresh allow decisions from the cache.

        Args:
            credential: The credential material presented by the caller.
            scope: Optional namespace for multi-tenant or multi-type
                isolation. Credentials with identical material but different
                scopes are verified independently.

        Returns:
            `True` when the credential is allowed, `False` when the verifier
            definitively denies it.

        Raises:
            CredentialVerificationError: If the verifier fails and the cache
                was constructed with `fail_open=False`.
            ValueError: If no sync verifier was configured.
        """
        if self._verifier is None:
            msg = "no sync verifier configured"
            raise ValueError(msg)
        key = _hash_credential(credential, scope)

        cached = self._lookup(key)
        if cached is not None:
            return cached

        flight = self._join_sync_flight(key)
        if flight is not None:
            flight.event.wait()
            with self._lock:
                self._coalesced += 1
            if flight.failed:
                return self._handle_failure()
            return flight.allowed

        try:
            allowed = bool(self._verifier(credential))
        except Exception:
            self._finish_sync_flight(key, allowed=False, failed=True)
            return self._handle_failure()
        self._finish_sync_flight(key, allowed=allowed, failed=False)
        if allowed:
            self._store(key)
        return allowed

    async def averify(self, credential: str, *, scope: str = "default") -> bool:
        """Async variant of `verify`.

        Coalescing uses `asyncio` primitives so concurrent async misses do
        not block the event loop while waiting on the shared verifier call.

        Args:
            credential: The credential material presented by the caller.
            scope: Optional namespace for multi-tenant or multi-type
                isolation.

        Returns:
            `True` when the credential is allowed, `False` when the verifier
            definitively denies it.

        Raises:
            CredentialVerificationError: If the verifier fails and the cache
                was constructed with `fail_open=False`.
            ValueError: If no async verifier was configured.
        """
        if self._async_verifier is None:
            msg = "no async verifier configured"
            raise ValueError(msg)
        key = _hash_credential(credential, scope)

        cached = self._lookup(key)
        if cached is not None:
            return cached

        flight = await self._join_async_flight(key)
        if flight is not None:
            await flight.event.wait()
            with self._lock:
                self._coalesced += 1
            if flight.failed:
                return self._handle_failure()
            return flight.allowed

        try:
            allowed = bool(await self._async_verifier(credential))
        except Exception:
            self._finish_async_flight(key, allowed=False, failed=True)
            return self._handle_failure()
        self._finish_async_flight(key, allowed=allowed, failed=False)
        if allowed:
            self._store(key)
        return allowed

    def invalidate(self, credential: str, *, scope: str = "default") -> bool:
        """Drop the cached allow entry for a credential, if one exists.

        Useful when an out-of-band signal (for example a revocation webhook)
        indicates that a previously valid credential must be re-checked.

        Args:
            credential: The credential material whose entry is removed.
            scope: The scope used when the entry was created.

        Returns:
            `True` if an entry was removed, `False` if there was none.
        """
        key = _hash_credential(credential, scope)
        with self._lock:
            return self._entries.pop(key, None) is not None

    def clear(self) -> None:
        """Remove every cached entry. In-flight verifier calls are unaffected."""
        with self._lock:
            self._entries.clear()

    def _lookup(self, key: bytes) -> bool | None:
        """Return the cached decision for `key`, or `None` on miss/expiry."""
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if entry.expires_at <= now:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return True

    def _store(self, key: bytes) -> None:
        """Insert or refresh an allow entry, enforcing the LRU bound."""
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = _Entry(expires_at=self._clock() + self._ttl_seconds)
            self._misses += 1
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
                self._evictions += 1

    def _join_sync_flight(self, key: bytes) -> _SyncFlight | None:
        """Join an in-flight sync call, or register this caller as leader."""
        with self._lock:
            existing = self._sync_flights.get(key)
            if existing is not None:
                return existing
            flight = _SyncFlight(event=threading.Event())
            self._sync_flights[key] = flight
            return None

    def _finish_sync_flight(self, key: bytes, *, allowed: bool, failed: bool) -> None:
        with self._lock:
            flight = self._sync_flights.pop(key)
            flight.allowed = allowed
            flight.failed = failed
            flight.event.set()

    async def _join_async_flight(self, key: bytes) -> _AsyncFlight | None:
        with self._lock:
            existing = self._async_flights.get(key)
            if existing is not None:
                return existing
            flight = _AsyncFlight(event=asyncio.Event())
            self._async_flights[key] = flight
            return None

    def _finish_async_flight(self, key: bytes, *, allowed: bool, failed: bool) -> None:
        with self._lock:
            flight = self._async_flights.pop(key)
            flight.allowed = allowed
            flight.failed = failed
            flight.event.set()

    def _handle_failure(self) -> bool:
        """Apply the configured policy when the verifier raised."""
        if self._fail_open:
            with self._lock:
                self._fail_opens += 1
            return True
        msg = "credential verifier is unavailable and fail_open is disabled"
        raise CredentialVerificationError(msg)


__all__ = [
    "AsyncCredentialVerifier",
    "CredentialVerificationCache",
    "CredentialVerificationError",
    "CredentialVerifier",
    "VerificationStats",
]
