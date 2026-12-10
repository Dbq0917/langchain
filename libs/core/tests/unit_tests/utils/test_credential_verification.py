"""Unit tests for the credential verification cache."""

from __future__ import annotations

import asyncio
import sys
import threading

import pytest

from langchain_core.utils.credential_verification import (
    CredentialVerificationCache,
    CredentialVerificationError,
)


class FakeClock:
    """Controllable monotonic clock for TTL tests."""

    def __init__(self) -> None:
        self._now = 1000.0

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


class FlakyVerifier:
    """Verifier stub recording calls and able to raise on demand."""

    def __init__(
        self,
        valid: set[str] | None = None,
        *,
        failing: bool = False,
        delay: float = 0.0,
    ) -> None:
        self.valid = valid if valid is not None else {"good"}
        self.failing = failing
        self.delay = delay
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def __call__(self, credential: str) -> bool:
        with self._lock:
            self.calls.append(credential)
        if self.delay:
            event = threading.Event()
            event.wait(timeout=self.delay)
        if self.failing:
            msg = "verifier down"
            raise RuntimeError(msg)
        return credential in self.valid


def make_cache(
    verifier: FlakyVerifier | None = None,
    **kwargs: object,
) -> tuple[CredentialVerificationCache, FakeClock, FlakyVerifier]:
    clock = FakeClock()
    verifier = verifier or FlakyVerifier()
    cache = CredentialVerificationCache(
        verifier,
        clock=clock,
        **kwargs,  # type: ignore[arg-type]
    )
    return cache, clock, verifier


def test_first_call_misses_then_subsequent_calls_hit() -> None:
    cache, _clock, verifier = make_cache()

    assert cache.verify("good") is True
    assert cache.verify("good") is True
    assert cache.verify("good") is True

    assert verifier.calls == ["good"]
    stats = cache.stats
    assert stats.misses == 1
    assert stats.hits == 2
    assert stats.size == 1


def test_denied_credential_is_never_cached() -> None:
    cache, _clock, verifier = make_cache()

    assert cache.verify("bad") is False
    assert cache.verify("bad") is False

    assert verifier.calls == ["bad", "bad"]
    assert cache.stats.size == 0
    assert cache.stats.hits == 0


def test_denial_then_acceptance_is_trusted_without_stale_state() -> None:
    verifier = FlakyVerifier(valid=set())
    cache, _clock, _ = make_cache(verifier)

    assert cache.verify("rotated") is False
    verifier.valid.add("rotated")
    assert cache.verify("rotated") is True

    assert verifier.calls == ["rotated", "rotated"]
    assert cache.stats.size == 1


def test_credential_rotation_never_falsely_denied() -> None:
    verifier = FlakyVerifier(valid={"v1"})
    cache, _clock, _ = make_cache(verifier)

    assert cache.verify("v1") is True
    assert cache.verify("v1") is True

    # Ops rotates to a brand-new credential: cache miss by construction.
    verifier.valid = {"v2"}
    assert cache.verify("v2") is True
    assert cache.verify("v2") is True

    # While the old entry is still fresh it keeps authorizing, matching a
    # rotation grace window. Once revoked out-of-band, invalidation forces an
    # authoritative re-check that denies it.
    assert cache.invalidate("v1") is True
    assert cache.verify("v1") is False
    assert verifier.calls.count("v1") == 2
    assert verifier.calls.count("v2") == 1


def test_expired_entry_is_reverified() -> None:
    cache, clock, verifier = make_cache(ttl_seconds=10.0)

    assert cache.verify("good") is True
    clock.advance(9.9)
    assert cache.verify("good") is True
    assert verifier.calls == ["good"]

    clock.advance(0.2)
    assert cache.verify("good") is True
    assert verifier.calls == ["good", "good"]
    assert cache.stats.size == 1


def test_expired_entry_does_not_mask_rotated_revocation() -> None:
    verifier = FlakyVerifier(valid={"v1"})
    cache, clock, _ = make_cache(verifier, ttl_seconds=10.0)

    assert cache.verify("v1") is True
    verifier.valid = {"v2"}
    clock.advance(10.1)

    assert cache.verify("v1") is False


def test_scope_isolates_credentials() -> None:
    verifier = FlakyVerifier(valid={"token"})
    cache, _clock, _ = make_cache(verifier)

    assert cache.verify("token", scope="tenant-a") is True
    assert cache.verify("token", scope="tenant-b") is True

    assert verifier.calls == ["token", "token"]
    assert cache.stats.size == 2
    cache.invalidate("token", scope="tenant-a")
    assert cache.verify("token", scope="tenant-a") is True
    assert verifier.calls.count("token") == 3
    assert cache.verify("token", scope="tenant-b") is True
    assert verifier.calls.count("token") == 3


def test_lru_eviction_enforces_max_entries() -> None:
    verifier = FlakyVerifier(valid={f"key-{i}" for i in range(5)})
    cache, _clock, _ = make_cache(verifier, max_entries=3)

    for i in range(3):
        assert cache.verify(f"key-{i}") is True

    # Touch key-0 so key-1 becomes the least recently used entry.
    assert cache.verify("key-0") is True
    assert cache.verify("key-3") is True

    assert cache.stats.size == 3
    assert cache.stats.evictions == 1
    assert cache.verify("key-1") is True
    assert verifier.calls.count("key-1") == 2
    # Re-caching key-1 evicts key-2, while key-0 was recently used and survives.
    assert cache.verify("key-0") is True
    assert verifier.calls.count("key-0") == 1


def test_clear_removes_all_entries() -> None:
    cache, _clock, verifier = make_cache()

    cache.verify("good")
    cache.clear()
    assert cache.stats.size == 0
    cache.verify("good")
    assert len(verifier.calls) == 2


def test_verifier_failure_fails_open_by_default() -> None:
    verifier = FlakyVerifier(failing=True)
    cache, _clock, _ = make_cache(verifier)

    assert cache.verify("anything") is True
    assert cache.stats.fail_opens == 1
    # Failures are not cached, so the next call retries the verifier.
    assert cache.verify("anything") is True
    assert cache.stats.fail_opens == 2
    assert cache.stats.size == 0


def test_verifier_failure_raises_when_fail_open_disabled() -> None:
    verifier = FlakyVerifier(failing=True)
    cache, _clock, _ = make_cache(verifier, fail_open=False)

    with pytest.raises(CredentialVerificationError):
        cache.verify("anything")
    assert cache.stats.size == 0


def test_concurrent_sync_misses_coalesce_to_single_verifier_call() -> None:
    verifier = FlakyVerifier(delay=0.1)
    cache, _clock, _ = make_cache(verifier)

    results: list[bool] = []

    def worker() -> None:
        results.append(cache.verify("good"))

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert results == [True] * 20
    assert verifier.calls == ["good"]
    stats = cache.stats
    assert stats.misses == 1
    assert stats.coalesced == 19


def test_concurrent_failures_all_fail_open_and_none_cached() -> None:
    verifier = FlakyVerifier(failing=True, delay=0.05)
    cache, _clock, _ = make_cache(verifier)

    results: list[bool] = []

    def worker() -> None:
        results.append(cache.verify("good"))

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert results == [True] * 10
    assert verifier.calls == ["good"]
    assert cache.stats.fail_opens == 10
    assert cache.stats.size == 0


def test_invalid_constructor_arguments() -> None:
    with pytest.raises(ValueError, match="ttl_seconds"):
        CredentialVerificationCache(lambda _c: True, ttl_seconds=0)
    with pytest.raises(ValueError, match="max_entries"):
        CredentialVerificationCache(lambda _c: True, max_entries=0)


def test_verify_without_sync_verifier_raises() -> None:
    cache = CredentialVerificationCache()
    with pytest.raises(ValueError, match="sync verifier"):
        cache.verify("good")


async def test_async_hit_miss_and_denial() -> None:
    calls: list[str] = []

    async def verifier(credential: str) -> bool:
        calls.append(credential)
        return credential == "good"

    cache = CredentialVerificationCache(async_verifier=verifier)

    assert await cache.averify("good") is True
    assert await cache.averify("good") is True
    assert await cache.averify("bad") is False

    assert calls == ["good", "bad"]
    assert cache.stats.size == 1


async def test_async_rotation_never_falsely_denied() -> None:
    valid = {"v1"}

    async def verifier(credential: str) -> bool:
        return credential in valid

    cache = CredentialVerificationCache(async_verifier=verifier)

    assert await cache.averify("v1") is True
    valid.clear()
    valid.add("v2")
    assert await cache.averify("v2") is True
    assert cache.invalidate("v1") is True
    assert await cache.averify("v1") is False


async def test_async_concurrent_misses_coalesce() -> None:
    started = asyncio.Event()
    total_calls = 0

    async def verifier(_credential: str) -> bool:
        nonlocal total_calls
        total_calls += 1
        started.set()
        await asyncio.sleep(0.05)
        return True

    cache = CredentialVerificationCache(async_verifier=verifier)

    results = await asyncio.gather(*[cache.averify("good") for _ in range(15)])

    assert results == [True] * 15
    assert total_calls == 1
    assert cache.stats.coalesced == 14


async def test_async_verifier_failure_fails_open() -> None:
    async def failing_verifier(_credential: str) -> bool:
        msg = "down"
        raise RuntimeError(msg)

    cache = CredentialVerificationCache(async_verifier=failing_verifier)
    assert await cache.averify("good") is True
    assert cache.stats.fail_opens == 1
    assert cache.stats.size == 0


async def test_averify_without_async_verifier_raises() -> None:
    cache = CredentialVerificationCache()
    with pytest.raises(ValueError, match="async verifier"):
        await cache.averify("good")


def test_memory_budget_at_100k_entries() -> None:
    verifier = FlakyVerifier(valid={f"credential-{i}" for i in range(100_000)})
    cache = CredentialVerificationCache(
        verifier,
        max_entries=100_000,  # type: ignore[arg-type]
    )

    baseline = sys.getsizeof(cache)
    for i in range(100_000):
        cache.verify(f"credential-{i}")

    assert cache.stats.size == 100_000

    # Measure only structures owned by the cache, not the verifier's set.
    entry_bytes = sum(sys.getsizeof(entry) for entry in cache._entries.values())
    key_bytes = sum(sys.getsizeof(key) for key in cache._entries)
    table_bytes = sys.getsizeof(cache._entries)
    total = baseline + entry_bytes + key_bytes + table_bytes

    assert total < 200 * 1024 * 1024
