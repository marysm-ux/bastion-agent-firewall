import threading
import time
from collections import Counter, OrderedDict, deque
from dataclasses import asdict, dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after_sec: float


@dataclass(frozen=True)
class AuditEvent:
    timestamp_epoch: float
    endpoint: str
    session_id: str
    decision: str
    risk_level: str
    reason: str
    latency_ms: float
    tool_name: Optional[str] = None


class TokenBucketRateLimiter:
    """
    Thread-safe Token Bucket rate limiter with bounded LRU client tracking.
    Supports short bursts of tool-call evaluations while preventing memory exhaustion
    under spoofed-IP traffic floods.
    """

    def __init__(
        self,
        capacity: int = 30,
        refill_rate_per_sec: float = 2.0,
        max_clients: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity <= 0 or refill_rate_per_sec <= 0 or max_clients <= 0:
            raise ValueError("capacity, refill_rate_per_sec, and max_clients must be positive.")
        self.capacity = capacity
        self.refill_rate_per_sec = float(refill_rate_per_sec)
        self.max_clients = max_clients
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: "OrderedDict[str, Tuple[float, float]]" = OrderedDict()

    def allow(self, client_key: str, cost: float = 1.0) -> RateLimitResult:
        with self._lock:
            now = self._clock()
            entry = self._buckets.get(client_key)
            if entry is None:
                tokens = float(self.capacity)
            else:
                prev_tokens, prev_ts = entry
                elapsed = max(0.0, now - prev_ts)
                tokens = min(float(self.capacity), prev_tokens + elapsed * self.refill_rate_per_sec)
                self._buckets.move_to_end(client_key)

            if tokens >= cost:
                tokens -= cost
                self._buckets[client_key] = (tokens, now)
                if len(self._buckets) > self.max_clients:
                    self._buckets.popitem(last=False)
                return RateLimitResult(
                    allowed=True,
                    limit=self.capacity,
                    remaining=int(tokens),
                    retry_after_sec=0.0,
                )

            self._buckets[client_key] = (tokens, now)
            if len(self._buckets) > self.max_clients:
                self._buckets.popitem(last=False)
            retry_after = (cost - tokens) / self.refill_rate_per_sec
            return RateLimitResult(
                allowed=False,
                limit=self.capacity,
                remaining=0,
                retry_after_sec=round(retry_after, 3),
            )

    def tracked_clients(self) -> int:
        with self._lock:
            return len(self._buckets)


class AuditLogRingBuffer:
    """
    Thread-safe fixed-capacity audit log and metrics tracker for Bastion Gateway.
    Bounds memory to `max_events` recent security decisions while keeping exact totals.
    """

    def __init__(self, max_events: int = 500) -> None:
        if max_events <= 0:
            raise ValueError("max_events must be positive.")
        self.max_events = max_events
        self._lock = threading.Lock()
        self._events: Deque[AuditEvent] = deque(maxlen=max_events)
        self._total_requests: int = 0
        self._rate_limited_requests: int = 0
        self._server_errors: int = 0
        self._decision_counts: Counter[str] = Counter()
        self._endpoint_counts: Counter[str] = Counter()
        self._latency_sum_ms: float = 0.0

    def record_http_request(
        self,
        endpoint: str,
        latency_ms: float,
        rate_limited: bool = False,
        is_error: bool = False,
    ) -> None:
        with self._lock:
            self._total_requests += 1
            self._endpoint_counts[endpoint] += 1
            self._latency_sum_ms += latency_ms
            if rate_limited:
                self._rate_limited_requests += 1
            if is_error:
                self._server_errors += 1

    def record_security_event(
        self,
        endpoint: str,
        session_id: str,
        decision: str,
        risk_level: str,
        reason: str,
        latency_ms: float,
        tool_name: Optional[str] = None,
    ) -> None:
        event = AuditEvent(
            timestamp_epoch=round(time.time(), 3),
            endpoint=endpoint,
            session_id=session_id,
            decision=decision,
            risk_level=risk_level,
            reason=reason,
            latency_ms=round(latency_ms, 3),
            tool_name=tool_name,
        )
        with self._lock:
            self._events.append(event)
            self._decision_counts[decision] += 1

    def recent_events(
        self,
        limit: int = 50,
        session_id: Optional[str] = None,
        decision: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._events)
        items.reverse()
        if session_id is not None:
            items = [e for e in items if e.session_id == session_id]
        if decision is not None:
            want = decision.upper()
            items = [e for e in items if e.decision.upper() == want]
        return [asdict(e) for e in items[: max(1, min(limit, self.max_events))]]

    def metrics_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            avg_ms = (
                round(self._latency_sum_ms / self._total_requests, 3)
                if self._total_requests > 0
                else 0.0
            )
            return {
                "total_requests": self._total_requests,
                "rate_limited_requests": self._rate_limited_requests,
                "server_errors": self._server_errors,
                "avg_latency_ms": avg_ms,
                "audit_events_retained": len(self._events),
                "audit_ring_capacity": self.max_events,
                "decisions": dict(sorted(self._decision_counts.items())),
                "requests_by_endpoint": dict(sorted(self._endpoint_counts.items())),
            }