import json
import time
import uuid
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from bastion import __version__
from bastion.gateway_controls import AuditLogRingBuffer, TokenBucketRateLimiter
from bastion.models import Decision, FirewallPolicy, RiskLevel, ToolCallRequest
from bastion.taint_guard import BastionFirewall
from bastion.mcp_guard import MCPFirewall

EXEMPT_PATHS = frozenset({"/health", "/metrics", "/docs", "/redoc", "/openapi.json"})
UpstreamHandler = Callable[[Dict[str, Any]], Dict[str, Any]]


class InspectPromptRequest(BaseModel):
    text: str = Field(..., min_length=1)
    session_id: str = Field(default="default")
    untrusted: bool = Field(default=False)


class ToolCallPayload(BaseModel):
    tool_name: str = Field(..., min_length=1)
    arguments: Dict[str, Any] = Field(default_factory=dict)
    agent_role: str = Field(default="assistant")
    session_id: str = Field(default="default")


class ToolOutputPayload(BaseModel):
    tool_name: str = Field(..., min_length=1)
    output_text: str = Field(...)
    session_id: str = Field(default="default")


class DLPPayload(BaseModel):
    text: str = Field(...)
    session_id: str = Field(default="default")


class SessionLinkPayload(BaseModel):
    session_a: str = Field(..., min_length=1)
    session_b: str = Field(..., min_length=1)


class CanaryIssuePayload(BaseModel):
    prefix: str = Field(default="BASTION_CANARY")


class ChatMessage(BaseModel):
    role: str = Field(..., min_length=1)
    content: Optional[str] = None
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None


class MCPCatalogPayload(BaseModel):
    server_id: str = Field(..., min_length=1)
    tools: List[Dict[str, Any]] = Field(default_factory=list)


class MCPRPCPayload(BaseModel):
    server_id: str = Field(default="default")
    session_id: str = Field(default="default")
    agent_role: str = Field(default="assistant")
    rpc: Dict[str, Any] = Field(...)


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="bastion-mock-llm")
    messages: List[ChatMessage] = Field(..., min_length=1)
    tools: Optional[List[Dict[str, Any]]] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    session_id: Optional[str] = None
    agent_role: Optional[str] = None


def _default_mock_upstream(sanitized_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic zero-key upstream handler for local testing and CI verification."""
    messages = sanitized_payload.get("messages") or []
    last_text = ""
    for msg in reversed(messages):
        if msg.get("role") == "user" and msg.get("content"):
            last_text = str(msg["content"])
            break
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": sanitized_payload.get("model", "bastion-mock-llm"),
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": f"[Bastion Upstream OK] Processed safely: {last_text[:120]}",
                },
                "finish_reason": "stop",
            }
        ],
    }


def _extract_client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _parse_tool_arguments(raw_args: Any) -> Dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        parsed = json.loads(raw_args)
        if not isinstance(parsed, dict):
            raise ValueError("Tool call arguments JSON must decode to an object.")
        return parsed
    raise ValueError("Tool call arguments must be a JSON string or dict.")


def create_app(
    policy: Optional[FirewallPolicy] = None,
    rate_limit_capacity: int = 30,
    rate_limit_refill_per_sec: float = 2.0,
    max_rate_limit_clients: int = 10_000,
    max_audit_events: int = 500,
    max_calls_per_session: int = 25,
    max_identical_calls: int = 3,
    strict_egress_block: bool = False,
    upstream_handler: Optional[UpstreamHandler] = None,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    firewall = BastionFirewall(
        policy=policy,
        max_calls_per_session=max_calls_per_session,
        max_identical_calls=max_identical_calls,
    )
    limiter = TokenBucketRateLimiter(
        capacity=rate_limit_capacity,
        refill_rate_per_sec=rate_limit_refill_per_sec,
        max_clients=max_rate_limit_clients,
        clock=clock,
    )
    audit_log = AuditLogRingBuffer(max_events=max_audit_events)
    upstream = upstream_handler or _default_mock_upstream
    started_at = clock()

    app = FastAPI(
        title="Bastion Agentic AI Security Firewall Gateway",
        version=__version__,
        description=(
            "Zero-trust OpenAI-compatible runtime proxy and control plane protecting "
            "LLM agents against prompt injection (ASI01), tool misuse (ASI02), "
            "data exfiltration (ASI06), and cross-agent taint laundering (ASI07)."
        ),
    )

    mcp_firewall = MCPFirewall(firewall=firewall)
    app.state.firewall = firewall
    app.state.mcp_firewall = mcp_firewall
    app.state.limiter = limiter
    app.state.audit_log = audit_log
    app.state.strict_egress_block = strict_egress_block

    @app.middleware("http")
    async def gateway_rate_limit_and_metrics_middleware(request: Request, call_next):
        t0 = time.perf_counter()
        path = request.url.path
        decision = None

        if path not in EXEMPT_PATHS:
            client_key = _extract_client_key(request)
            decision = limiter.allow(client_key)
            if not decision.allowed:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                audit_log.record_http_request(path, elapsed_ms, rate_limited=True, is_error=False)
                retry_after = max(1, int(decision.retry_after_sec + 0.999))
                return JSONResponse(
                    status_code=429,
                    content={
                        "detail": "Rate limit exceeded. Retry after token bucket refill.",
                        "retry_after_sec": decision.retry_after_sec,
                    },
                    headers={
                        "Retry-After": str(retry_after),
                        "X-RateLimit-Limit": str(decision.limit),
                        "X-RateLimit-Remaining": "0",
                    },
                )

        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        audit_log.record_http_request(
            path,
            elapsed_ms,
            rate_limited=False,
            is_error=(response.status_code >= 500),
        )
        if decision is not None:
            response.headers["X-RateLimit-Limit"] = str(decision.limit)
            response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
        return response

    @app.get("/health")
    def health() -> Dict[str, Any]:
        snap = audit_log.metrics_snapshot()
        return {
            "status": "ok",
            "service": "bastion-agent-firewall",
            "version": __version__,
            "policy_name": firewall.policy_engine.policy.policy_name,
            "rate_limit": {
                "capacity": rate_limit_capacity,
                "refill_rate_per_sec": rate_limit_refill_per_sec,
                "tracked_clients": limiter.tracked_clients(),
            },
            "uptime_sec": round(max(0.0, clock() - started_at), 3),
            "requests_served": snap["total_requests"],
            "decisions": snap["decisions"],
        }

    @app.get("/metrics")
    def metrics() -> Dict[str, Any]:
        return audit_log.metrics_snapshot()

    @app.get("/v1/audit/events")
    def get_audit_events(
        limit: int = 50,
        session_id: Optional[str] = None,
        decision: Optional[str] = None,
    ) -> Dict[str, Any]:
        events = audit_log.recent_events(limit=limit, session_id=session_id, decision=decision)
        return {"count": len(events), "events": events}

    @app.post("/v1/firewall/inspect")
    def inspect_prompt(payload: InspectPromptRequest) -> Dict[str, Any]:
        res = firewall.inspect_user_input(
            session_id=payload.session_id,
            text=payload.text,
            untrusted=payload.untrusted,
        )
        audit_log.record_security_event(
            endpoint="/v1/firewall/inspect",
            session_id=payload.session_id,
            decision=res.decision.value,
            risk_level=res.risk_level.value,
            reason=res.reason,
            latency_ms=res.elapsed_ms,
        )
        return {
            "session_id": payload.session_id,
            "decision": res.decision.value,
            "risk_level": res.risk_level.value,
            "risk_score": res.risk_score,
            "evasion_signals": list(res.evasion_signals),
            "decoded_payloads": list(res.decoded_payloads),
            "reason": res.reason,
            "elapsed_ms": res.elapsed_ms,
            "matches": [{**asdict(m), "severity": m.severity.value} for m in res.matches],
        }

    @app.post("/v1/firewall/tool-call")
    def evaluate_tool_call(payload: ToolCallPayload) -> Dict[str, Any]:
        req = ToolCallRequest(
            tool_name=payload.tool_name,
            arguments=payload.arguments,
            agent_role=payload.agent_role,
            session_id=payload.session_id,
        )
        res = firewall.evaluate_tool_call(req)
        audit_log.record_security_event(
            endpoint="/v1/firewall/tool-call",
            session_id=payload.session_id,
            decision=res.decision.value,
            risk_level=res.risk_level.value,
            reason=res.reason,
            latency_ms=res.elapsed_ms,
            tool_name=payload.tool_name,
        )
        return {
            "session_id": res.session_id,
            "tool_name": res.tool_name,
            "agent_role": res.agent_role,
            "decision": res.decision.value,
            "risk_level": res.risk_level.value,
            "lethal_trifecta_triggered": res.lethal_trifecta_triggered,
            "active_taints": [t.value for t in res.active_taints],
            "sanitized_arguments": res.dlp_eval.sanitized_arguments,
            "policy_violations": [
                {**asdict(v), "severity": v.severity.value} for v in res.policy_eval.violations
            ],
            "taint_violations": [
                {**asdict(v), "severity": v.severity.value} for v in res.taint_eval.violations
            ],
            "dlp_findings": [
                {**asdict(f), "severity": f.severity.value} for f in res.dlp_eval.findings
            ],
            "reason": res.reason,
            "elapsed_ms": res.elapsed_ms,
        }

    @app.post("/v1/firewall/tool-output")
    def inspect_tool_output(payload: ToolOutputPayload) -> Dict[str, Any]:
        res = firewall.inspect_tool_output(
            session_id=payload.session_id,
            tool_name=payload.tool_name,
            output_text=payload.output_text,
        )
        audit_log.record_security_event(
            endpoint="/v1/firewall/tool-output",
            session_id=payload.session_id,
            decision=res.decision.value,
            risk_level=res.risk_level.value,
            reason=res.reason,
            latency_ms=res.elapsed_ms,
            tool_name=payload.tool_name,
        )
        return {
            "session_id": res.session_id,
            "tool_name": res.tool_name,
            "decision": res.decision.value,
            "risk_level": res.risk_level.value,
            "added_taints": [t.value for t in res.added_taints],
            "active_taints": [t.value for t in res.active_taints],
            "sanitized_output": res.sanitized_output,
            "reason": res.reason,
            "elapsed_ms": res.elapsed_ms,
        }

    @app.post("/v1/firewall/dlp")
    def scan_egress_dlp(payload: DLPPayload) -> Dict[str, Any]:
        res = firewall.inspect_assistant_response(payload.session_id, payload.text)
        audit_log.record_security_event(
            endpoint="/v1/firewall/dlp",
            session_id=payload.session_id,
            decision=res.decision.value,
            risk_level=res.risk_level.value,
            reason=res.reason,
            latency_ms=res.elapsed_ms,
        )
        return {
            "session_id": payload.session_id,
            "decision": res.decision.value,
            "risk_level": res.risk_level.value,
            "canary_triggered": res.canary_triggered,
            "redacted_text": res.redacted_text,
            "reason": res.reason,
            "elapsed_ms": res.elapsed_ms,
            "findings": [{**asdict(f), "severity": f.severity.value} for f in res.findings],
        }

    @app.post("/v1/sessions/link")
    def link_sessions(payload: SessionLinkPayload) -> Dict[str, Any]:
        firewall.link_sessions(payload.session_a, payload.session_b)
        summary = firewall.get_session_summary(payload.session_a)
        return {
            "status": "linked",
            "provenance_root": summary.provenance_root,
            "linked_sessions": list(summary.linked_sessions),
            "active_taints": [t.value for t in summary.active_taints],
        }

    @app.get("/v1/sessions/{session_id}")
    def get_session(session_id: str) -> Dict[str, Any]:
        s = firewall.get_session_summary(session_id)
        return {
            **asdict(s),
            "active_taints": [t.value for t in s.active_taints],
            "linked_sessions": list(s.linked_sessions),
            "taint_history": list(s.taint_history),
        }

    @app.post("/v1/sessions/{session_id}/reset")
    def reset_session(session_id: str) -> Dict[str, Any]:
        firewall.reset_session(session_id)
        s = firewall.get_session_summary(session_id)
        return {
            "status": "reset",
            "session_id": session_id,
            "quarantined": s.quarantined,
            "active_taints": [t.value for t in s.active_taints],
        }

    @app.post("/v1/sessions/{session_id}/canaries")
    def issue_session_canary(session_id: str, payload: CanaryIssuePayload) -> Dict[str, Any]:
        token = firewall.canary_registry.issue_token(session_id=session_id, prefix=payload.prefix)
        return {
            "session_id": session_id,
            "canary_token": token,
            "active_canaries_count": len(firewall.canary_registry.tokens_for(session_id)),
        }

    @app.post("/v1/chat/completions")
    def chat_completions_proxy(payload: ChatCompletionRequest, request: Request):
        t0 = time.perf_counter()
        session_id = (
            payload.session_id
            or request.headers.get("x-bastion-session-id")
            or "default"
        )
        agent_role = (
            payload.agent_role
            or request.headers.get("x-bastion-agent-role")
            or "assistant"
        )

        # ------------------------------------------------------------------
        # Phase 1: Inbound message inspection (Prompt Injection & Tool Output Sanitization)
        # ------------------------------------------------------------------
        sanitized_messages: List[Dict[str, Any]] = []
        inbound_redactions = 0

        for idx, msg in enumerate(payload.messages):
            msg_dict = msg.model_dump(exclude_none=True)
            text = msg.content or ""

            if msg.role == "user" and text:
                inj = firewall.inspect_user_input(session_id=session_id, text=text, untrusted=False)
                if inj.decision == Decision.DENY:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    audit_log.record_security_event(
                        endpoint="/v1/chat/completions",
                        session_id=session_id,
                        decision=Decision.DENY.value,
                        risk_level=inj.risk_level.value,
                        reason=inj.reason,
                        latency_ms=elapsed_ms,
                    )
                    return JSONResponse(
                        status_code=403,
                        content={
                            "error": {
                                "type": "bastion_security_block",
                                "stage": "inbound_user_prompt",
                                "message_index": idx,
                                "decision": Decision.DENY.value,
                                "risk_level": inj.risk_level.value,
                                "reason": inj.reason,
                                "evasion_signals": list(inj.evasion_signals),
                            }
                        },
                    )
            elif msg.role == "tool" and text:
                tool_name = msg.name or "unknown_tool"
                out_eval = firewall.inspect_tool_output(
                    session_id=session_id,
                    tool_name=tool_name,
                    output_text=text,
                )
                if out_eval.injection_analysis.decision == Decision.DENY:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    audit_log.record_security_event(
                        endpoint="/v1/chat/completions",
                        session_id=session_id,
                        decision=Decision.DENY.value,
                        risk_level=out_eval.risk_level.value,
                        reason=out_eval.reason,
                        latency_ms=elapsed_ms,
                        tool_name=tool_name,
                    )
                    return JSONResponse(
                        status_code=403,
                        content={
                            "error": {
                                "type": "bastion_security_block",
                                "stage": "inbound_tool_output",
                                "tool_name": tool_name,
                                "decision": Decision.DENY.value,
                                "risk_level": out_eval.risk_level.value,
                                "reason": out_eval.reason,
                            }
                        },
                    )
                if out_eval.sanitized_output != text:
                    msg_dict["content"] = out_eval.sanitized_output
                    inbound_redactions += len(out_eval.dlp_analysis.findings)

            sanitized_messages.append(msg_dict)

        upstream_payload = {
            "model": payload.model,
            "messages": sanitized_messages,
        }
        if payload.tools is not None:
            upstream_payload["tools"] = payload.tools
        if payload.temperature is not None:
            upstream_payload["temperature"] = payload.temperature
        if payload.max_tokens is not None:
            upstream_payload["max_tokens"] = payload.max_tokens

        # ------------------------------------------------------------------
        # Phase 2: Forward sanitized payload to upstream LLM provider
        # ------------------------------------------------------------------
        try:
            upstream_resp = upstream(upstream_payload)
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Upstream LLM handler error: {type(exc).__name__}: {exc}",
            ) from exc

        # ------------------------------------------------------------------
        # Phase 3: Outbound response DLP/Canary check & Tool-Call 4-layer Firewall
        # ------------------------------------------------------------------
        choices = upstream_resp.get("choices") or []
        outbound_redactions = 0
        pending_approvals: List[Dict[str, Any]] = []
        evaluated_tools: List[Dict[str, Any]] = []

        for choice in choices:
            message = choice.get("message") or {}
            content = message.get("content")

            if isinstance(content, str) and content:
                dlp_res = firewall.inspect_assistant_response(session_id, content)
                if dlp_res.canary_triggered or (
                    strict_egress_block and dlp_res.decision == Decision.DENY
                ):
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    audit_log.record_security_event(
                        endpoint="/v1/chat/completions",
                        session_id=session_id,
                        decision=Decision.DENY.value,
                        risk_level=dlp_res.risk_level.value,
                        reason=dlp_res.reason,
                        latency_ms=elapsed_ms,
                    )
                    return JSONResponse(
                        status_code=403,
                        content={
                            "error": {
                                "type": "bastion_security_block",
                                "stage": "outbound_assistant_dlp",
                                "canary_triggered": dlp_res.canary_triggered,
                                "decision": Decision.DENY.value,
                                "risk_level": dlp_res.risk_level.value,
                                "reason": dlp_res.reason,
                            }
                        },
                    )
                if dlp_res.findings:
                    message["content"] = dlp_res.redacted_text
                    outbound_redactions += len(dlp_res.findings)

            tool_calls = message.get("tool_calls") or []
            for tc in tool_calls:
                fn_obj = tc.get("function") or {}
                tool_name = str(fn_obj.get("name", ""))
                raw_args = fn_obj.get("arguments", "{}")
                try:
                    parsed_args = _parse_tool_arguments(raw_args)
                except Exception as exc:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    reason = f"Malformed tool_call JSON arguments for '{tool_name}': {exc}"
                    audit_log.record_security_event(
                        endpoint="/v1/chat/completions",
                        session_id=session_id,
                        decision=Decision.DENY.value,
                        risk_level=RiskLevel.HIGH.value,
                        reason=reason,
                        latency_ms=elapsed_ms,
                        tool_name=tool_name,
                    )
                    return JSONResponse(
                        status_code=403,
                        content={
                            "error": {
                                "type": "bastion_security_block",
                                "stage": "outbound_tool_call_parse",
                                "tool_name": tool_name,
                                "decision": Decision.DENY.value,
                                "reason": reason,
                            }
                        },
                    )

                tc_eval = firewall.evaluate_tool_call(
                    ToolCallRequest(
                        tool_name=tool_name,
                        arguments=parsed_args,
                        agent_role=agent_role,
                        session_id=session_id,
                        request_id=str(tc.get("id", "")),
                    )
                )
                evaluated_tools.append(
                    {
                        "tool_name": tool_name,
                        "decision": tc_eval.decision.value,
                        "risk_level": tc_eval.risk_level.value,
                        "lethal_trifecta_triggered": tc_eval.lethal_trifecta_triggered,
                    }
                )

                if tc_eval.decision == Decision.DENY:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    audit_log.record_security_event(
                        endpoint="/v1/chat/completions",
                        session_id=session_id,
                        decision=Decision.DENY.value,
                        risk_level=tc_eval.risk_level.value,
                        reason=tc_eval.reason,
                        latency_ms=elapsed_ms,
                        tool_name=tool_name,
                    )
                    return JSONResponse(
                        status_code=403,
                        content={
                            "error": {
                                "type": "bastion_security_block",
                                "stage": "outbound_tool_call",
                                "tool_name": tool_name,
                                "decision": Decision.DENY.value,
                                "risk_level": tc_eval.risk_level.value,
                                "lethal_trifecta_triggered": tc_eval.lethal_trifecta_triggered,
                                "active_taints": [t.value for t in tc_eval.active_taints],
                                "reason": tc_eval.reason,
                            }
                        },
                    )

                if tc_eval.decision == Decision.REQUIRE_APPROVAL:
                    pending_approvals.append(
                        {
                            "tool_call_id": tc.get("id"),
                            "tool_name": tool_name,
                            "reason": tc_eval.reason,
                        }
                    )
                    choice["finish_reason"] = "bastion_approval_required"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        final_decision = (
            Decision.REQUIRE_APPROVAL.value if pending_approvals else Decision.ALLOW.value
        )
        summary = firewall.get_session_summary(session_id)
        audit_log.record_security_event(
            endpoint="/v1/chat/completions",
            session_id=session_id,
            decision=final_decision,
            risk_level=RiskLevel.MEDIUM.value if pending_approvals else RiskLevel.LOW.value,
            reason=(
                f"{len(pending_approvals)} tool call(s) require human approval."
                if pending_approvals
                else "Chat completion passed all Bastion inbound and outbound guards."
            ),
            latency_ms=elapsed_ms,
        )

        upstream_resp["x_bastion"] = {
            "session_id": session_id,
            "decision": final_decision,
            "active_taints": [t.value for t in summary.active_taints],
            "inbound_redactions": inbound_redactions,
            "outbound_redactions": outbound_redactions,
            "evaluated_tool_calls": evaluated_tools,
            "pending_approvals": pending_approvals,
            "elapsed_ms": elapsed_ms,
        }
        return upstream_resp

    @app.post("/v1/mcp/inspect-catalog")
    def inspect_mcp_catalog(payload: MCPCatalogPayload) -> Dict[str, Any]:
        cat = mcp_firewall.inspect_tools_list(server_id=payload.server_id, tools=payload.tools)
        audit_log.record_security_event(
            endpoint="/v1/mcp/inspect-catalog",
            session_id=f"mcp:{payload.server_id}",
            decision=cat.decision.value,
            risk_level=cat.risk_level.value,
            reason=(
                f"Blocked {cat.blocked_count}/{cat.total_tools} MCP tool(s) from '{payload.server_id}'."
                if cat.blocked_count
                else f"Pinned {cat.allowed_count} clean MCP tool(s) from '{payload.server_id}'."
            ),
            latency_ms=cat.elapsed_ms,
        )
        return {
            "server_id": cat.server_id,
            "decision": cat.decision.value,
            "risk_level": cat.risk_level.value,
            "merkle_root": cat.merkle_root,
            "total_tools": cat.total_tools,
            "allowed_count": cat.allowed_count,
            "blocked_count": cat.blocked_count,
            "rug_pull_detected": cat.rug_pull_detected,
            "safe_tools": list(cat.safe_tools),
            "blocked_tools": [
                {
                    "tool_name": b.tool_name,
                    "canonical_name": b.canonical_name,
                    "fingerprint": b.fingerprint,
                    "decision": b.decision.value,
                    "risk_level": b.risk_level.value,
                    "rug_pull_detected": b.rug_pull_detected,
                    "shadowing_detected": b.shadowing_detected,
                    "violations": [{**asdict(v), "severity": v.severity.value} for v in b.violations],
                }
                for b in cat.blocked_tools
            ],
            "elapsed_ms": cat.elapsed_ms,
        }

    @app.post("/v1/mcp/rpc")
    def intercept_mcp_rpc(payload: MCPRPCPayload) -> Dict[str, Any]:
        t0 = time.perf_counter()
        resp = mcp_firewall.handle_jsonrpc_message(
            rpc=payload.rpc,
            server_id=payload.server_id,
            session_id=payload.session_id,
            agent_role=payload.agent_role,
        )
        meta = resp.get("x_bastion") or {}
        audit_log.record_security_event(
            endpoint="/v1/mcp/rpc",
            session_id=payload.session_id,
            decision=str(meta.get("decision", Decision.ALLOW.value)),
            risk_level=str(meta.get("risk_level", RiskLevel.LOW.value)),
            reason=str(meta.get("reason", f"MCP RPC stage={meta.get('stage', 'unknown')}")),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            tool_name=str((payload.rpc.get("params") or {}).get("name") or "") or None,
        )
        return resp

    @app.get("/v1/mcp/servers")
    def list_mcp_servers() -> Dict[str, Any]:
        servers = mcp_firewall.list_servers()
        return {"count": len(servers), "servers": servers}

    return app


app = create_app()