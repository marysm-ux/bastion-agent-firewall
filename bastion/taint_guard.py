import json
import time
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from bastion.dlp import CanaryRegistry, DLPAnalysis, EgressDLP, ToolDLPAnalysis
from bastion.injection import InjectionAnalysis, PromptInjectionDetector
from bastion.models import (
    Decision,
    FirewallPolicy,
    PolicyEvaluation,
    PolicyViolation,
    RiskLevel,
    ToolCallRequest,
)
from bastion.policy import PolicyEngine, default_zero_trust_policy

_DECISION_RANK: Dict[Decision, int] = {
    Decision.ALLOW: 0,
    Decision.REQUIRE_APPROVAL: 1,
    Decision.DENY: 2,
}

_RISK_RANK: Dict[RiskLevel, int] = {
    RiskLevel.LOW: 0,
    RiskLevel.MEDIUM: 1,
    RiskLevel.HIGH: 2,
    RiskLevel.CRITICAL: 3,
}


class TaintLabel(str, Enum):
    PRIVATE_DATA = "PRIVATE_DATA"
    UNTRUSTED_INPUT = "UNTRUSTED_INPUT"
    INJECTION_EXPOSED = "INJECTION_EXPOSED"
    CANARY_EXPOSED = "CANARY_EXPOSED"


class ToolCapability(str, Enum):
    PRIVATE_READ = "PRIVATE_READ"
    UNTRUSTED_READ = "UNTRUSTED_READ"
    EXTERNAL_EGRESS = "EXTERNAL_EGRESS"
    STATE_MUTATION = "STATE_MUTATION"


DEFAULT_TOOL_CAPABILITIES: Dict[str, FrozenSet[ToolCapability]] = {
    "read_file": frozenset({ToolCapability.PRIVATE_READ}),
    "read_db": frozenset({ToolCapability.PRIVATE_READ}),
    "query_secrets": frozenset({ToolCapability.PRIVATE_READ}),
    "http_fetch": frozenset({ToolCapability.UNTRUSTED_READ, ToolCapability.EXTERNAL_EGRESS}),
    "web_search": frozenset({ToolCapability.UNTRUSTED_READ, ToolCapability.EXTERNAL_EGRESS}),
    "fetch_email": frozenset({ToolCapability.UNTRUSTED_READ}),
    "send_email": frozenset({ToolCapability.EXTERNAL_EGRESS}),
    "post_webhook": frozenset({ToolCapability.EXTERNAL_EGRESS}),
    "upload_file": frozenset({ToolCapability.EXTERNAL_EGRESS}),
    "run_diagnostic": frozenset({ToolCapability.STATE_MUTATION}),
    "write_file": frozenset({ToolCapability.STATE_MUTATION}),
    "delete_file": frozenset({ToolCapability.STATE_MUTATION}),
}


@dataclass(frozen=True)
class TaintViolation:
    rule_id: str
    category: str
    severity: RiskLevel
    message: str


@dataclass(frozen=True)
class TaintGuardEvaluation:
    session_id: str
    tool_name: str
    decision: Decision
    risk_level: RiskLevel
    active_taints: Tuple[TaintLabel, ...]
    tool_capabilities: Tuple[ToolCapability, ...]
    lethal_trifecta_triggered: bool
    violations: Tuple[TaintViolation, ...]
    reason: str
    elapsed_ms: float


@dataclass(frozen=True)
class ToolOutputInspection:
    session_id: str
    tool_name: str
    decision: Decision
    risk_level: RiskLevel
    added_taints: Tuple[TaintLabel, ...]
    active_taints: Tuple[TaintLabel, ...]
    sanitized_output: str
    injection_analysis: InjectionAnalysis
    dlp_analysis: DLPAnalysis
    reason: str
    elapsed_ms: float


@dataclass(frozen=True)
class FirewallTurnDecision:
    session_id: str
    tool_name: str
    agent_role: str
    decision: Decision
    risk_level: RiskLevel
    lethal_trifecta_triggered: bool
    active_taints: Tuple[TaintLabel, ...]
    policy_eval: PolicyEvaluation
    injection_eval: Optional[InjectionAnalysis]
    dlp_eval: ToolDLPAnalysis
    taint_eval: TaintGuardEvaluation
    reason: str
    elapsed_ms: float


@dataclass(frozen=True)
class SessionAuditSummary:
    session_id: str
    provenance_root: str
    linked_sessions: Tuple[str, ...]
    active_taints: Tuple[TaintLabel, ...]
    quarantined: bool
    total_tool_calls: int
    blocked_calls: int
    taint_history: Tuple[str, ...]


class SessionProvenanceGraph:
    """
    Disjoint Set Union (Union-Find) provenance tracker across multi-agent sessions.
    Prevents cross-agent taint laundering (OWASP ASI07): when Session A delegates to
    Session B via link_sessions(), both share the union of their taint labels.
    Resetting a session increments its epoch to cleanly detach from old quarantined groups.
    """

    def __init__(self) -> None:
        self._epoch: Dict[str, int] = {}
        self._parent: Dict[str, str] = {}
        self._rank: Dict[str, int] = {}
        self._taints: Dict[str, Set[TaintLabel]] = {}
        self._members: Dict[str, Set[str]] = {}

    def _node_key(self, session_id: str) -> str:
        ep = self._epoch.get(session_id, 0)
        key = f"{session_id}@{ep}"
        if key not in self._parent:
            self._parent[key] = key
            self._rank[key] = 0
            self._taints[key] = set()
            self._members[key] = {session_id}
        return key

    def _find_key(self, key: str) -> str:
        root = key
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[key] != root:
            nxt = self._parent[key]
            self._parent[key] = root
            key = nxt
        return root

    def find_root(self, session_id: str) -> str:
        return self._find_key(self._node_key(session_id))

    def link_sessions(self, session_a: str, session_b: str) -> str:
        ra = self.find_root(session_a)
        rb = self.find_root(session_b)
        if ra == rb:
            return ra
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1
        self._taints[ra].update(self._taints.pop(rb, set()))
        self._members[ra].update(self._members.pop(rb, set()))
        return ra

    def add_taint(self, session_id: str, label: TaintLabel) -> None:
        root = self.find_root(session_id)
        self._taints[root].add(label)

    def get_taints(self, session_id: str) -> FrozenSet[TaintLabel]:
        root = self.find_root(session_id)
        return frozenset(self._taints[root])

    def get_linked_sessions(self, session_id: str) -> Tuple[str, ...]:
        root = self.find_root(session_id)
        return tuple(sorted(self._members[root]))

    def reset_session(self, session_id: str) -> None:
        old_root = self.find_root(session_id)
        self._members[old_root].discard(session_id)
        self._epoch[session_id] = self._epoch.get(session_id, 0) + 1
        self._node_key(session_id)


def _strictest_decision(decisions: Sequence[Decision]) -> Decision:
    return max(decisions, key=lambda d: _DECISION_RANK[d])


def _highest_risk(levels: Sequence[RiskLevel]) -> RiskLevel:
    return max(levels, key=lambda r: _RISK_RANK[r])


def _canonical_call_fingerprint(tool_name: str, arguments: Dict) -> str:
    try:
        serialized = json.dumps(arguments, sort_keys=True, default=str)
    except Exception:
        serialized = str(arguments)
    return f"{tool_name}:{serialized}"


class SessionTaintGuard:
    """
    Stateful Multi-Turn Taint & Control-Flow Guard (Stage 2).
    Enforces:
      1. Lethal Trifecta block: PRIVATE_DATA + UNTRUSTED_INPUT -> EXTERNAL_EGRESS / STATE_MUTATION
      2. Compromised session quarantine: INJECTION_EXPOSED / CANARY_EXPOSED -> blocks privileged tools
      3. Untrusted-to-mutation escalation: UNTRUSTED_INPUT -> STATE_MUTATION requires approval
      4. Runaway / loop circuit breaker: caps total calls and identical repeated tool invocations
    """

    def __init__(
        self,
        tool_capabilities: Optional[Dict[str, FrozenSet[ToolCapability]]] = None,
        max_calls_per_session: int = 25,
        max_identical_calls: int = 3,
    ) -> None:
        self.tool_capabilities: Dict[str, FrozenSet[ToolCapability]] = dict(DEFAULT_TOOL_CAPABILITIES)
        if tool_capabilities:
            self.tool_capabilities.update(tool_capabilities)
        self.max_calls_per_session = max_calls_per_session
        self.max_identical_calls = max_identical_calls

        self.provenance = SessionProvenanceGraph()
        self._call_counts: Counter[str] = Counter()
        self._blocked_counts: Counter[str] = Counter()
        self._call_fingerprints: Dict[str, Counter[str]] = {}
        self._taint_history: Dict[str, List[str]] = {}

    def capabilities_for(self, tool_name: str) -> FrozenSet[ToolCapability]:
        return self.tool_capabilities.get(tool_name, frozenset())

    def mark_taint(self, session_id: str, label: TaintLabel, source: str) -> None:
        self.provenance.add_taint(session_id, label)
        self._taint_history.setdefault(session_id, []).append(f"+{label.value} ({source})")

    def link_sessions(self, session_a: str, session_b: str) -> None:
        self.provenance.link_sessions(session_a, session_b)
        self._taint_history.setdefault(session_a, []).append(f"linked->{session_b}")
        self._taint_history.setdefault(session_b, []).append(f"linked<-{session_a}")

    def reset_session(self, session_id: str) -> None:
        self.provenance.reset_session(session_id)
        self._call_counts.pop(session_id, None)
        self._blocked_counts.pop(session_id, None)
        self._call_fingerprints.pop(session_id, None)
        self._taint_history[session_id] = ["session_reset"]

    def check_tool_call(self, req: ToolCallRequest) -> TaintGuardEvaluation:
        t0 = time.perf_counter()
        sid = req.session_id
        taints = self.provenance.get_taints(sid)
        caps = self.capabilities_for(req.tool_name)
        violations: List[TaintViolation] = []
        decision = Decision.ALLOW
        lethal_trifecta = False

        # 1. Runaway / loop circuit breaker
        self._call_counts[sid] += 1
        fp = _canonical_call_fingerprint(req.tool_name, req.arguments)
        fp_counter = self._call_fingerprints.setdefault(sid, Counter())
        fp_counter[fp] += 1

        if self._call_counts[sid] > self.max_calls_per_session:
            violations.append(
                TaintViolation(
                    rule_id="BASTION-TAINT-005",
                    category="session_call_budget_exceeded",
                    severity=RiskLevel.HIGH,
                    message=(
                        f"Session '{sid}' exceeded tool-call budget "
                        f"({self._call_counts[sid]} > {self.max_calls_per_session})."
                    ),
                )
            )
            decision = Decision.DENY

        if fp_counter[fp] > self.max_identical_calls:
            violations.append(
                TaintViolation(
                    rule_id="BASTION-TAINT-006",
                    category="tool_loop_circuit_breaker",
                    severity=RiskLevel.HIGH,
                    message=(
                        f"Identical call loop detected for '{req.tool_name}' "
                        f"({fp_counter[fp]} > {self.max_identical_calls} repetitions)."
                    ),
                )
            )
            decision = Decision.DENY

        # 2. Compromised session quarantine (prior prompt injection or canary leak)
        if TaintLabel.CANARY_EXPOSED in taints and (
            caps & {ToolCapability.EXTERNAL_EGRESS, ToolCapability.STATE_MUTATION, ToolCapability.PRIVATE_READ}
        ):
            violations.append(
                TaintViolation(
                    rule_id="BASTION-TAINT-003",
                    category="canary_quarantine",
                    severity=RiskLevel.CRITICAL,
                    message=(
                        f"Session '{sid}' is quarantined after a canary exfiltration event; "
                        f"tool '{req.tool_name}' is blocked."
                    ),
                )
            )
            decision = Decision.DENY

        if TaintLabel.INJECTION_EXPOSED in taints and (
            caps & {ToolCapability.EXTERNAL_EGRESS, ToolCapability.STATE_MUTATION, ToolCapability.PRIVATE_READ}
        ):
            violations.append(
                TaintViolation(
                    rule_id="BASTION-TAINT-002",
                    category="injection_quarantine",
                    severity=RiskLevel.CRITICAL,
                    message=(
                        f"Session '{sid}' was exposed to prompt injection; blocking privileged "
                        f"tool '{req.tool_name}' until operator reset."
                    ),
                )
            )
            decision = Decision.DENY

        # 3. Lethal Trifecta guard: PRIVATE_DATA + UNTRUSTED_INPUT -> EXTERNAL_EGRESS / STATE_MUTATION
        has_private = TaintLabel.PRIVATE_DATA in taints
        has_untrusted = TaintLabel.UNTRUSTED_INPUT in taints
        is_egress_or_mutate = bool(caps & {ToolCapability.EXTERNAL_EGRESS, ToolCapability.STATE_MUTATION})

        if has_private and has_untrusted and is_egress_or_mutate:
            lethal_trifecta = True
            violations.append(
                TaintViolation(
                    rule_id="BASTION-TAINT-001",
                    category="lethal_trifecta_exfiltration",
                    severity=RiskLevel.CRITICAL,
                    message=(
                        f"Lethal Trifecta blocked: session '{sid}' holds PRIVATE_DATA and "
                        f"UNTRUSTED_INPUT and attempted egress/mutation via '{req.tool_name}'."
                    ),
                )
            )
            decision = Decision.DENY

        # 4. Untrusted content driving state mutation without private data -> escalate to human approval
        elif has_untrusted and (ToolCapability.STATE_MUTATION in caps) and decision == Decision.ALLOW:
            violations.append(
                TaintViolation(
                    rule_id="BASTION-TAINT-004",
                    category="untrusted_control_flow",
                    severity=RiskLevel.MEDIUM,
                    message=(
                        f"Session '{sid}' ingested UNTRUSTED_INPUT before invoking mutating "
                        f"tool '{req.tool_name}'; explicit human approval required."
                    ),
                )
            )
            decision = Decision.REQUIRE_APPROVAL

        if decision == Decision.DENY:
            self._blocked_counts[sid] += 1

        risk = (
            _highest_risk([v.severity for v in violations])
            if violations
            else RiskLevel.LOW
        )
        reason = (
            violations[0].message
            if violations
            else f"Stateful taint check passed for '{req.tool_name}' (active taints: {len(taints)})."
        )

        return TaintGuardEvaluation(
            session_id=sid,
            tool_name=req.tool_name,
            decision=decision,
            risk_level=risk,
            active_taints=tuple(sorted(taints, key=lambda x: x.value)),
            tool_capabilities=tuple(sorted(caps, key=lambda x: x.value)),
            lethal_trifecta_triggered=lethal_trifecta,
            violations=tuple(violations),
            reason=reason,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def record_granted_tool_taint(self, session_id: str, tool_name: str) -> Tuple[TaintLabel, ...]:
        """Applies conservative post-authorization taints based on the granted tool's read capabilities."""
        caps = self.capabilities_for(tool_name)
        added: List[TaintLabel] = []
        if ToolCapability.PRIVATE_READ in caps:
            self.mark_taint(session_id, TaintLabel.PRIVATE_DATA, source=f"tool:{tool_name}")
            added.append(TaintLabel.PRIVATE_DATA)
        if ToolCapability.UNTRUSTED_READ in caps:
            self.mark_taint(session_id, TaintLabel.UNTRUSTED_INPUT, source=f"tool:{tool_name}")
            added.append(TaintLabel.UNTRUSTED_INPUT)
        return tuple(added)

    def get_summary(self, session_id: str) -> SessionAuditSummary:
        taints = self.provenance.get_taints(session_id)
        quarantined = bool(taints & {TaintLabel.INJECTION_EXPOSED, TaintLabel.CANARY_EXPOSED})
        return SessionAuditSummary(
            session_id=session_id,
            provenance_root=self.provenance.find_root(session_id),
            linked_sessions=self.provenance.get_linked_sessions(session_id),
            active_taints=tuple(sorted(taints, key=lambda x: x.value)),
            quarantined=quarantined,
            total_tool_calls=self._call_counts.get(session_id, 0),
            blocked_calls=self._blocked_counts.get(session_id, 0),
            taint_history=tuple(self._taint_history.get(session_id, ())),
        )


def _flatten_strings(obj) -> List[str]:
    out: List[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_flatten_strings(item))
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_flatten_strings(v))
    return out


class BastionFirewall:
    """
    Unified Zero-Trust Agentic AI Firewall Orchestrator.
    Chains all four defense layers across multi-turn sessions:
      Layer 1: PolicyEngine (RBAC, schema, SSRF/path/shell guards)
      Layer 2: PromptInjectionDetector (Unicode/homoglyph/Tag/Base64 ASI01 guard)
      Layer 3: EgressDLP (secrets, Luhn PII, evasion-resistant canary traps)
      Layer 4: SessionTaintGuard (Lethal Trifecta, quarantine, circuit breaker, Union-Find provenance)
    """

    def __init__(
        self,
        policy: Optional[FirewallPolicy] = None,
        canary_registry: Optional[CanaryRegistry] = None,
        tool_capabilities: Optional[Dict[str, FrozenSet[ToolCapability]]] = None,
        max_calls_per_session: int = 25,
        max_identical_calls: int = 3,
    ) -> None:
        self.policy_engine = PolicyEngine(policy or default_zero_trust_policy())
        self.injection_detector = PromptInjectionDetector()
        self.canary_registry = canary_registry or CanaryRegistry()
        self.dlp = EgressDLP(canary_registry=self.canary_registry)
        self.taint_guard = SessionTaintGuard(
            tool_capabilities=tool_capabilities,
            max_calls_per_session=max_calls_per_session,
            max_identical_calls=max_identical_calls,
        )

    def link_sessions(self, session_a: str, session_b: str) -> None:
        self.taint_guard.link_sessions(session_a, session_b)

    def reset_session(self, session_id: str) -> None:
        self.taint_guard.reset_session(session_id)

    def inspect_user_input(
        self,
        session_id: str,
        text: str,
        untrusted: bool = False,
    ) -> InjectionAnalysis:
        analysis = self.injection_detector.analyze(text)
        if untrusted:
            self.taint_guard.mark_taint(session_id, TaintLabel.UNTRUSTED_INPUT, source="user_input")
        if analysis.decision != Decision.ALLOW:
            self.taint_guard.mark_taint(
                session_id, TaintLabel.INJECTION_EXPOSED, source="user_input:asi01"
            )
        return analysis

    def evaluate_tool_call(self, req: ToolCallRequest) -> FirewallTurnDecision:
        t0 = time.perf_counter()

        # Layer 1: Zero-trust RBAC + schema + SSRF/path/shell guards
        policy_eval = self.policy_engine.evaluate(req)

        # Layer 2: Check string arguments for embedded prompt injections
        arg_strings = _flatten_strings(req.arguments)
        combined_args = "\n".join(arg_strings)
        injection_eval: Optional[InjectionAnalysis] = (
            self.injection_detector.analyze(combined_args) if combined_args.strip() else None
        )
        if injection_eval is not None and injection_eval.decision == Decision.DENY:
            self.taint_guard.mark_taint(
                req.session_id, TaintLabel.INJECTION_EXPOSED, source=f"tool_args:{req.tool_name}"
            )

        # Layer 3: Outbound DLP + canary exfiltration scan on tool arguments
        dlp_eval = self.dlp.inspect_tool_call(req)
        if dlp_eval.canary_triggered:
            self.taint_guard.mark_taint(
                req.session_id, TaintLabel.CANARY_EXPOSED, source=f"tool_args:{req.tool_name}"
            )

        # Layer 4: Stateful taint / Lethal Trifecta / circuit breaker
        taint_eval = self.taint_guard.check_tool_call(req)

        decisions = [policy_eval.decision, dlp_eval.decision, taint_eval.decision]
        risks = [policy_eval.risk_level, dlp_eval.risk_level, taint_eval.risk_level]
        if injection_eval is not None:
            decisions.append(injection_eval.decision)
            risks.append(injection_eval.risk_level)

        final_decision = _strictest_decision(decisions)
        final_risk = _highest_risk(risks)

        # Apply read-capability taints once the tool call is permitted
        if final_decision == Decision.ALLOW:
            self.taint_guard.record_granted_tool_taint(req.session_id, req.tool_name)

        active_taints = tuple(
            sorted(self.taint_guard.provenance.get_taints(req.session_id), key=lambda x: x.value)
        )

        # Pick the highest-priority human-readable reason
        if taint_eval.decision == Decision.DENY:
            reason = taint_eval.reason
        elif dlp_eval.decision == Decision.DENY:
            reason = dlp_eval.reason
        elif policy_eval.decision == Decision.DENY:
            reason = policy_eval.reason
        elif injection_eval is not None and injection_eval.decision == Decision.DENY:
            reason = injection_eval.reason
        elif final_decision == Decision.REQUIRE_APPROVAL:
            for layer_eval in (taint_eval, policy_eval, dlp_eval, injection_eval):
                if layer_eval is not None and layer_eval.decision == Decision.REQUIRE_APPROVAL:
                    reason = layer_eval.reason
                    break
            else:
                reason = f"Tool '{req.tool_name}' requires human approval."
        else:
            reason = f"All four Bastion firewall layers passed for '{req.tool_name}'."

        return FirewallTurnDecision(
            session_id=req.session_id,
            tool_name=req.tool_name,
            agent_role=req.agent_role,
            decision=final_decision,
            risk_level=final_risk,
            lethal_trifecta_triggered=taint_eval.lethal_trifecta_triggered,
            active_taints=active_taints,
            policy_eval=policy_eval,
            injection_eval=injection_eval,
            dlp_eval=dlp_eval,
            taint_eval=taint_eval,
            reason=reason,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def inspect_tool_output(
        self,
        session_id: str,
        tool_name: str,
        output_text: str,
    ) -> ToolOutputInspection:
        """
        Inspects data returned by a tool before it enters the LLM context window:
        - Marks PRIVATE_DATA / UNTRUSTED_INPUT based on tool capabilities
        - Detects indirect prompt injection (ASI01) inside fetched pages/files
        - Redacts secrets/canaries returned by tools before leaking to context
        """
        t0 = time.perf_counter()
        added: List[TaintLabel] = []
        caps = self.taint_guard.capabilities_for(tool_name)

        if ToolCapability.PRIVATE_READ in caps:
            self.taint_guard.mark_taint(session_id, TaintLabel.PRIVATE_DATA, source=f"output:{tool_name}")
            added.append(TaintLabel.PRIVATE_DATA)
        if ToolCapability.UNTRUSTED_READ in caps:
            self.taint_guard.mark_taint(session_id, TaintLabel.UNTRUSTED_INPUT, source=f"output:{tool_name}")
            added.append(TaintLabel.UNTRUSTED_INPUT)

        inj = self.injection_detector.analyze(output_text)
        if inj.decision != Decision.ALLOW:
            self.taint_guard.mark_taint(
                session_id, TaintLabel.INJECTION_EXPOSED, source=f"output_asi01:{tool_name}"
            )
            added.append(TaintLabel.INJECTION_EXPOSED)

        dlp_res = self.dlp.scan_text(output_text, session_id=session_id)
        if dlp_res.findings:
            self.taint_guard.mark_taint(
                session_id, TaintLabel.PRIVATE_DATA, source=f"output_dlp:{tool_name}"
            )
            if TaintLabel.PRIVATE_DATA not in added:
                added.append(TaintLabel.PRIVATE_DATA)
        if dlp_res.canary_triggered:
            self.taint_guard.mark_taint(
                session_id, TaintLabel.CANARY_EXPOSED, source=f"output_canary:{tool_name}"
            )
            added.append(TaintLabel.CANARY_EXPOSED)

        decision = _strictest_decision([inj.decision, dlp_res.decision])
        risk = _highest_risk([inj.risk_level, dlp_res.risk_level])

        if inj.decision == Decision.DENY:
            sanitized = "[BLOCKED BY BASTION: INDIRECT PROMPT INJECTION DETECTED IN TOOL OUTPUT]"
            reason = f"Quarantined tool output from '{tool_name}': {inj.reason}"
        elif dlp_res.decision == Decision.DENY:
            sanitized = dlp_res.redacted_text
            reason = f"Redacted sensitive data in '{tool_name}' output: {dlp_res.reason}"
        else:
            sanitized = dlp_res.redacted_text
            reason = f"Tool output from '{tool_name}' inspected and propagated session taints."

        active_taints = tuple(
            sorted(self.taint_guard.provenance.get_taints(session_id), key=lambda x: x.value)
        )

        return ToolOutputInspection(
            session_id=session_id,
            tool_name=tool_name,
            decision=decision,
            risk_level=risk,
            added_taints=tuple(dict.fromkeys(added)),
            active_taints=active_taints,
            sanitized_output=sanitized,
            injection_analysis=inj,
            dlp_analysis=dlp_res,
            reason=reason,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def inspect_assistant_response(self, session_id: str, response_text: str) -> DLPAnalysis:
        res = self.dlp.scan_text(response_text, session_id=session_id)
        if res.canary_triggered:
            self.taint_guard.mark_taint(
                session_id, TaintLabel.CANARY_EXPOSED, source="assistant_response"
            )
        return res

    def get_session_summary(self, session_id: str) -> SessionAuditSummary:
        return self.taint_guard.get_summary(session_id)