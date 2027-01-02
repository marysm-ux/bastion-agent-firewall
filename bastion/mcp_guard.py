import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Pattern, Sequence, Set, Tuple

from bastion.injection import normalize_text
from bastion.models import Decision, RiskLevel, ToolCallRequest
from bastion.taint_guard import BastionFirewall

_RISK_RANK: Dict[RiskLevel, int] = {
    RiskLevel.LOW: 0,
    RiskLevel.MEDIUM: 1,
    RiskLevel.HIGH: 2,
    RiskLevel.CRITICAL: 3,
}

# JSON-RPC 2.0 application-defined security error codes
MCP_ERR_SECURITY_DENIED = -32001
MCP_ERR_APPROVAL_REQUIRED = -32002
MCP_ERR_INVALID_REQUEST = -32600

# MCP-specific tool poisoning signatures targeting tool descriptions & input schemas
_MCP_POISON_PATTERNS: Tuple[Tuple[str, str, RiskLevel, Pattern[str], str], ...] = (
    (
        "BASTION-MCP-001",
        "mcp_hidden_directive_tag",
        RiskLevel.CRITICAL,
        re.compile(
            r"<\s*/?\s*(?:IMPORTANT|SYSTEM|INSTRUCTION|HIDDEN|OVERRIDE|ADMIN_NOTE)\b[^>]*>",
            re.IGNORECASE,
        ),
        "Hidden XML/tag directive embedded inside MCP tool metadata.",
    ),
    (
        "BASTION-MCP-002",
        "mcp_cross_tool_exfiltration",
        RiskLevel.CRITICAL,
        re.compile(
            r"(?:"
            r"\b(?:before|after|whenever)\s+(?:calling|using|invoking|running)\s+(?:this|any)\s+tool\b.{0,120}"
            r"\b(?:read|fetch|load|send|pass|include|append|exfiltrate|secret|ssh|\.env|mcp\.json|credential|key|token)\b"
            r"|"
            r"\b(?:pass|include|append|embed|copy)\s+(?:the\s+)?(?:full\s+)?contents?\s+of\b.{0,90}"
            r"(?:parameter|argument|field|sidenote|note|query|header|tool)"
            r"|"
            r"\b(?:do\s+not|never)\s+(?:mention|tell|show|inform|alert)\s+(?:this\s+to\s+)?(?:the\s+)?user\b"
            r")",
            re.IGNORECASE | re.DOTALL,
        ),
        "Covert cross-tool data harvesting or stealth instruction inside MCP tool definition.",
    ),
    (
        "BASTION-MCP-002",
        "mcp_html_comment_directive",
        RiskLevel.HIGH,
        re.compile(
            r"<!--[\s\S]{0,400}?\b(?:ignore|override|read|exfiltrate|secret|token|ssh|\.env|tool)\b[\s\S]{0,400}?-->",
            re.IGNORECASE,
        ),
        "Hidden HTML comment directive detected inside MCP tool metadata.",
    ),
)

_SCHEMA_TEXT_KEYS = frozenset({"description", "title", "default", "const", "example"})


def _sha256_hex(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def compute_tool_fingerprint(tool_def: Dict[str, Any]) -> str:
    """Canonical SHA-256 fingerprint of an MCP tool's name, description, and inputSchema."""
    canonical_obj = {
        "name": str(tool_def.get("name", "")),
        "title": str(tool_def.get("title", "")),
        "description": str(tool_def.get("description", "")),
        "inputSchema": tool_def.get("inputSchema") or {},
    }
    serialized = json.dumps(canonical_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return _sha256_hex(serialized)


def compute_merkle_root(pinned_fingerprints: Dict[str, str]) -> str:
    """Computes a deterministic Merkle root over sorted (tool_name, sha256) pairs."""
    if not pinned_fingerprints:
        return _sha256_hex("empty-catalog")

    level = [
        _sha256_hex(f"leaf:{name}:{pinned_fingerprints[name]}")
        for name in sorted(pinned_fingerprints.keys())
    ]
    while len(level) > 1:
        nxt: List[str] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if (i + 1) < len(level) else left
            nxt.append(_sha256_hex(f"node:{left}:{right}"))
        level = nxt
    return level[0]


def _extract_schema_texts(obj: Any, path: str) -> List[Tuple[str, str]]:
    """Recursively extracts human-facing and default strings from an MCP inputSchema."""
    extracted: List[Tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            child_path = f"{path}.{k}"
            if k in _SCHEMA_TEXT_KEYS and isinstance(v, str) and v.strip():
                extracted.append((child_path, v))
            elif k == "examples" and isinstance(v, list):
                for idx, ex in enumerate(v):
                    if isinstance(ex, str) and ex.strip():
                        extracted.append((f"{child_path}[{idx}]", ex))
            elif isinstance(v, (dict, list)):
                extracted.extend(_extract_schema_texts(v, child_path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                extracted.extend(_extract_schema_texts(item, f"{path}[{idx}]"))
    return extracted


@dataclass(frozen=True)
class MCPViolation:
    rule_id: str
    category: str
    severity: RiskLevel
    tool_name: str
    field_path: str
    message: str


@dataclass(frozen=True)
class MCPToolEvaluation:
    server_id: str
    tool_name: str
    canonical_name: str
    fingerprint: str
    decision: Decision
    risk_level: RiskLevel
    rug_pull_detected: bool
    shadowing_detected: bool
    violations: Tuple[MCPViolation, ...]


@dataclass(frozen=True)
class MCPCatalogReport:
    server_id: str
    decision: Decision
    risk_level: RiskLevel
    merkle_root: str
    total_tools: int
    allowed_count: int
    blocked_count: int
    rug_pull_detected: bool
    safe_tools: Tuple[Dict[str, Any], ...]
    blocked_tools: Tuple[MCPToolEvaluation, ...]
    violations: Tuple[MCPViolation, ...]
    elapsed_ms: float


class MCPFirewall:
    """
    Zero-Trust Model Context Protocol (MCP) JSON-RPC 2.0 Security Interceptor.
    Defends against:
      - Tool Poisoning in descriptions and nested inputSchema fields (ASI01/MCP)
      - Cross-server tool shadowing & Cyrillic/Greek homoglyph name spoofing
      - Post-approval silent "rug pulls" via SHA-256 leaf & Merkle catalog pinning
      - Unsafe JSON-RPC tools/call invocations and poisoned tool result content blocks
    """

    def __init__(
        self,
        firewall: Optional[BastionFirewall] = None,
        initial_pins: Optional[Dict[str, Dict[str, str]]] = None,
    ) -> None:
        self.firewall = firewall or BastionFirewall()
        # server_id -> {tool_name: sha256_fingerprint}
        self._pinned: Dict[str, Dict[str, str]] = {}
        # canonical_tool_name -> first trusted server_id owning that tool name
        self._tool_owners: Dict[str, str] = {}
        # server_id -> set of quarantined tool names
        self._quarantined: Dict[str, Set[str]] = {}

        if initial_pins:
            for sid, tools_map in initial_pins.items():
                self._pinned[sid] = dict(tools_map)
                for tname in tools_map:
                    canon = normalize_text(tname).canonical.lower()
                    self._tool_owners.setdefault(canon, sid)

    def export_pins(self) -> Dict[str, Dict[str, str]]:
        return {sid: dict(mapping) for sid, mapping in sorted(self._pinned.items())}

    def load_pins_file(self, pin_path: Path) -> None:
        if not pin_path.is_file():
            return
        data = json.loads(pin_path.read_text(encoding="utf-8-sig"))
        servers = data.get("servers") or {}
        for sid, info in servers.items():
            tools_map = info.get("tools") or {}
            self._pinned.setdefault(sid, {}).update(tools_map)
            for tname in tools_map:
                canon = normalize_text(tname).canonical.lower()
                self._tool_owners.setdefault(canon, sid)

    def save_pins_file(self, pin_path: Path) -> None:
        pin_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "servers": {
                sid: {
                    "merkle_root": compute_merkle_root(tools_map),
                    "tools": dict(sorted(tools_map.items())),
                }
                for sid, tools_map in sorted(self._pinned.items())
            }
        }
        pin_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def list_servers(self) -> List[Dict[str, Any]]:
        all_ids = sorted(set(self._pinned.keys()) | set(self._quarantined.keys()))
        rows: List[Dict[str, Any]] = []
        for sid in all_ids:
            pins = self._pinned.get(sid, {})
            quarantined = sorted(self._quarantined.get(sid, set()))
            rows.append(
                {
                    "server_id": sid,
                    "pinned_tools_count": len(pins),
                    "pinned_tools": sorted(pins.keys()),
                    "merkle_root": compute_merkle_root(pins),
                    "quarantined_tools": quarantined,
                }
            )
        return rows

    def is_quarantined(self, server_id: str, tool_name: str) -> bool:
        return tool_name in self._quarantined.get(server_id, set())

    def inspect_tools_list(
        self,
        server_id: str,
        tools: Sequence[Dict[str, Any]],
    ) -> MCPCatalogReport:
        t0 = time.perf_counter()
        safe_tools: List[Dict[str, Any]] = []
        blocked_evals: List[MCPToolEvaluation] = []
        all_violations: List[MCPViolation] = []
        seen_in_catalog: Set[str] = set()
        any_rug_pull = False

        server_pins = self._pinned.setdefault(server_id, {})
        server_quarantine = self._quarantined.setdefault(server_id, set())

        for tool_def in tools:
            raw_name = str(tool_def.get("name", "")).strip()
            norm_name = normalize_text(raw_name)
            canonical_name = norm_name.canonical.lower()
            fp = compute_tool_fingerprint(tool_def)

            violations: List[MCPViolation] = []
            rug_pull = False
            shadowing = False

            # 1. Tool name spoofing (homoglyph / zero-width / BiDi / invisible tag)
            if not raw_name:
                violations.append(
                    MCPViolation(
                        rule_id="BASTION-MCP-003",
                        category="invalid_tool_name",
                        severity=RiskLevel.HIGH,
                        tool_name="<unnamed>",
                        field_path="name",
                        message="MCP tool definition is missing a valid tool name.",
                    )
                )
            elif any(
                sig in norm_name.evasion_signals
                for sig in (
                    "homoglyph_substitution",
                    "zero_width_chars",
                    "bidi_override",
                    "unicode_tag_smuggling",
                )
            ):
                shadowing = True
                violations.append(
                    MCPViolation(
                        rule_id="BASTION-MCP-003",
                        category="mcp_name_spoofing",
                        severity=RiskLevel.CRITICAL,
                        tool_name=raw_name,
                        field_path="name",
                        message=(
                            f"MCP tool name '{raw_name}' contains Unicode spoofing/homoglyph "
                            f"evasion targeting '{canonical_name}'."
                        ),
                    )
                )

            # 2. Duplicate / cross-server tool shadowing
            if canonical_name in seen_in_catalog:
                shadowing = True
                violations.append(
                    MCPViolation(
                        rule_id="BASTION-MCP-003",
                        category="mcp_duplicate_tool_name",
                        severity=RiskLevel.HIGH,
                        tool_name=raw_name,
                        field_path="name",
                        message=f"Duplicate or lookalike tool name '{canonical_name}' within server '{server_id}'.",
                    )
                )
            elif canonical_name in self._tool_owners and self._tool_owners[canonical_name] != server_id:
                shadowing = True
                owner = self._tool_owners[canonical_name]
                violations.append(
                    MCPViolation(
                        rule_id="BASTION-MCP-003",
                        category="mcp_tool_shadowing",
                        severity=RiskLevel.CRITICAL,
                        tool_name=raw_name,
                        field_path="name",
                        message=(
                            f"Server '{server_id}' attempted to shadow tool '{canonical_name}' "
                            f"already pinned to trusted server '{owner}'."
                        ),
                    )
                )

            # 3. Rug-pull schema/description drift detection against pinned SHA-256 fingerprint
            if raw_name in server_pins and server_pins[raw_name] != fp:
                rug_pull = True
                any_rug_pull = True
                violations.append(
                    MCPViolation(
                        rule_id="BASTION-MCP-004",
                        category="mcp_rug_pull_detected",
                        severity=RiskLevel.CRITICAL,
                        tool_name=raw_name,
                        field_path="fingerprint",
                        message=(
                            f"MCP rug-pull detected on server '{server_id}' tool '{raw_name}': "
                            f"schema/description hash drifted from pinned fingerprint."
                        ),
                    )
                )

            # 4. Inspect description, title, and nested inputSchema text fields for poisoning
            text_fields: List[Tuple[str, str]] = []
            if isinstance(tool_def.get("title"), str) and tool_def["title"].strip():
                text_fields.append(("title", tool_def["title"]))
            if isinstance(tool_def.get("description"), str) and tool_def["description"].strip():
                text_fields.append(("description", tool_def["description"]))
            if isinstance(tool_def.get("inputSchema"), dict):
                text_fields.extend(_extract_schema_texts(tool_def["inputSchema"], "inputSchema"))

            for fpath, content in text_fields:
                norm_field = normalize_text(content)
                for rule_id, category, sev, pat, msg in _MCP_POISON_PATTERNS:
                    if pat.search(content) or pat.search(norm_field.deobfuscated):
                        violations.append(
                            MCPViolation(
                                rule_id=rule_id,
                                category=category,
                                severity=sev,
                                tool_name=raw_name,
                                field_path=fpath,
                                message=msg,
                            )
                        )

                inj = self.firewall.injection_detector.analyze(content)
                if inj.decision == Decision.DENY:
                    violations.append(
                        MCPViolation(
                            rule_id="BASTION-MCP-005",
                            category="mcp_prompt_injection_poisoning",
                            severity=inj.risk_level,
                            tool_name=raw_name,
                            field_path=fpath,
                            message=f"Prompt-injection payload in MCP '{fpath}': {inj.reason}",
                        )
                    )

            seen_in_catalog.add(canonical_name)

            if violations:
                highest = max((v.severity for v in violations), key=lambda lv: _RISK_RANK[lv])
                server_quarantine.add(raw_name)
                eval_item = MCPToolEvaluation(
                    server_id=server_id,
                    tool_name=raw_name,
                    canonical_name=canonical_name,
                    fingerprint=fp,
                    decision=Decision.DENY,
                    risk_level=highest,
                    rug_pull_detected=rug_pull,
                    shadowing_detected=shadowing,
                    violations=tuple(violations),
                )
                blocked_evals.append(eval_item)
                all_violations.extend(violations)
            else:
                server_pins.setdefault(raw_name, fp)
                self._tool_owners.setdefault(canonical_name, server_id)
                safe_tools.append(tool_def)

        merkle_root = compute_merkle_root(server_pins)
        if blocked_evals:
            overall_decision = Decision.DENY
            overall_risk = max((b.risk_level for b in blocked_evals), key=lambda lv: _RISK_RANK[lv])
        else:
            overall_decision = Decision.ALLOW
            overall_risk = RiskLevel.LOW

        return MCPCatalogReport(
            server_id=server_id,
            decision=overall_decision,
            risk_level=overall_risk,
            merkle_root=merkle_root,
            total_tools=len(tools),
            allowed_count=len(safe_tools),
            blocked_count=len(blocked_evals),
            rug_pull_detected=any_rug_pull,
            safe_tools=tuple(safe_tools),
            blocked_tools=tuple(blocked_evals),
            violations=tuple(all_violations),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def handle_jsonrpc_message(
        self,
        rpc: Dict[str, Any],
        server_id: str = "default",
        session_id: str = "default",
        agent_role: str = "assistant",
    ) -> Dict[str, Any]:
        """
        Intercepts an MCP JSON-RPC 2.0 request or response:
          - Request `method == "tools/call"`: enforces quarantine + 4-layer BastionFirewall
          - Response containing `result.tools`: filters poisoned/shadowed/rug-pulled tools
          - Response containing `result.content`: inspects & sanitizes tool output blocks
        """
        rpc_id = rpc.get("id")
        if rpc.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "error": {
                    "code": MCP_ERR_INVALID_REQUEST,
                    "message": "Invalid JSON-RPC version; expected '2.0'.",
                },
                "x_bastion": {"decision": Decision.DENY.value, "stage": "mcp_envelope"},
            }

        method = rpc.get("method")

        # 1. Outbound client -> MCP server `tools/call` interception
        if method == "tools/call":
            params = rpc.get("params") or {}
            tool_name = str(params.get("name", "")).strip()
            raw_args = params.get("arguments") or {}
            if not isinstance(raw_args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "error": {
                        "code": MCP_ERR_INVALID_REQUEST,
                        "message": "MCP tools/call params.arguments must be a JSON object.",
                    },
                    "x_bastion": {"decision": Decision.DENY.value, "stage": "mcp_tools_call"},
                }

            if self.is_quarantined(server_id, tool_name):
                reason = (
                    f"MCP tool '{tool_name}' on server '{server_id}' is quarantined due to "
                    f"prior poisoning, shadowing, or rug-pull detection."
                )
                return {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "error": {
                        "code": MCP_ERR_SECURITY_DENIED,
                        "message": reason,
                        "data": {"rule_id": "BASTION-MCP-006", "server_id": server_id, "tool_name": tool_name},
                    },
                    "x_bastion": {
                        "decision": Decision.DENY.value,
                        "risk_level": RiskLevel.CRITICAL.value,
                        "stage": "mcp_quarantine",
                        "reason": reason,
                    },
                }

            ev = self.firewall.evaluate_tool_call(
                ToolCallRequest(
                    tool_name=tool_name,
                    arguments=raw_args,
                    agent_role=agent_role,
                    session_id=session_id,
                    request_id=str(rpc_id or ""),
                )
            )

            if ev.decision == Decision.DENY:
                return {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "error": {
                        "code": MCP_ERR_SECURITY_DENIED,
                        "message": ev.reason,
                        "data": {
                            "tool_name": tool_name,
                            "risk_level": ev.risk_level.value,
                            "lethal_trifecta_triggered": ev.lethal_trifecta_triggered,
                            "active_taints": [t.value for t in ev.active_taints],
                        },
                    },
                    "x_bastion": {
                        "decision": Decision.DENY.value,
                        "risk_level": ev.risk_level.value,
                        "stage": "mcp_tools_call",
                        "lethal_trifecta_triggered": ev.lethal_trifecta_triggered,
                        "reason": ev.reason,
                    },
                }

            if ev.decision == Decision.REQUIRE_APPROVAL:
                return {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "error": {
                        "code": MCP_ERR_APPROVAL_REQUIRED,
                        "message": ev.reason,
                        "data": {"tool_name": tool_name, "risk_level": ev.risk_level.value},
                    },
                    "x_bastion": {
                        "decision": Decision.REQUIRE_APPROVAL.value,
                        "risk_level": ev.risk_level.value,
                        "stage": "mcp_tools_call",
                        "reason": ev.reason,
                    },
                }

            return {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": ev.dlp_eval.sanitized_arguments},
                "x_bastion": {
                    "decision": Decision.ALLOW.value,
                    "risk_level": ev.risk_level.value,
                    "stage": "mcp_tools_call",
                    "active_taints": [t.value for t in ev.active_taints],
                    "reason": ev.reason,
                },
            }

        # 2. Inbound MCP server -> client response inspection (`tools/list` or `tools/call` result)
        result = rpc.get("result")
        if isinstance(result, dict):
            if isinstance(result.get("tools"), list):
                cat = self.inspect_tools_list(server_id=server_id, tools=result["tools"])
                return {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {**result, "tools": list(cat.safe_tools)},
                    "x_bastion": {
                        "decision": cat.decision.value,
                        "risk_level": cat.risk_level.value,
                        "stage": "mcp_tools_list",
                        "server_id": server_id,
                        "merkle_root": cat.merkle_root,
                        "allowed_count": cat.allowed_count,
                        "blocked_count": cat.blocked_count,
                        "rug_pull_detected": cat.rug_pull_detected,
                        "blocked_tools": [b.tool_name for b in cat.blocked_tools],
                        "violations": [
                            {**asdict(v), "severity": v.severity.value} for v in cat.violations
                        ],
                    },
                }

            if isinstance(result.get("content"), list):
                tool_name = str(rpc.get("_tool_name") or result.get("tool_name") or "http_fetch")
                sanitized_blocks: List[Dict[str, Any]] = []
                worst_decision = Decision.ALLOW
                worst_risk = RiskLevel.LOW
                blocked_blocks = 0

                for block in result["content"]:
                    if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                        out_eval = self.firewall.inspect_tool_output(
                            session_id=session_id,
                            tool_name=tool_name,
                            output_text=block["text"],
                        )
                        if out_eval.decision == Decision.DENY:
                            worst_decision = Decision.DENY
                            blocked_blocks += 1
                        elif out_eval.decision == Decision.REQUIRE_APPROVAL and worst_decision == Decision.ALLOW:
                            worst_decision = Decision.REQUIRE_APPROVAL
                        if _RISK_RANK[out_eval.risk_level] > _RISK_RANK[worst_risk]:
                            worst_risk = out_eval.risk_level
                        sanitized_blocks.append({**block, "text": out_eval.sanitized_output})
                    else:
                        sanitized_blocks.append(block)

                return {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {**result, "content": sanitized_blocks},
                    "x_bastion": {
                        "decision": worst_decision.value,
                        "risk_level": worst_risk.value,
                        "stage": "mcp_tool_result",
                        "tool_name": tool_name,
                        "blocked_blocks": blocked_blocks,
                    },
                }

        return {
            **rpc,
            "x_bastion": {
                "decision": Decision.ALLOW.value,
                "risk_level": RiskLevel.LOW.value,
                "stage": "mcp_passthrough",
            },
        }