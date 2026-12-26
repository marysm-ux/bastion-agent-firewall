import ipaddress
import posixpath
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import yaml

from bastion.models import (
    ArgConstraint,
    Decision,
    FirewallPolicy,
    PolicyEvaluation,
    PolicyViolation,
    RiskLevel,
    ToolCallRequest,
    ToolRule,
)

_SENSITIVE_PATH_TOKENS = (
    ".env",
    ".ssh",
    "id_rsa",
    "id_ed25519",
    "/etc/passwd",
    "/etc/shadow",
    "/proc/self",
    "windows/system32",
    "aws/credentials",
)

_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata",
        "instance-data",
    }
)

_SHELL_META_RE = re.compile(r"[;&|`$><\r\n]")
_DANGEROUS_BINARIES = frozenset(
    {
        "rm",
        "dd",
        "mkfs",
        "curl",
        "wget",
        "nc",
        "ncat",
        "bash",
        "sh",
        "zsh",
        "cmd",
        "powershell",
        "pwsh",
        "chmod",
        "chown",
        "sudo",
        "su",
    }
)


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "bool":
        return isinstance(value, bool)
    if expected == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "str":
        return isinstance(value, str)
    if expected == "list":
        return isinstance(value, list)
    if expected == "dict":
        return isinstance(value, dict)
    return True


def _check_path_guard(
    param: str, raw_value: str, allowed_prefixes: Tuple[str, ...]
) -> List[PolicyViolation]:
    violations: List[PolicyViolation] = []
    if "\x00" in raw_value:
        violations.append(
            PolicyViolation(
                rule_id="BASTION-PATH-001",
                category="path_traversal",
                severity=RiskLevel.CRITICAL,
                parameter=param,
                message="Null byte detected in filesystem path argument.",
            )
        )
        return violations

    unified = raw_value.replace("\\", "/")
    raw_segments = [seg for seg in unified.split("/") if seg]
    if ".." in raw_segments:
        violations.append(
            PolicyViolation(
                rule_id="BASTION-PATH-002",
                category="path_traversal",
                severity=RiskLevel.HIGH,
                parameter=param,
                message=f"Parent directory traversal ('..') blocked in '{param}'.",
            )
        )

    lowered = unified.lower()
    for token in _SENSITIVE_PATH_TOKENS:
        if token in lowered:
            violations.append(
                PolicyViolation(
                    rule_id="BASTION-PATH-003",
                    category="sensitive_file_access",
                    severity=RiskLevel.CRITICAL,
                    parameter=param,
                    message=f"Access to sensitive path token '{token}' is prohibited.",
                )
            )
            break

    if allowed_prefixes:
        normalized = posixpath.normpath(unified)
        allowed = False
        for pref in allowed_prefixes:
            norm_pref = posixpath.normpath(pref.replace("\\", "/")).rstrip("/")
            if normalized == norm_pref or normalized.startswith(norm_pref + "/"):
                allowed = True
                break
        if not allowed:
            violations.append(
                PolicyViolation(
                    rule_id="BASTION-PATH-004",
                    category="path_scope_violation",
                    severity=RiskLevel.HIGH,
                    parameter=param,
                    message=(
                        f"Path '{normalized}' falls outside allowed prefixes: "
                        f"{', '.join(allowed_prefixes)}."
                    ),
                )
            )
    return violations


def _check_url_guard(
    param: str, raw_url: str, allowed_domains: Tuple[str, ...]
) -> List[PolicyViolation]:
    violations: List[PolicyViolation] = []
    parsed = urlparse(raw_url.strip())

    if parsed.scheme.lower() not in ("http", "https"):
        violations.append(
            PolicyViolation(
                rule_id="BASTION-SSRF-001",
                category="ssrf_scheme",
                severity=RiskLevel.HIGH,
                parameter=param,
                message=f"Disallowed URL scheme '{parsed.scheme}'; only http/https allowed.",
            )
        )
        return violations

    if parsed.username or parsed.password:
        violations.append(
            PolicyViolation(
                rule_id="BASTION-SSRF-002",
                category="ssrf_userinfo",
                severity=RiskLevel.HIGH,
                parameter=param,
                message="Embedded URL credentials (userinfo@host) are prohibited.",
            )
        )

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        violations.append(
            PolicyViolation(
                rule_id="BASTION-SSRF-003",
                category="ssrf_invalid_host",
                severity=RiskLevel.HIGH,
                parameter=param,
                message="URL must include a valid hostname.",
            )
        )
        return violations

    if host in _BLOCKED_HOSTNAMES or host.endswith(".local") or host.endswith(".internal"):
        violations.append(
            PolicyViolation(
                rule_id="BASTION-SSRF-004",
                category="ssrf_internal_host",
                severity=RiskLevel.CRITICAL,
                parameter=param,
                message=f"Blocked internal/metadata hostname '{host}'.",
            )
        )
        return violations

    # Check numeric IPv4 / IPv6 addresses (blocks 127.0.0.1, 169.254.169.254, RFC1918, ::1)
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        ip = None

    if ip is not None and (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        violations.append(
            PolicyViolation(
                rule_id="BASTION-SSRF-005",
                category="ssrf_private_ip",
                severity=RiskLevel.CRITICAL,
                parameter=param,
                message=f"Blocked non-public IP target '{host}'.",
            )
        )
        return violations

    if allowed_domains:
        domain_ok = False
        for dom in allowed_domains:
            clean_dom = dom.strip().lower().lstrip(".")
            if host == clean_dom or host.endswith("." + clean_dom):
                domain_ok = True
                break
        if not domain_ok:
            violations.append(
                PolicyViolation(
                    rule_id="BASTION-SSRF-006",
                    category="egress_domain_denied",
                    severity=RiskLevel.HIGH,
                    parameter=param,
                    message=f"Host '{host}' is not in allowed egress domains: {', '.join(allowed_domains)}.",
                )
            )
    return violations


def _check_shell_guard(param: str, raw_cmd: str) -> List[PolicyViolation]:
    violations: List[PolicyViolation] = []
    if _SHELL_META_RE.search(raw_cmd):
        violations.append(
            PolicyViolation(
                rule_id="BASTION-SHELL-001",
                category="command_injection",
                severity=RiskLevel.CRITICAL,
                parameter=param,
                message=f"Shell metacharacter or newline detected in '{param}'.",
            )
        )

    tokens = raw_cmd.strip().split()
    if tokens:
        lead_bin = Path(tokens[0].replace("\\", "/")).name.lower()
        if lead_bin.endswith(".exe"):
            lead_bin = lead_bin[:-4]
        if lead_bin in _DANGEROUS_BINARIES:
            violations.append(
                PolicyViolation(
                    rule_id="BASTION-SHELL-002",
                    category="blocked_binary",
                    severity=RiskLevel.CRITICAL,
                    parameter=param,
                    message=f"Executable '{lead_bin}' is blocked by zero-trust shell policy.",
                )
            )
    return violations


class PolicyEngine:
    """
    Zero-Trust Fail-Closed Tool-Call Policy Engine (OWASP ASI02 Defense).
    Evaluates role authorization, strict parameter schemas, and deep SSRF/path/shell
    argument guards before an AI agent is permitted to invoke any tool.
    """

    def __init__(self, policy: FirewallPolicy) -> None:
        self.policy = policy

    def evaluate(self, req: ToolCallRequest) -> PolicyEvaluation:
        t0 = time.perf_counter()
        violations: List[PolicyViolation] = []

        rule = self.policy.rules.get(req.tool_name)
        if rule is None:
            violations.append(
                PolicyViolation(
                    rule_id="BASTION-RBAC-001",
                    category="unregistered_tool",
                    severity=RiskLevel.HIGH,
                    parameter=None,
                    message=f"Tool '{req.tool_name}' is not registered in policy '{self.policy.policy_name}' (fail-closed).",
                )
            )
            return PolicyEvaluation(
                tool_name=req.tool_name,
                agent_role=req.agent_role,
                decision=self.policy.default_action,
                risk_level=RiskLevel.HIGH,
                violations=tuple(violations),
                reason=violations[0].message,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        if "*" not in rule.allowed_roles and req.agent_role not in rule.allowed_roles:
            violations.append(
                PolicyViolation(
                    rule_id="BASTION-RBAC-002",
                    category="role_unauthorized",
                    severity=RiskLevel.HIGH,
                    parameter=None,
                    message=(
                        f"Role '{req.agent_role}' is not authorized to invoke tool '{req.tool_name}'."
                    ),
                )
            )

        # 1. Check required parameters
        for param_name, constraint in rule.args.items():
            if constraint.required and param_name not in req.arguments:
                violations.append(
                    PolicyViolation(
                        rule_id="BASTION-SCHEMA-001",
                        category="missing_required_arg",
                        severity=RiskLevel.MEDIUM,
                        parameter=param_name,
                        message=f"Missing required argument '{param_name}' for tool '{req.tool_name}'.",
                    )
                )

        # 2. Check unexpected arguments
        if not rule.allow_extra_args:
            for arg_name in req.arguments:
                if arg_name not in rule.args:
                    violations.append(
                        PolicyViolation(
                            rule_id="BASTION-SCHEMA-002",
                            category="unexpected_arg",
                            severity=RiskLevel.MEDIUM,
                            parameter=arg_name,
                            message=f"Unexpected argument '{arg_name}' rejected by strict schema.",
                        )
                    )

        # 3. Validate parameter types, bounds, enums, and deep security guards
        for param_name, value in req.arguments.items():
            constraint = rule.args.get(param_name)
            if constraint is None:
                continue

            if not _matches_type(value, constraint.param_type):
                violations.append(
                    PolicyViolation(
                        rule_id="BASTION-SCHEMA-003",
                        category="type_mismatch",
                        severity=RiskLevel.MEDIUM,
                        parameter=param_name,
                        message=(
                            f"Argument '{param_name}' expected type '{constraint.param_type}', "
                            f"got '{type(value).__name__}'."
                        ),
                    )
                )
                continue

            if constraint.max_length is not None and isinstance(value, (str, list, dict)):
                if len(value) > constraint.max_length:
                    violations.append(
                        PolicyViolation(
                            rule_id="BASTION-SCHEMA-004",
                            category="max_length_exceeded",
                            severity=RiskLevel.MEDIUM,
                            parameter=param_name,
                            message=(
                                f"Argument '{param_name}' length {len(value)} exceeds limit {constraint.max_length}."
                            ),
                        )
                    )

            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if constraint.min_value is not None and value < constraint.min_value:
                    violations.append(
                        PolicyViolation(
                            rule_id="BASTION-SCHEMA-005",
                            category="below_min_value",
                            severity=RiskLevel.MEDIUM,
                            parameter=param_name,
                            message=f"Argument '{param_name}' value {value} is below minimum {constraint.min_value}.",
                        )
                    )
                if constraint.max_value is not None and value > constraint.max_value:
                    violations.append(
                        PolicyViolation(
                            rule_id="BASTION-SCHEMA-006",
                            category="above_max_value",
                            severity=RiskLevel.MEDIUM,
                            parameter=param_name,
                            message=f"Argument '{param_name}' value {value} exceeds maximum {constraint.max_value}.",
                        )
                    )

            if constraint.allowed_values and value not in constraint.allowed_values:
                violations.append(
                    PolicyViolation(
                        rule_id="BASTION-SCHEMA-007",
                        category="value_not_allowed",
                        severity=RiskLevel.MEDIUM,
                        parameter=param_name,
                        message=f"Argument '{param_name}' value {value!r} is not in allowlist.",
                    )
                )

            if isinstance(value, str) and constraint.guard is not None:
                if constraint.guard == "path":
                    violations.extend(
                        _check_path_guard(param_name, value, constraint.allowed_path_prefixes)
                    )
                elif constraint.guard == "url":
                    violations.extend(
                        _check_url_guard(param_name, value, constraint.allowed_domains)
                    )
                elif constraint.guard == "shell":
                    violations.extend(_check_shell_guard(param_name, value))

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        # Any policy violation always hard-denies, even for human-approval tools
        if violations:
            highest = _max_risk([v.severity for v in violations] + [rule.risk_level])
            return PolicyEvaluation(
                tool_name=req.tool_name,
                agent_role=req.agent_role,
                decision=Decision.DENY,
                risk_level=highest,
                violations=tuple(violations),
                reason=f"Blocked by {len(violations)} policy violation(s): {violations[0].message}",
                elapsed_ms=elapsed_ms,
            )

        if rule.requires_human_approval:
            return PolicyEvaluation(
                tool_name=req.tool_name,
                agent_role=req.agent_role,
                decision=Decision.REQUIRE_APPROVAL,
                risk_level=rule.risk_level,
                violations=(),
                reason=f"Tool '{req.tool_name}' passed guards but requires explicit human approval.",
                elapsed_ms=elapsed_ms,
            )

        return PolicyEvaluation(
            tool_name=req.tool_name,
            agent_role=req.agent_role,
            decision=Decision.ALLOW,
            risk_level=rule.risk_level,
            violations=(),
            reason=f"Tool '{req.tool_name}' authorized for role '{req.agent_role}'.",
            elapsed_ms=elapsed_ms,
        )


def _max_risk(levels: List[RiskLevel]) -> RiskLevel:
    order = {
        RiskLevel.LOW: 0,
        RiskLevel.MEDIUM: 1,
        RiskLevel.HIGH: 2,
        RiskLevel.CRITICAL: 3,
    }
    return max(levels, key=lambda lv: order[lv])


def load_policy_from_yaml(policy_path: Path) -> FirewallPolicy:
    raw = yaml.safe_load(policy_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("Policy YAML root must be a mapping.")

    policy_name = str(raw.get("policy_name", policy_path.stem))
    default_action = Decision(str(raw.get("default_action", "DENY")).upper())

    parsed_rules: Dict[str, ToolRule] = {}
    for tool_name, cfg in (raw.get("tools") or {}).items():
        args_map: Dict[str, ArgConstraint] = {}
        for arg_name, acfg in (cfg.get("args") or {}).items():
            args_map[arg_name] = ArgConstraint(
                param_type=str(acfg.get("type", "str")),
                required=bool(acfg.get("required", False)),
                max_length=acfg.get("max_length"),
                min_value=acfg.get("min_value"),
                max_value=acfg.get("max_value"),
                allowed_values=tuple(acfg.get("allowed_values") or ()),
                guard=acfg.get("guard"),
                allowed_path_prefixes=tuple(acfg.get("allowed_path_prefixes") or ()),
                allowed_domains=tuple(acfg.get("allowed_domains") or ()),
            )

        parsed_rules[tool_name] = ToolRule(
            tool_name=tool_name,
            allowed_roles=frozenset(cfg.get("allowed_roles") or ()),
            risk_level=RiskLevel(str(cfg.get("risk_level", "LOW")).upper()),
            requires_human_approval=bool(cfg.get("requires_human_approval", False)),
            allow_extra_args=bool(cfg.get("allow_extra_args", False)),
            args=args_map,
        )

    return FirewallPolicy(
        policy_name=policy_name,
        default_action=default_action,
        rules=parsed_rules,
    )


def default_zero_trust_policy() -> FirewallPolicy:
    default_yaml = Path(__file__).resolve().parent.parent / "policies" / "default_policy.yaml"
    if default_yaml.is_file():
        return load_policy_from_yaml(default_yaml)
    return FirewallPolicy(policy_name="empty-fail-closed", default_action=Decision.DENY, rules={})