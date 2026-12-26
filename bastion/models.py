from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, Optional, Tuple


class Decision(str, Enum):
    ALLOW = "ALLOW"
    DENY = "DENY"
    REQUIRE_APPROVAL = "REQUIRE_APPROVAL"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True)
class ToolCallRequest:
    tool_name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    agent_role: str = "assistant"
    session_id: str = "default"
    request_id: str = ""


@dataclass(frozen=True)
class PolicyViolation:
    rule_id: str
    category: str
    severity: RiskLevel
    parameter: Optional[str]
    message: str


@dataclass(frozen=True)
class PolicyEvaluation:
    tool_name: str
    agent_role: str
    decision: Decision
    risk_level: RiskLevel
    violations: Tuple[PolicyViolation, ...]
    reason: str
    elapsed_ms: float


@dataclass(frozen=True)
class ArgConstraint:
    param_type: str = "str"  # str, int, float, bool, list, dict
    required: bool = False
    max_length: Optional[int] = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    allowed_values: Tuple[Any, ...] = ()
    guard: Optional[str] = None  # "path", "url", "shell"
    allowed_path_prefixes: Tuple[str, ...] = ()
    allowed_domains: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolRule:
    tool_name: str
    allowed_roles: FrozenSet[str]
    risk_level: RiskLevel = RiskLevel.LOW
    requires_human_approval: bool = False
    allow_extra_args: bool = False
    args: Dict[str, ArgConstraint] = field(default_factory=dict)


@dataclass(frozen=True)
class FirewallPolicy:
    policy_name: str
    default_action: Decision = Decision.DENY
    rules: Dict[str, ToolRule] = field(default_factory=dict)