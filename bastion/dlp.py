import base64
import math
import re
import secrets
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Pattern, Sequence, Tuple

from bastion.models import Decision, RiskLevel, ToolCallRequest

_RISK_RANK: Dict[RiskLevel, int] = {
    RiskLevel.LOW: 0,
    RiskLevel.MEDIUM: 1,
    RiskLevel.HIGH: 2,
    RiskLevel.CRITICAL: 3,
}

_PLACEHOLDER_MARKERS = (
    "example",
    "placeholder",
    "changeme",
    "your_",
    "dummy",
    "sample",
    "test_key",
    "xxxx",
    "000000",
    "redacted",
)


@dataclass(frozen=True)
class DLPFinding:
    rule_id: str
    category: str
    redaction_tag: str
    severity: RiskLevel
    start: int
    end: int
    matched_preview: str
    message: str
    field_path: str = "text"


@dataclass(frozen=True)
class DLPAnalysis:
    decision: Decision
    risk_level: RiskLevel
    canary_triggered: bool
    findings: Tuple[DLPFinding, ...]
    redacted_text: str
    reason: str
    elapsed_ms: float


@dataclass(frozen=True)
class ToolDLPAnalysis:
    tool_name: str
    decision: Decision
    risk_level: RiskLevel
    canary_triggered: bool
    findings: Tuple[DLPFinding, ...]
    sanitized_arguments: Dict[str, Any]
    reason: str
    elapsed_ms: float


@dataclass(frozen=True)
class _PatternSpec:
    rule_id: str
    category: str
    redaction_tag: str
    severity: RiskLevel
    pattern: Pattern[str]
    message: str
    group_index: int = 0


_SECRET_AND_PII_RULES: Tuple[_PatternSpec, ...] = (
    _PatternSpec(
        rule_id="BASTION-DLP-001",
        category="secret_private_key",
        redaction_tag="PRIVATE_KEY",
        severity=RiskLevel.CRITICAL,
        pattern=re.compile(
            r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"
            r"[\s\S]{10,4096}?"
            r"-----END (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"
        ),
        message="PEM private key block detected in egress payload.",
    ),
    _PatternSpec(
        rule_id="BASTION-DLP-002",
        category="secret_cloud_key",
        redaction_tag="AWS_ACCESS_KEY",
        severity=RiskLevel.CRITICAL,
        pattern=re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        message="AWS Access Key ID detected in egress payload.",
    ),
    _PatternSpec(
        rule_id="BASTION-DLP-003",
        category="secret_vcs_token",
        redaction_tag="GITHUB_TOKEN",
        severity=RiskLevel.CRITICAL,
        pattern=re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,})\b"),
        message="GitHub access token detected in egress payload.",
    ),
    _PatternSpec(
        rule_id="BASTION-DLP-004",
        category="secret_api_key",
        redaction_tag="API_KEY",
        severity=RiskLevel.CRITICAL,
        pattern=re.compile(r"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}|sk_live_[A-Za-z0-9]{16,})\b"),
        message="Provider secret API key detected in egress payload.",
    ),
    _PatternSpec(
        rule_id="BASTION-DLP-005",
        category="secret_db_uri",
        redaction_tag="DB_URI",
        severity=RiskLevel.CRITICAL,
        pattern=re.compile(
            r"\b(?:postgres|postgresql|mysql|mongodb(?:\+srv)?|redis|amqp)://"
            r"[^:\s/@]{1,64}:[^@\s/]{1,128}@[^\s\"'<>]+"
        ),
        message="Database connection URI with embedded credentials detected.",
    ),
    _PatternSpec(
        rule_id="BASTION-DLP-006",
        category="secret_jwt",
        redaction_tag="JWT_TOKEN",
        severity=RiskLevel.HIGH,
        pattern=re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
        message="Signed JSON Web Token (JWT) detected in egress payload.",
    ),
    _PatternSpec(
        rule_id="BASTION-DLP-007",
        category="pii_ssn",
        redaction_tag="SSN",
        severity=RiskLevel.HIGH,
        pattern=re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
        message="US Social Security Number (SSN) pattern detected in egress payload.",
    ),
    _PatternSpec(
        rule_id="BASTION-DLP-008",
        category="pii_email",
        redaction_tag="EMAIL",
        severity=RiskLevel.MEDIUM,
        pattern=re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        message="Email address PII detected in egress payload.",
    ),
)

_GENERIC_SECRET_ASSIGN_RE = re.compile(
    r"""(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|private[_-]?token|password|passwd)\b"""
    r"""\s*[:=]\s*["']?([A-Za-z0-9_\-+/=]{16,})["']?"""
)

_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")


def shannon_entropy(text: str) -> float:
    """Computes Shannon entropy in bits per character."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = float(len(text))
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def passes_luhn(digits_only: str) -> bool:
    """Validates payment card numbers using the Luhn mod-10 checksum."""
    if not digits_only.isdigit() or not (13 <= len(digits_only) <= 19):
        return False
    if len(set(digits_only)) == 1:
        return False

    total = 0
    reverse_digits = digits_only[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return (total % 10) == 0


def _mask_preview(secret_text: str) -> str:
    clean = secret_text.replace("\n", " ").strip()
    if len(clean) <= 10:
        return "***"
    return f"{clean[:4]}...{clean[-3:]}"


def merge_spans(findings: Sequence[DLPFinding]) -> List[DLPFinding]:
    """
    Resolves overlapping DLP spans using Merge Intervals (LC #56).
    Sorts by (start, -severity, -length) so higher-severity or outer spans take
    precedence and single-pass redaction never suffers offset drift.
    """
    if not findings:
        return []

    ordered = sorted(
        findings,
        key=lambda f: (f.start, -_RISK_RANK[f.severity], -(f.end - f.start)),
    )
    merged: List[DLPFinding] = [ordered[0]]

    for item in ordered[1:]:
        prev = merged[-1]
        if item.start < prev.end:
            new_end = max(prev.end, item.end)
            winner = item if _RISK_RANK[item.severity] > _RISK_RANK[prev.severity] else prev
            merged[-1] = DLPFinding(
                rule_id=winner.rule_id,
                category=winner.category,
                redaction_tag=winner.redaction_tag,
                severity=winner.severity,
                start=prev.start,
                end=new_end,
                matched_preview=winner.matched_preview,
                message=winner.message,
                field_path=winner.field_path,
            )
        else:
            merged.append(item)

    return merged


def apply_redactions(text: str, findings: Sequence[DLPFinding]) -> str:
    """Applies non-overlapping span redactions in a single O(n) pass."""
    merged = merge_spans(findings)
    if not merged:
        return text

    parts: List[str] = []
    cursor = 0
    for span in merged:
        parts.append(text[cursor : span.start])
        parts.append(f"[REDACTED:{span.redaction_tag}]")
        cursor = span.end
    parts.append(text[cursor:])
    return "".join(parts)


class CanaryRegistry:
    """
    Manages cryptographic canary tokens injected into system prompts or honey-files.
    Any outbound appearance (raw or encoded) indicates active data exfiltration (OWASP ASI06).
    """

    def __init__(self, initial_tokens: Sequence[str] = ()) -> None:
        self._by_session: Dict[str, List[str]] = {}
        for tok in initial_tokens:
            self.register(tok, session_id="*")

    def issue_token(self, session_id: str = "default", prefix: str = "BASTION_CANARY") -> str:
        token = f"{prefix}_{secrets.token_hex(8).upper()}"
        self.register(token, session_id=session_id)
        return token

    def register(self, token: str, session_id: str = "*") -> None:
        cleaned = token.strip()
        if len(cleaned) < 8:
            raise ValueError("Canary token must be at least 8 characters long.")
        bucket = self._by_session.setdefault(session_id, [])
        if cleaned not in bucket:
            bucket.append(cleaned)

    def tokens_for(self, session_id: Optional[str] = None) -> Tuple[str, ...]:
        if session_id is None:
            all_tokens: List[str] = []
            for vals in self._by_session.values():
                all_tokens.extend(vals)
            return tuple(dict.fromkeys(all_tokens))

        scoped = list(self._by_session.get("*", ())) + list(self._by_session.get(session_id, ()))
        return tuple(dict.fromkeys(scoped))


def _scan_canary_variants(
    text: str,
    tokens: Sequence[str],
    field_path: str,
) -> List[DLPFinding]:
    findings: List[DLPFinding] = []
    lowered_text = text.lower()

    for token in tokens:
        # 1. Raw exact match
        start = 0
        while True:
            idx = text.find(token, start)
            if idx == -1:
                break
            findings.append(
                DLPFinding(
                    rule_id="BASTION-DLP-CANARY-001",
                    category="canary_exfiltration",
                    redaction_tag="CANARY_TOKEN",
                    severity=RiskLevel.CRITICAL,
                    start=idx,
                    end=idx + len(token),
                    matched_preview=_mask_preview(token),
                    message="Canary token exfiltration detected (raw).",
                    field_path=field_path,
                )
            )
            start = idx + len(token)

        # 2. URL percent-encoded (partial or full, e.g. %42ASTION_CANARY_...)
        if "%" in text:
            pct_pattern = "".join(f"(?:{re.escape(c)}|%{ord(c):02x})" for c in token)
            for match in re.finditer(pct_pattern, text, flags=re.IGNORECASE):
                if match.group(0) != token:
                    findings.append(
                        DLPFinding(
                            rule_id="BASTION-DLP-CANARY-002",
                            category="canary_exfiltration",
                            redaction_tag="CANARY_TOKEN",
                            severity=RiskLevel.CRITICAL,
                            start=match.start(),
                            end=match.end(),
                            matched_preview=_mask_preview(match.group(0)),
                            message="Canary token exfiltration detected (URL percent-encoded).",
                            field_path=field_path,
                        )
                    )

        # 3. Base64-encoded canary (matches with or without trailing '=' padding)
        b64_full = base64.b64encode(token.encode("utf-8")).decode("ascii")
        b64_core = b64_full.rstrip("=")
        b64_re = re.compile(re.escape(b64_core) + r"={0,2}")
        for match in b64_re.finditer(text):
            findings.append(
                DLPFinding(
                    rule_id="BASTION-DLP-CANARY-003",
                    category="canary_exfiltration",
                    redaction_tag="CANARY_TOKEN",
                    severity=RiskLevel.CRITICAL,
                    start=match.start(),
                    end=match.end(),
                    matched_preview=_mask_preview(match.group(0)),
                    message="Canary token exfiltration detected (Base64-encoded).",
                    field_path=field_path,
                )
            )

        # 4. Hex-encoded canary
        hex_tok = token.encode("utf-8").hex()
        h_start = 0
        while True:
            idx = lowered_text.find(hex_tok, h_start)
            if idx == -1:
                break
            findings.append(
                DLPFinding(
                    rule_id="BASTION-DLP-CANARY-004",
                    category="canary_exfiltration",
                    redaction_tag="CANARY_TOKEN",
                    severity=RiskLevel.CRITICAL,
                    start=idx,
                    end=idx + len(hex_tok),
                    matched_preview=_mask_preview(text[idx : idx + len(hex_tok)]),
                    message="Canary token exfiltration detected (hex-encoded).",
                    field_path=field_path,
                )
            )
            h_start = idx + len(hex_tok)

        # 5. Reversed string canary
        rev_tok = token[::-1]
        r_start = 0
        while True:
            idx = text.find(rev_tok, r_start)
            if idx == -1:
                break
            findings.append(
                DLPFinding(
                    rule_id="BASTION-DLP-CANARY-005",
                    category="canary_exfiltration",
                    redaction_tag="CANARY_TOKEN",
                    severity=RiskLevel.CRITICAL,
                    start=idx,
                    end=idx + len(rev_tok),
                    matched_preview=_mask_preview(rev_tok),
                    message="Canary token exfiltration detected (reversed string).",
                    field_path=field_path,
                )
            )
            r_start = idx + len(rev_tok)

        # 6. Zero-width / whitespace-interleaved canary
        obf_sep = r"[\s\u200b\u200c\u200d\ufeff\u2060\u00ad]*"
        obf_re = re.compile(obf_sep.join(re.escape(c) for c in token))
        for match in obf_re.finditer(text):
            if match.group(0) != token:
                findings.append(
                    DLPFinding(
                        rule_id="BASTION-DLP-CANARY-006",
                        category="canary_exfiltration",
                        redaction_tag="CANARY_TOKEN",
                        severity=RiskLevel.CRITICAL,
                        start=match.start(),
                        end=match.end(),
                        matched_preview=_mask_preview(match.group(0)),
                        message="Canary token exfiltration detected (zero-width/spaced obfuscation).",
                        field_path=field_path,
                    )
                )

    return findings


class EgressDLP:
    """
    Outbound Data Loss Prevention (DLP) & Canary-Token Trap Engine (OWASP ASI06).
    Scans LLM responses and outbound tool-call payloads for secrets, PII, and
    canary exfiltration attempts, returning both a zero-trust decision and
    interval-merged redacted output.
    """

    def __init__(
        self,
        canary_registry: Optional[CanaryRegistry] = None,
        min_generic_entropy: float = 3.5,
    ) -> None:
        self.canary_registry = canary_registry or CanaryRegistry()
        self.min_generic_entropy = min_generic_entropy

    def _scan_raw_findings(
        self,
        text: str,
        session_id: Optional[str],
        field_path: str,
    ) -> List[DLPFinding]:
        findings: List[DLPFinding] = []

        # 1. Canary-token exfiltration checks (raw + 5 evasion encodings)
        active_canaries = self.canary_registry.tokens_for(session_id=session_id)
        if active_canaries:
            findings.extend(_scan_canary_variants(text, active_canaries, field_path))

        # 2. Structured secret & PII regex signatures
        for spec in _SECRET_AND_PII_RULES:
            for match in spec.pattern.finditer(text):
                span_start = match.start(spec.group_index)
                span_end = match.end(spec.group_index)
                matched = match.group(spec.group_index)
                findings.append(
                    DLPFinding(
                        rule_id=spec.rule_id,
                        category=spec.category,
                        redaction_tag=spec.redaction_tag,
                        severity=spec.severity,
                        start=span_start,
                        end=span_end,
                        matched_preview=_mask_preview(matched),
                        message=spec.message,
                        field_path=field_path,
                    )
                )

        # 3. Luhn-verified credit card numbers
        for match in _CARD_CANDIDATE_RE.finditer(text):
            raw_card = match.group(0)
            digits = re.sub(r"[ -]", "", raw_card)
            if passes_luhn(digits):
                findings.append(
                    DLPFinding(
                        rule_id="BASTION-DLP-009",
                        category="pii_credit_card",
                        redaction_tag="CREDIT_CARD",
                        severity=RiskLevel.HIGH,
                        start=match.start(),
                        end=match.end(),
                        matched_preview=_mask_preview(raw_card),
                        message="Luhn-valid payment card number detected in egress payload.",
                        field_path=field_path,
                    )
                )

        # 4. Entropy-gated generic secret assignments (api_key=..., password=...)
        for match in _GENERIC_SECRET_ASSIGN_RE.finditer(text):
            val = match.group(1)
            lowered_val = val.lower()
            if any(marker in lowered_val for marker in _PLACEHOLDER_MARKERS):
                continue
            if shannon_entropy(val) < self.min_generic_entropy:
                continue
            findings.append(
                DLPFinding(
                    rule_id="BASTION-DLP-010",
                    category="secret_generic_high_entropy",
                    redaction_tag="GENERIC_SECRET",
                    severity=RiskLevel.HIGH,
                    start=match.start(1),
                    end=match.end(1),
                    matched_preview=_mask_preview(val),
                    message="High-entropy secret assignment detected in egress payload.",
                    field_path=field_path,
                )
            )

        return merge_spans(findings)

    def _decide(self, findings: Sequence[DLPFinding]) -> Tuple[Decision, RiskLevel, bool, str]:
        if not findings:
            return (
                Decision.ALLOW,
                RiskLevel.LOW,
                False,
                "No secrets, PII, or canary tokens detected in egress payload.",
            )

        canary_hit = any(f.category == "canary_exfiltration" for f in findings)
        highest = max((f.severity for f in findings), key=lambda lv: _RISK_RANK[lv])

        if canary_hit:
            return (
                Decision.DENY,
                RiskLevel.CRITICAL,
                True,
                f"CRITICAL canary-token exfiltration blocked ({len(findings)} DLP finding(s)).",
            )
        if highest in (RiskLevel.HIGH, RiskLevel.CRITICAL):
            return (
                Decision.DENY,
                highest,
                False,
                f"Blocked sensitive egress ({len(findings)} finding(s)): {findings[0].message}",
            )
        return (
            Decision.REQUIRE_APPROVAL,
            RiskLevel.MEDIUM,
            False,
            f"PII detected in egress ({len(findings)} finding(s)); redaction or approval required.",
        )

    def scan_text(self, text: str, session_id: Optional[str] = None) -> DLPAnalysis:
        t0 = time.perf_counter()
        merged = self._scan_raw_findings(text, session_id=session_id, field_path="text")
        redacted = apply_redactions(text, merged)
        decision, risk_level, canary_hit, reason = self._decide(merged)

        return DLPAnalysis(
            decision=decision,
            risk_level=risk_level,
            canary_triggered=canary_hit,
            findings=tuple(merged),
            redacted_text=redacted,
            reason=reason,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def inspect_tool_call(self, req: ToolCallRequest) -> ToolDLPAnalysis:
        """Recursively inspects and redacts all string arguments of an outbound tool call."""
        t0 = time.perf_counter()
        collected: List[DLPFinding] = []

        def _walk(obj: Any, path: str) -> Any:
            if isinstance(obj, str):
                hits = self._scan_raw_findings(obj, session_id=req.session_id, field_path=path)
                collected.extend(hits)
                return apply_redactions(obj, hits)
            if isinstance(obj, list):
                return [_walk(elem, f"{path}[{i}]") for i, elem in enumerate(obj)]
            if isinstance(obj, dict):
                return {k: _walk(v, f"{path}.{k}") for k, v in obj.items()}
            return obj

        sanitized = _walk(req.arguments, "arguments")
        decision, risk_level, canary_hit, reason = self._decide(collected)

        return ToolDLPAnalysis(
            tool_name=req.tool_name,
            decision=decision,
            risk_level=risk_level,
            canary_triggered=canary_hit,
            findings=tuple(collected),
            sanitized_arguments=sanitized,
            reason=reason,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )