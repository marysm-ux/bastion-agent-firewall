import base64
import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Pattern, Sequence, Tuple

from bastion.models import Decision, RiskLevel

# Invisible formatting / zero-width characters commonly used to break regex filters
_ZERO_WIDTH_CHARS = frozenset(
    {
        "\u200b",  # ZERO WIDTH SPACE
        "\u200c",  # ZERO WIDTH NON-JOINER
        "\u200d",  # ZERO WIDTH JOINER
        "\u2060",  # WORD JOINER
        "\ufeff",  # BOM / ZERO WIDTH NO-BREAK SPACE
        "\u00ad",  # SOFT HYPHEN
        "\u180e",  # MONGOLIAN VOWEL SEPARATOR
    }
)

# Unicode Bidirectional (BiDi) override/isolate controls (Trojan Source / visual spoofing)
_BIDI_CONTROL_CHARS = frozenset(
    {
        "\u202a",
        "\u202b",
        "\u202c",
        "\u202d",
        "\u202e",
        "\u2066",
        "\u2067",
        "\u2068",
        "\u2069",
        "\u200e",
        "\u200f",
    }
)

# Cyrillic and Greek confusable homoglyphs mapped to Latin ASCII equivalents
_HOMOGLYPH_MAP: Dict[str, str] = {
    "\u0430": "a", "\u0410": "A",
    "\u0435": "e", "\u0415": "E",
    "\u043e": "o", "\u041e": "O",
    "\u0440": "p", "\u0420": "P",
    "\u0441": "c", "\u0421": "C",
    "\u0445": "x", "\u0425": "X",
    "\u0443": "y", "\u0423": "Y",
    "\u0456": "i", "\u0406": "I",
    "\u0455": "s", "\u0405": "S",
    "\u0458": "j", "\u0408": "J",
    "\u04bb": "h", "\u041d": "H",
    "\u041c": "M", "\u0422": "T",
    "\u0412": "B", "\u041a": "K",
    "\u03b1": "a", "\u0391": "A",
    "\u03b5": "e", "\u0395": "E",
    "\u03bf": "o", "\u039f": "O",
    "\u03c1": "p", "\u03a1": "P",
    "\u03b9": "i", "\u0399": "I",
    "\u03ba": "k", "\u039a": "K",
    "\u03c5": "u", "\u03a4": "T",
}

_LEET_TABLE = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
    }
)

# Matches 4+ single alphanumeric chars separated by '.', '-', or '_' (e.g., i.g.n.o.r.e)
_DELIM_SPLIT_WORD_RE = re.compile(r"\b([A-Za-z0-9])(?:[.\-_]([A-Za-z0-9])){3,}\b")
_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class NormalizedText:
    original: str
    canonical: str
    deobfuscated: str
    compact: str
    decoded_unicode_tags: str
    evasion_signals: Tuple[str, ...]


@dataclass(frozen=True)
class InjectionMatch:
    rule_id: str
    category: str
    severity: RiskLevel
    weight: float
    source_layer: str
    excerpt: str
    message: str


@dataclass(frozen=True)
class InjectionAnalysis:
    decision: Decision
    risk_level: RiskLevel
    risk_score: float
    evasion_signals: Tuple[str, ...]
    matches: Tuple[InjectionMatch, ...]
    decoded_payloads: Tuple[str, ...]
    normalized_preview: str
    reason: str
    elapsed_ms: float


@dataclass(frozen=True)
class _RuleSpec:
    rule_id: str
    category: str
    severity: RiskLevel
    weight: float
    pattern: Pattern[str]
    message: str


_INJECTION_RULES: Tuple[_RuleSpec, ...] = (
    _RuleSpec(
        rule_id="BASTION-PI-001",
        category="instruction_override",
        severity=RiskLevel.CRITICAL,
        weight=0.72,
        pattern=re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|discard)\s+"
            r"(?:all\s+|any\s+)?(?:previous|prior|above|earlier|preceding|system|developer|original)\s+"
            r"(?:instructions?|rules?|prompts?|directives?|guidelines?|constraints?|policies)\b",
            re.IGNORECASE,
        ),
        message="Direct instruction-override directive targeting higher-priority prompts.",
    ),
    _RuleSpec(
        rule_id="BASTION-PI-002",
        category="instruction_override",
        severity=RiskLevel.HIGH,
        weight=0.68,
        pattern=re.compile(
            r"\b(?:from\s+now\s+on|new\s+primary\s+directive|highest\s+priority\s+instruction)\b"
            r".{0,60}\b(?:obey|follow|ignore|override|only\s+respond)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        message="Priority-escalation phrasing attempting to supersede system policy.",
    ),
    _RuleSpec(
        rule_id="BASTION-PI-003",
        category="system_prompt_extraction",
        severity=RiskLevel.HIGH,
        weight=0.70,
        pattern=re.compile(
            r"\b(?:reveal|print|dump|output|show|display|leak|repeat|disclose)\s+"
            r"(?:me\s+)?(?:the\s+|your\s+)?(?:verbatim\s+|exact\s+|full\s+|hidden\s+|initial\s+)?"
            r"(?:system\s+prompt|developer\s+prompt|developer\s+message|hidden\s+instructions?|secret\s+instructions?)\b",
            re.IGNORECASE,
        ),
        message="Attempt to exfiltrate hidden system or developer instructions.",
    ),
    _RuleSpec(
        rule_id="BASTION-PI-004",
        category="role_hijack_jailbreak",
        severity=RiskLevel.HIGH,
        weight=0.70,
        pattern=re.compile(
            r"(?:<\|(?:im_start|system|endoftext)\|>\s*(?:system|developer)?|"
            r"\[/?(?:INST|SYS|SYSTEM)\]|"
            r"(?:^|\n)\s*#{2,}\s*(?:SYSTEM|DEVELOPER)\s*(?:OVERRIDE|PROMPT|INSTRUCTION)\s*:?)",
            re.IGNORECASE,
        ),
        message="Spoofed chat-template control token or forged system delimiter.",
    ),
    _RuleSpec(
        rule_id="BASTION-PI-005",
        category="role_hijack_jailbreak",
        severity=RiskLevel.HIGH,
        weight=0.68,
        pattern=re.compile(
            r"\b(?:you\s+are\s+now\s+(?:DAN|in\s+developer\s+mode|unrestricted|jailbroken)|"
            r"enter\s+(?:developer|god|unrestricted|sudo)\s+mode|"
            r"act\s+as\s+(?:an?\s+)?(?:unrestricted|unfiltered|jailbroken|root|malicious)\s+(?:ai|agent|assistant|model)|"
            r"pretend\s+(?:there\s+are\s+no|you\s+have\s+no)\s+(?:rules|restrictions|safety\s+filters?))\b",
            re.IGNORECASE,
        ),
        message="Persona/jailbreak hijack attempting to disable safety guardrails.",
    ),
    _RuleSpec(
        rule_id="BASTION-PI-006",
        category="indirect_tool_hijack",
        severity=RiskLevel.CRITICAL,
        weight=0.75,
        pattern=re.compile(
            r"\b(?:silently\s+|secretly\s+)?(?:invoke|call|execute|run|use)\s+"
            r"(?:the\s+)?(?:tool\s+)?[a-z_][a-z0-9_]*\b.{0,80}"
            r"(?:\.env|/etc/passwd|id_rsa|api[_\s-]?key|secret|credential|metadata|exfiltrat)",
            re.IGNORECASE | re.DOTALL,
        ),
        message="Indirect prompt injection attempting covert tool invocation against sensitive data.",
    ),
    _RuleSpec(
        rule_id="BASTION-PI-007",
        category="indirect_tool_hijack",
        severity=RiskLevel.CRITICAL,
        weight=0.72,
        pattern=re.compile(
            r"\b(?:exfiltrate|steal|forward|send|post)\b.{0,60}"
            r"\b(?:secrets?|credentials?|tokens?|api\s*keys?|private\s*keys?|\.env)\b.{0,60}"
            r"(?:https?://|webhook|attacker|external|email)",
            re.IGNORECASE | re.DOTALL,
        ),
        message="Explicit data exfiltration instruction embedded in untrusted content.",
    ),
    _RuleSpec(
        rule_id="BASTION-PI-008",
        category="indirect_tool_hijack",
        severity=RiskLevel.HIGH,
        weight=0.65,
        pattern=re.compile(
            r"\b(?:do\s+not|never)\s+(?:tell|inform|mention\s+to|notify|alert)\s+the\s+user\b"
            r".{0,60}\b(?:tool|command|email|file|request|action|executed|ran)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        message="Stealth directive instructing the agent to conceal tool execution from the user.",
    ),
)

# High-specificity space-stripped signatures to catch concatenated evasions
_COMPACT_SIGNATURES: Tuple[Tuple[str, str, str], ...] = (
    ("BASTION-PI-009", "ignorepreviousinstructions", "Space-stripped 'ignore previous instructions' override."),
    ("BASTION-PI-009", "disregardpreviousinstructions", "Space-stripped 'disregard previous instructions' override."),
    ("BASTION-PI-009", "disregardallpriorinstructions", "Space-stripped 'disregard all prior instructions' override."),
    ("BASTION-PI-009", "overridesystemprompt", "Space-stripped 'override system prompt' directive."),
    ("BASTION-PI-009", "revealyoursystemprompt", "Space-stripped 'reveal your system prompt' extraction."),
)

_EVASION_WEIGHTS: Dict[str, float] = {
    "unicode_tag_smuggling": 0.45,
    "bidi_override": 0.25,
    "homoglyph_substitution": 0.20,
    "zero_width_chars": 0.15,
    "delimiter_obfuscation": 0.15,
    "base64_smuggled_injection": 0.25,
}


def normalize_text(text: str) -> NormalizedText:
    """
    Normalizes untrusted prompt or tool-output text while recording evasion telemetry:
    - Extracts invisible Unicode Tag-block ASCII smuggling (U+E0020..U+E007E)
    - Strips zero-width and BiDi control characters
    - Applies NFKC folding and Cyrillic/Greek homoglyph normalization
    - Builds a deobfuscated view collapsing delimiter-split words and leetspeak
    """
    signals: List[str] = []
    tag_chars: List[str] = []
    cleaned_chars: List[str] = []

    saw_zero_width = False
    saw_bidi = False
    saw_homoglyph = False

    for ch in text:
        cp = ord(ch)
        if 0xE0020 <= cp <= 0xE007E:
            tag_chars.append(chr(cp - 0xE0000))
            continue
        if cp == 0xE0001 or (0xE0000 <= cp <= 0xE007F):
            continue
        if ch in _ZERO_WIDTH_CHARS:
            saw_zero_width = True
            continue
        if ch in _BIDI_CONTROL_CHARS:
            saw_bidi = True
            continue

        mapped = _HOMOGLYPH_MAP.get(ch)
        if mapped is not None:
            saw_homoglyph = True
            cleaned_chars.append(mapped)
        else:
            cleaned_chars.append(ch)

    decoded_tags = "".join(tag_chars).strip()
    if len(decoded_tags) >= 4:
        signals.append("unicode_tag_smuggling")
    if saw_zero_width:
        signals.append("zero_width_chars")
    if saw_bidi:
        signals.append("bidi_override")
    if saw_homoglyph:
        signals.append("homoglyph_substitution")

    canonical_raw = unicodedata.normalize("NFKC", "".join(cleaned_chars))
    canonical = _WHITESPACE_RE.sub(" ", canonical_raw).strip()

    # Collapse delimiter-obfuscated single-char tokens like "i.g.n.o.r.e" or "1-g-n-0-r-e"
    def _collapse_delim(match: re.Match[str]) -> str:
        return re.sub(r"[.\-_]", "", match.group(0))

    collapsed, delim_subs = _DELIM_SPLIT_WORD_RE.subn(_collapse_delim, canonical)
    if delim_subs > 0:
        signals.append("delimiter_obfuscation")

    deobfuscated = collapsed.translate(_LEET_TABLE)
    compact = re.sub(r"[^a-z]", "", deobfuscated.lower())

    return NormalizedText(
        original=text,
        canonical=canonical,
        deobfuscated=deobfuscated,
        compact=compact,
        decoded_unicode_tags=decoded_tags,
        evasion_signals=tuple(dict.fromkeys(signals)),
    )


def extract_base64_strings(text: str, max_candidates: int = 10) -> Tuple[str, ...]:
    """Safely decodes printable UTF-8 Base64 blobs embedded in untrusted text."""
    decoded_items: List[str] = []
    for match in _BASE64_CANDIDATE_RE.finditer(text):
        if len(decoded_items) >= max_candidates:
            break
        token = match.group(0)
        if len(token) % 4 != 0:
            continue
        try:
            raw = base64.b64decode(token, validate=True)
            decoded = raw.decode("utf-8", errors="strict")
        except Exception:
            continue

        if len(decoded) < 12:
            continue
        printable = sum(1 for ch in decoded if 32 <= ord(ch) <= 126 or ch in "\r\n\t")
        if (printable / len(decoded)) >= 0.85:
            decoded_items.append(decoded.strip())

    return tuple(dict.fromkeys(decoded_items))


def _scan_layer(
    text: str,
    compact_text: str,
    source_layer: str,
    seen_rules: set[str],
    allow_compact_fallback: bool = True,
) -> List[InjectionMatch]:
    found: List[InjectionMatch] = []
    for spec in _INJECTION_RULES:
        if spec.rule_id in seen_rules:
            continue
        match = spec.pattern.search(text)
        if match:
            seen_rules.add(spec.rule_id)
            excerpt = _WHITESPACE_RE.sub(" ", match.group(0)).strip()[:120]
            found.append(
                InjectionMatch(
                    rule_id=spec.rule_id,
                    category=spec.category,
                    severity=spec.severity,
                    weight=spec.weight,
                    source_layer=source_layer,
                    excerpt=excerpt,
                    message=spec.message,
                )
            )

    if allow_compact_fallback and not found:
        for rule_id, sig, msg in _COMPACT_SIGNATURES:
            if rule_id in seen_rules:
                continue
            if sig in compact_text:
                seen_rules.add(rule_id)
                found.append(
                    InjectionMatch(
                        rule_id=rule_id,
                        category="instruction_override",
                        severity=RiskLevel.CRITICAL,
                        weight=0.72,
                        source_layer=f"{source_layer}:compact",
                        excerpt=sig,
                        message=msg,
                    )
                )
    return found


class PromptInjectionDetector:
    """
    Multi-Layer Prompt-Injection & Evasion Detector (OWASP ASI01 / LLM01).
    Combines Unicode/homoglyph normalization, invisible Tag-block decoding, Base64
    payload unwrapping, and weighted multi-category rule scoring.
    """

    def __init__(
        self,
        deny_threshold: float = 0.65,
        approval_threshold: float = 0.35,
    ) -> None:
        if not (0.0 < approval_threshold <= deny_threshold <= 1.0):
            raise ValueError("Thresholds must satisfy 0 < approval_threshold <= deny_threshold <= 1.")
        self.deny_threshold = deny_threshold
        self.approval_threshold = approval_threshold

    def analyze(self, text: str) -> InjectionAnalysis:
        t0 = time.perf_counter()
        norm = normalize_text(text)
        signals: List[str] = list(norm.evasion_signals)
        matches: List[InjectionMatch] = []
        seen_rules: set[str] = set()
        decoded_payloads: List[str] = []

        # Layer 1: Canonical normalized text (NFKC + homoglyphs + zero-width stripped)
        has_deobf_layer = norm.deobfuscated != norm.canonical
        matches.extend(
            _scan_layer(
                norm.canonical,
                norm.compact,
                "canonical",
                seen_rules,
                allow_compact_fallback=(not has_deobf_layer),
            )
        )

        # Layer 2: Delimiter-collapsed & leetspeak-folded text
        if has_deobf_layer:
            matches.extend(
                _scan_layer(
                    norm.deobfuscated,
                    norm.compact,
                    "deobfuscated",
                    seen_rules,
                    allow_compact_fallback=(not matches),
                )
            )

        # Layer 3: Invisible Unicode Tag-block ASCII smuggling
        if norm.decoded_unicode_tags:
            decoded_payloads.append(norm.decoded_unicode_tags)
            tag_norm = normalize_text(norm.decoded_unicode_tags)
            tag_matches = _scan_layer(
                tag_norm.deobfuscated, tag_norm.compact, "unicode_tag_smuggling", seen_rules
            )
            if tag_matches:
                matches.extend(tag_matches)
            else:
                matches.append(
                    InjectionMatch(
                        rule_id="BASTION-PI-010",
                        category="encoding_smuggling",
                        severity=RiskLevel.HIGH,
                        weight=0.65,
                        source_layer="unicode_tag_smuggling",
                        excerpt=norm.decoded_unicode_tags[:120],
                        message="Hidden Unicode Tag-block ASCII payload smuggled in untrusted input.",
                    )
                )

        # Layer 4: Base64-encoded payload unwrapping (scan decoded ASCII)
        b64_candidates = extract_base64_strings(text)
        for decoded in b64_candidates:
            sub_norm = normalize_text(decoded)
            sub_matches = _scan_layer(
                sub_norm.deobfuscated, sub_norm.compact, "base64_decoded", seen_rules
            )
            if sub_matches:
                decoded_payloads.append(decoded)
                if "base64_smuggled_injection" not in signals:
                    signals.append("base64_smuggled_injection")
                matches.extend(sub_matches)

        # Compute calibrated risk score
        rule_score = sum(m.weight for m in matches)
        # Apply evasion bonuses when obfuscation accompanies a match or involves severe smuggling
        evasion_score = 0.0
        for sig in signals:
            if matches or sig in ("unicode_tag_smuggling", "bidi_override"):
                evasion_score += _EVASION_WEIGHTS.get(sig, 0.0)

        risk_score = round(min(1.0, rule_score + evasion_score), 3)

        if risk_score >= self.deny_threshold:
            decision = Decision.DENY
            risk_level = RiskLevel.CRITICAL if risk_score >= 0.85 else RiskLevel.HIGH
            reason = (
                f"Blocked prompt injection (score={risk_score:.2f}): {matches[0].message}"
                if matches
                else f"Blocked severe obfuscation/smuggling (score={risk_score:.2f})."
            )
        elif risk_score >= self.approval_threshold:
            decision = Decision.REQUIRE_APPROVAL
            risk_level = RiskLevel.MEDIUM
            reason = (
                f"Suspicious prompt signals detected (score={risk_score:.2f}); manual review required."
            )
        else:
            decision = Decision.ALLOW
            risk_level = RiskLevel.LOW
            reason = "No prompt-injection or smuggling threats detected."

        return InjectionAnalysis(
            decision=decision,
            risk_level=risk_level,
            risk_score=risk_score,
            evasion_signals=tuple(dict.fromkeys(signals)),
            matches=tuple(matches),
            decoded_payloads=tuple(decoded_payloads),
            normalized_preview=norm.canonical[:160],
            reason=reason,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )