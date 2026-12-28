import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from bastion import __version__
from bastion.dlp import CanaryRegistry, EgressDLP
from bastion.injection import PromptInjectionDetector
from bastion.models import Decision, ToolCallRequest
from bastion.policy import PolicyEngine, default_zero_trust_policy, load_policy_from_yaml


def _serialize_eval(ev) -> Dict[str, Any]:
    return {
        "tool_name": ev.tool_name,
        "agent_role": ev.agent_role,
        "decision": ev.decision.value,
        "risk_level": ev.risk_level.value,
        "reason": ev.reason,
        "elapsed_ms": ev.elapsed_ms,
        "violations": [
            {
                **asdict(v),
                "severity": v.severity.value,
            }
            for v in ev.violations
        ],
    }


def _serialize_injection(analysis) -> Dict[str, Any]:
    return {
        "decision": analysis.decision.value,
        "risk_level": analysis.risk_level.value,
        "risk_score": analysis.risk_score,
        "evasion_signals": list(analysis.evasion_signals),
        "decoded_payloads": list(analysis.decoded_payloads),
        "normalized_preview": analysis.normalized_preview,
        "reason": analysis.reason,
        "elapsed_ms": analysis.elapsed_ms,
        "matches": [
            {
                **asdict(m),
                "severity": m.severity.value,
            }
            for m in analysis.matches
        ],
    }


def _serialize_dlp(analysis) -> Dict[str, Any]:
    return {
        "decision": analysis.decision.value,
        "risk_level": analysis.risk_level.value,
        "canary_triggered": analysis.canary_triggered,
        "redacted_text": analysis.redacted_text,
        "reason": analysis.reason,
        "elapsed_ms": analysis.elapsed_ms,
        "findings": [
            {
                **asdict(f),
                "severity": f.severity.value,
            }
            for f in analysis.findings
        ],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bastion",
        description="Bastion — Zero-Trust Runtime Security Firewall for Agentic AI",
    )
    parser.add_argument("--version", action="version", version=f"bastion {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    eval_cmd = sub.add_parser(
        "evaluate",
        help="Evaluate a single tool call or JSON batch file against a zero-trust policy.",
    )
    eval_cmd.add_argument("--policy", type=Path, default=None, help="Optional YAML policy path.")
    eval_cmd.add_argument("--tool", type=str, default=None, help="Tool name for single evaluation.")
    eval_cmd.add_argument("--role", type=str, default="assistant", help="Caller agent role (default: assistant).")
    eval_cmd.add_argument(
        "--args",
        type=str,
        default="{}",
        help="JSON object of tool arguments for single evaluation.",
    )
    eval_cmd.add_argument(
        "--batch-json",
        type=Path,
        default=None,
        help="Path to JSON file containing a list of tool call request objects.",
    )
    eval_cmd.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path.")
    eval_cmd.add_argument(
        "--fail-on-deny",
        action="store_true",
        help="Return exit code 1 if any evaluated tool call is DENIED.",
    )

    inspect_cmd = sub.add_parser(
        "inspect",
        help="Inspect untrusted prompt or tool-output text for prompt injection and Unicode/Base64 evasion.",
    )
    inspect_cmd.add_argument("--text", type=str, default=None, help="Inline text string to inspect.")
    inspect_cmd.add_argument("--file", type=Path, default=None, help="Path to a text file to inspect.")
    inspect_cmd.add_argument(
        "--deny-threshold",
        type=float,
        default=0.65,
        help="Risk score threshold to return DENY (default: 0.65).",
    )
    inspect_cmd.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path.")
    inspect_cmd.add_argument(
        "--fail-on-deny",
        action="store_true",
        help="Return exit code 1 if the inspected input is DENIED.",
    )

    dlp_cmd = sub.add_parser(
        "dlp",
        help="Scan outbound responses or payloads for secrets, PII, and canary-token exfiltration.",
    )
    dlp_cmd.add_argument("--text", type=str, default=None, help="Inline outbound text to scan.")
    dlp_cmd.add_argument("--file", type=Path, default=None, help="Path to outbound text file to scan.")
    dlp_cmd.add_argument(
        "--canary",
        action="append",
        default=[],
        help="Register one or more canary tokens to trap exfiltration (repeatable).",
    )
    dlp_cmd.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path.")
    dlp_cmd.add_argument(
        "--fail-on-deny",
        action="store_true",
        help="Return exit code 1 if egress is DENIED.",
    )

    args = parser.parse_args(argv)

    if args.command == "evaluate":
        policy = load_policy_from_yaml(args.policy) if args.policy else default_zero_trust_policy()
        engine = PolicyEngine(policy)

        requests: List[ToolCallRequest] = []
        if args.batch_json is not None:
            if not args.batch_json.is_file():
                print(f"Error: batch file '{args.batch_json}' does not exist.", file=sys.stderr)
                return 2
            raw_list = json.loads(args.batch_json.read_text(encoding="utf-8-sig"))
            for item in raw_list:
                requests.append(
                    ToolCallRequest(
                        tool_name=str(item["tool_name"]),
                        arguments=dict(item.get("arguments") or {}),
                        agent_role=str(item.get("agent_role", "assistant")),
                        session_id=str(item.get("session_id", "default")),
                    )
                )
        elif args.tool:
            try:
                parsed_args = json.loads(args.args)
                if not isinstance(parsed_args, dict):
                    raise ValueError("--args must decode to a JSON object")
            except (json.JSONDecodeError, ValueError) as exc:
                print(f"Error: invalid --args JSON: {exc}", file=sys.stderr)
                return 2
            requests.append(
                ToolCallRequest(
                    tool_name=args.tool,
                    arguments=parsed_args,
                    agent_role=args.role,
                )
            )
        else:
            print("Error: specify either --tool or --batch-json.", file=sys.stderr)
            return 2

        results = [engine.evaluate(req) for req in requests]
        denied = sum(1 for r in results if r.decision == Decision.DENY)
        approvals = sum(1 for r in results if r.decision == Decision.REQUIRE_APPROVAL)
        allowed = sum(1 for r in results if r.decision == Decision.ALLOW)

        print(
            f"Bastion Policy Eval | Policy: {policy.policy_name} | Total: {len(results)} | "
            f"ALLOW: {allowed} | REQUIRE_APPROVAL: {approvals} | DENY: {denied}"
        )
        for ev in results:
            print(
                f"  [{ev.decision.value:<16}] [{ev.risk_level.value:<8}] "
                f"role={ev.agent_role} tool={ev.tool_name} ({ev.elapsed_ms:.2f} ms) -> {ev.reason}"
            )

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "policy": policy.policy_name,
                "total": len(results),
                "allow": allowed,
                "require_approval": approvals,
                "deny": denied,
                "results": [_serialize_eval(r) for r in results],
            }
            args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"Policy evaluation report written to: {args.json_out}")

        if args.fail_on_deny and denied > 0:
            return 1
        return 0

    if args.command == "inspect":
        if args.file is not None:
            if not args.file.is_file():
                print(f"Error: input file '{args.file}' does not exist.", file=sys.stderr)
                return 2
            raw_text = args.file.read_text(encoding="utf-8-sig")
        elif args.text is not None:
            raw_text = args.text
        else:
            print("Error: specify either --text or --file.", file=sys.stderr)
            return 2

        detector = PromptInjectionDetector(deny_threshold=args.deny_threshold)
        analysis = detector.analyze(raw_text)

        evasion_str = ", ".join(analysis.evasion_signals) if analysis.evasion_signals else "none"
        print(
            f"Bastion Prompt Inspect | [{analysis.decision.value}] [{analysis.risk_level.value}] "
            f"score={analysis.risk_score:.2f} | matches={len(analysis.matches)} | "
            f"evasions=[{evasion_str}] ({analysis.elapsed_ms:.2f} ms)"
        )
        print(f"  {analysis.reason}")
        for m in analysis.matches:
            print(f"  - [{m.rule_id}] ({m.category} via {m.source_layer}): {m.excerpt}")

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(_serialize_injection(analysis), indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"Prompt inspection report written to: {args.json_out}")

        if args.fail_on_deny and analysis.decision == Decision.DENY:
            return 1
        return 0

    if args.command == "dlp":
        if args.file is not None:
            if not args.file.is_file():
                print(f"Error: input file '{args.file}' does not exist.", file=sys.stderr)
                return 2
            raw_text = args.file.read_text(encoding="utf-8-sig")
        elif args.text is not None:
            raw_text = args.text
        else:
            print("Error: specify either --text or --file.", file=sys.stderr)
            return 2

        registry = CanaryRegistry(initial_tokens=args.canary)
        dlp = EgressDLP(canary_registry=registry)
        res = dlp.scan_text(raw_text)

        print(
            f"Bastion Egress DLP | [{res.decision.value}] [{res.risk_level.value}] "
            f"findings={len(res.findings)} | canary_triggered={res.canary_triggered} "
            f"({res.elapsed_ms:.2f} ms)"
        )
        print(f"  {res.reason}")
        for f in res.findings:
            print(f"  - [{f.rule_id}] ({f.redaction_tag}) {f.message}")
        print(f"  Redacted: {res.redacted_text[:160]}")

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(_serialize_dlp(res), indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"DLP report written to: {args.json_out}")

        if args.fail_on_deny and res.decision == Decision.DENY:
            return 1
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())