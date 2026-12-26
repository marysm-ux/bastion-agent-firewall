import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from bastion import __version__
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

    return 0


if __name__ == "__main__":
    raise SystemExit(main())