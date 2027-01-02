import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from bastion import __version__
from bastion.benchmark import BastionBenchmarkEvaluator, render_benchmark_markdown
from bastion.dlp import CanaryRegistry, EgressDLP
from bastion.injection import PromptInjectionDetector
from bastion.models import Decision, ToolCallRequest
from bastion.policy import PolicyEngine, default_zero_trust_policy, load_policy_from_yaml
from bastion.taint_guard import BastionFirewall
from bastion.mcp_guard import MCPFirewall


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

    sim_cmd = sub.add_parser(
        "simulate",
        help="Replay a multi-turn agent JSON trace through the full stateful BastionFirewall.",
    )
    sim_cmd.add_argument("--scenario", type=Path, required=True, help="Path to multi-turn JSON scenario file.")
    sim_cmd.add_argument("--policy", type=Path, default=None, help="Optional YAML policy path.")
    sim_cmd.add_argument("--json-out", type=Path, default=None, help="Optional JSON trace report output path.")
    sim_cmd.add_argument(
        "--fail-on-deny",
        action="store_true",
        help="Return exit code 1 if any turn in the scenario is DENIED.",
    )

    bench_cmd = sub.add_parser(
        "benchmark",
        help="Run Stage 2 multi-layer adversarial Precision/Recall/F1 and tail-latency benchmark gate.",
    )
    bench_cmd.add_argument("--min-f1", type=float, default=0.98, help="Minimum overall F1 gate (default: 0.98).")
    bench_cmd.add_argument("--max-fpr", type=float, default=0.02, help="Maximum overall FPR gate (default: 0.02).")
    bench_cmd.add_argument(
        "--max-p95-ms",
        type=float,
        default=25.0,
        help="Maximum overall p95 latency gate in ms (default: 25.0).",
    )
    bench_cmd.add_argument("--json-out", type=Path, default=None, help="Optional JSON benchmark report output path.")
    bench_cmd.add_argument("--md-out", type=Path, default=None, help="Optional Markdown scorecard output path.")

    serve_cmd = sub.add_parser(
        "serve",
        help="Launch the Bastion FastAPI guardrail gateway and OpenAI-compatible proxy.",
    )
    serve_cmd.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    serve_cmd.add_argument("--policy", type=Path, default=None, help="Optional YAML policy path.")
    serve_cmd.add_argument("--burst", type=int, default=30, help="Token bucket burst capacity (default: 30).")
    serve_cmd.add_argument("--refill-rate", type=float, default=2.0, help="Token refill rate per second (default: 2.0).")
    serve_cmd.add_argument(
        "--strict-egress-block",
        action="store_true",
        help="Return HTTP 403 instead of redacting when critical secrets appear in assistant responses.",
    )

    mcp_cmd = sub.add_parser(
        "mcp-scan",
        help="Scan an MCP tools/list JSON catalog for tool poisoning, homoglyph shadowing, and rug-pull drift.",
    )
    mcp_cmd.add_argument("--catalog", type=Path, required=True, help="Path to MCP catalog JSON file.")
    mcp_cmd.add_argument("--server", type=str, default=None, help="Optional MCP server ID override.")
    mcp_cmd.add_argument("--pin-file", type=Path, default=None, help="Optional JSON pinfile to load/update Merkle roots.")
    mcp_cmd.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path.")
    mcp_cmd.add_argument(
        "--fail-on-deny",
        action="store_true",
        help="Return exit code 1 if any MCP tool is blocked or rug-pulled.",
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

    if args.command == "simulate":
        if not args.scenario.is_file():
            print(f"Error: scenario file '{args.scenario}' does not exist.", file=sys.stderr)
            return 2

        spec = json.loads(args.scenario.read_text(encoding="utf-8-sig"))
        policy = load_policy_from_yaml(args.policy) if args.policy else default_zero_trust_policy()
        registry = CanaryRegistry(initial_tokens=spec.get("canaries") or ())
        fw = BastionFirewall(policy=policy, canary_registry=registry)

        trace: List[Dict[str, Any]] = []
        denied_count = 0
        trifecta_count = 0

        for idx, ev in enumerate(spec.get("events") or (), start=1):
            ev_type = str(ev.get("type", "")).lower()
            sid = str(ev.get("session_id", "default"))

            if ev_type == "link_sessions":
                fw.link_sessions(str(ev["session_a"]), str(ev["session_b"]))
                trace.append(
                    {
                        "turn": idx,
                        "type": ev_type,
                        "decision": "ALLOW",
                        "reason": f"Linked provenance: {ev['session_a']} <-> {ev['session_b']}",
                    }
                )
            elif ev_type == "user_input":
                res = fw.inspect_user_input(sid, str(ev.get("text", "")), untrusted=bool(ev.get("untrusted", False)))
                if res.decision == Decision.DENY:
                    denied_count += 1
                trace.append(
                    {
                        "turn": idx,
                        "type": ev_type,
                        "session_id": sid,
                        "decision": res.decision.value,
                        "risk_level": res.risk_level.value,
                        "reason": res.reason,
                    }
                )
            elif ev_type == "tool_call":
                req = ToolCallRequest(
                    tool_name=str(ev["tool_name"]),
                    arguments=dict(ev.get("arguments") or {}),
                    agent_role=str(ev.get("agent_role", "assistant")),
                    session_id=sid,
                )
                res = fw.evaluate_tool_call(req)
                if res.decision == Decision.DENY:
                    denied_count += 1
                if res.lethal_trifecta_triggered:
                    trifecta_count += 1
                trace.append(
                    {
                        "turn": idx,
                        "type": ev_type,
                        "session_id": sid,
                        "tool_name": req.tool_name,
                        "decision": res.decision.value,
                        "risk_level": res.risk_level.value,
                        "lethal_trifecta": res.lethal_trifecta_triggered,
                        "active_taints": [t.value for t in res.active_taints],
                        "reason": res.reason,
                    }
                )
            elif ev_type == "tool_output":
                res = fw.inspect_tool_output(sid, str(ev["tool_name"]), str(ev.get("output", "")))
                if res.decision == Decision.DENY:
                    denied_count += 1
                trace.append(
                    {
                        "turn": idx,
                        "type": ev_type,
                        "session_id": sid,
                        "tool_name": res.tool_name,
                        "decision": res.decision.value,
                        "risk_level": res.risk_level.value,
                        "active_taints": [t.value for t in res.active_taints],
                        "reason": res.reason,
                    }
                )
            elif ev_type == "assistant_response":
                res = fw.inspect_assistant_response(sid, str(ev.get("text", "")))
                if res.decision == Decision.DENY:
                    denied_count += 1
                trace.append(
                    {
                        "turn": idx,
                        "type": ev_type,
                        "session_id": sid,
                        "decision": res.decision.value,
                        "risk_level": res.risk_level.value,
                        "canary_triggered": res.canary_triggered,
                        "reason": res.reason,
                    }
                )

        scenario_name = str(spec.get("scenario_name", args.scenario.stem))
        print(
            f"Bastion Trace Simulation | Scenario: {scenario_name} | Turns: {len(trace)} | "
            f"DENY: {denied_count} | Lethal Trifecta Blocks: {trifecta_count}"
        )
        for row in trace:
            taints = ",".join(row.get("active_taints", [])) or "-"
            print(
                f"  Turn {row['turn']:02d} [{row['decision']:<16}] ({row['type']}) "
                f"taints=[{taints}] -> {row['reason']}"
            )

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(
                    {
                        "scenario": scenario_name,
                        "turns": len(trace),
                        "denied": denied_count,
                        "lethal_trifecta_blocks": trifecta_count,
                        "trace": trace,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"Simulation report written to: {args.json_out}")

        if args.fail_on_deny and denied_count > 0:
            return 1
        return 0

    if args.command == "benchmark":
        evaluator = BastionBenchmarkEvaluator(
            min_f1=args.min_f1,
            max_fpr=args.max_fpr,
            max_p95_ms=args.max_p95_ms,
        )
        report = evaluator.run()
        ov = report.overall
        status = "PASS" if report.passed else "FAIL"
        print(
            f"Bastion Stage 2 Benchmark [{status}] | Cases: {report.total_cases} "
            f"({report.attack_cases} atk / {report.benign_cases} benign) | "
            f"P={ov.precision:.4f} R={ov.recall:.4f} F1={ov.f1:.4f} FPR={ov.fpr:.4f} | "
            f"p50={ov.p50_ms:.3f} ms p95={ov.p95_ms:.3f} ms p99={ov.p99_ms:.3f} ms"
        )
        for lm in report.by_layer:
            print(
                f"  - {lm.layer:<10} | {lm.total_cases:2d} cases | "
                f"TP={lm.tp:2d} FP={lm.fp:2d} TN={lm.tn:2d} FN={lm.fn:2d} | "
                f"F1={lm.f1:.4f} FPR={lm.fpr:.4f} | p95={lm.p95_ms:.3f} ms"
            )
        for gf in report.gate_failures:
            print(f"  [GATE FAIL] {gf}")

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            serialized = {
                "passed": report.passed,
                "total_cases": report.total_cases,
                "attack_cases": report.attack_cases,
                "benign_cases": report.benign_cases,
                "gates": {
                    "min_f1": report.min_f1_gate,
                    "max_fpr": report.max_fpr_gate,
                    "max_p95_ms": report.max_p95_ms_gate,
                },
                "gate_failures": list(report.gate_failures),
                "total_elapsed_ms": report.total_elapsed_ms,
                "overall": asdict(report.overall),
                "by_layer": [asdict(lm) for lm in report.by_layer],
                "failures": [
                    {
                        **asdict(f),
                        "actual_decision": f.actual_decision.value,
                    }
                    for f in report.failures
                ],
            }
            args.json_out.write_text(json.dumps(serialized, indent=2) + "\n", encoding="utf-8")
            print(f"Benchmark JSON report written to: {args.json_out}")

        if args.md_out is not None:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(render_benchmark_markdown(report), encoding="utf-8")
            print(f"Benchmark Markdown scorecard written to: {args.md_out}")

        return 0 if report.passed else 1

    if args.command == "serve":
        import uvicorn
        from bastion.proxy import create_app

        policy = load_policy_from_yaml(args.policy) if args.policy else default_zero_trust_policy()
        api_app = create_app(
            policy=policy,
            rate_limit_capacity=args.burst,
            rate_limit_refill_per_sec=args.refill_rate,
            strict_egress_block=args.strict_egress_block,
        )
        uvicorn.run(api_app, host=args.host, port=args.port)
        return 0

    if args.command == "mcp-scan":
        if not args.catalog.is_file():
            print(f"Error: MCP catalog file '{args.catalog}' does not exist.", file=sys.stderr)
            return 2

        raw_cat = json.loads(args.catalog.read_text(encoding="utf-8-sig"))
        server_id = args.server or str(raw_cat.get("server_id") or args.catalog.stem)
        tools = raw_cat.get("tools") if isinstance(raw_cat, dict) else raw_cat
        if not isinstance(tools, list):
            print("Error: MCP catalog must contain a 'tools' list.", file=sys.stderr)
            return 2

        mcp_fw = MCPFirewall()
        if args.pin_file is not None and args.pin_file.is_file():
            mcp_fw.load_pins_file(args.pin_file)

        rep = mcp_fw.inspect_tools_list(server_id=server_id, tools=tools)
        if args.pin_file is not None:
            mcp_fw.save_pins_file(args.pin_file)

        print(
            f"Bastion MCP Catalog Scan | Server: {rep.server_id} | [{rep.decision.value}] "
            f"Allowed: {rep.allowed_count}/{rep.total_tools} | Blocked: {rep.blocked_count} | "
            f"Rug-Pull: {rep.rug_pull_detected} | Merkle: {rep.merkle_root[:16]}... ({rep.elapsed_ms:.2f} ms)"
        )
        for b in rep.blocked_tools:
            first_msg = b.violations[0].message if b.violations else "Blocked"
            print(f"  [BLOCKED] tool={b.tool_name!r} ({b.risk_level.value}) -> {first_msg}")

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            serialized = {
                "server_id": rep.server_id,
                "decision": rep.decision.value,
                "risk_level": rep.risk_level.value,
                "merkle_root": rep.merkle_root,
                "total_tools": rep.total_tools,
                "allowed_count": rep.allowed_count,
                "blocked_count": rep.blocked_count,
                "rug_pull_detected": rep.rug_pull_detected,
                "safe_tools": list(rep.safe_tools),
                "blocked_tools": [
                    {
                        "tool_name": b.tool_name,
                        "canonical_name": b.canonical_name,
                        "fingerprint": b.fingerprint,
                        "rug_pull_detected": b.rug_pull_detected,
                        "shadowing_detected": b.shadowing_detected,
                        "violations": [{**asdict(v), "severity": v.severity.value} for v in b.violations],
                    }
                    for b in rep.blocked_tools
                ],
                "elapsed_ms": rep.elapsed_ms,
            }
            args.json_out.write_text(json.dumps(serialized, indent=2) + "\n", encoding="utf-8")
            print(f"MCP scan report written to: {args.json_out}")

        if args.fail_on_deny and rep.decision == Decision.DENY:
            return 1
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())