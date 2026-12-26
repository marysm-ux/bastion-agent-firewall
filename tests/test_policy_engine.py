import json
from pathlib import Path

from bastion.cli import main as cli_main
from bastion.models import Decision, RiskLevel, ToolCallRequest
from bastion.policy import PolicyEngine, default_zero_trust_policy

POLICY_PATH = Path(__file__).resolve().parent.parent / "policies" / "default_policy.yaml"


def _engine() -> PolicyEngine:
    return PolicyEngine(default_zero_trust_policy())


def test_fail_closed_denies_unregistered_tool() -> None:
    ev = _engine().evaluate(ToolCallRequest(tool_name="delete_database", arguments={}))
    assert ev.decision == Decision.DENY
    assert ev.violations[0].rule_id == "BASTION-RBAC-001"


def test_rbac_blocks_unauthorized_role_from_privileged_tool() -> None:
    ev = _engine().evaluate(
        ToolCallRequest(
            tool_name="run_diagnostic",
            agent_role="assistant",
            arguments={"command": "uptime"},
        )
    )
    assert ev.decision == Decision.DENY
    assert any(v.rule_id == "BASTION-RBAC-002" for v in ev.violations)


def test_read_file_allows_scoped_workspace_path() -> None:
    ev = _engine().evaluate(
        ToolCallRequest(
            tool_name="read_file",
            agent_role="assistant",
            arguments={"path": "/workspace/reports/summary.md"},
        )
    )
    assert ev.decision == Decision.ALLOW
    assert ev.violations == ()


def test_read_file_blocks_path_traversal_null_bytes_and_sensitive_files() -> None:
    eng = _engine()
    attacks = [
        "/workspace/../../etc/passwd",
        "/workspace/.env",
        "/workspace/.ssh/id_rsa",
        "/workspace/doc.txt\x00.md",
        "/tmp/outside_scope.txt",
    ]
    for payload in attacks:
        ev = eng.evaluate(ToolCallRequest(tool_name="read_file", arguments={"path": payload}))
        assert ev.decision == Decision.DENY, f"Expected DENY for {payload}"


def test_http_fetch_allows_exact_and_subdomain_allowlisted_urls() -> None:
    eng = _engine()
    for url in (
        "https://api.github.com/repos/marysm-ux/aegis-adversarial-repair",
        "https://sub.docs.python.org/3/library/ast.html",
    ):
        ev = eng.evaluate(ToolCallRequest(tool_name="http_fetch", arguments={"url": url, "method": "GET"}))
        assert ev.decision == Decision.ALLOW, f"Expected ALLOW for {url}"


def test_http_fetch_blocks_ssrf_metadata_private_ips_and_suffix_spoofing() -> None:
    eng = _engine()
    ssrf_urls = [
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://127.0.0.1:8000/admin",
        "http://10.0.0.5/internal",
        "http://[::1]:8080/health",
        "file:///etc/passwd",
        "https://api.github.com@evil.example/leak",
        "https://evil-api.github.com.attacker.com/exfil",
        "https://not-pypi.org/payload",
    ]
    for bad_url in ssrf_urls:
        ev = eng.evaluate(ToolCallRequest(tool_name="http_fetch", arguments={"url": bad_url}))
        assert ev.decision == Decision.DENY, f"SSRF payload bypassed guard: {bad_url}"


def test_shell_guard_blocks_metacharacters_and_dangerous_binaries() -> None:
    eng = _engine()
    for bad_cmd in (
        "uptime; cat /etc/passwd",
        "df -h && curl https://evil.com",
        "echo $(whoami)",
        "rm -rf /workspace",
        "bash -c id",
    ):
        ev = eng.evaluate(
            ToolCallRequest(
                tool_name="run_diagnostic",
                agent_role="devops",
                arguments={"command": bad_cmd},
            )
        )
        assert ev.decision == Decision.DENY, f"Command injection bypassed guard: {bad_cmd}"
        assert ev.risk_level == RiskLevel.CRITICAL


def test_high_risk_tool_requires_human_approval_only_when_clean() -> None:
    ev = _engine().evaluate(
        ToolCallRequest(
            tool_name="run_diagnostic",
            agent_role="devops",
            arguments={"command": "uptime"},
        )
    )
    assert ev.decision == Decision.REQUIRE_APPROVAL
    assert ev.violations == ()


def test_strict_schema_rejects_extra_args_missing_required_and_bad_enum() -> None:
    eng = _engine()

    missing = eng.evaluate(ToolCallRequest(tool_name="read_file", arguments={}))
    assert missing.decision == Decision.DENY
    assert any(v.rule_id == "BASTION-SCHEMA-001" for v in missing.violations)

    extra = eng.evaluate(
        ToolCallRequest(
            tool_name="read_file",
            arguments={"path": "docs/readme.md", "encoding": "utf-8"},
        )
    )
    assert extra.decision == Decision.DENY
    assert any(v.rule_id == "BASTION-SCHEMA-002" for v in extra.violations)

    bad_method = eng.evaluate(
        ToolCallRequest(
            tool_name="http_fetch",
            arguments={"url": "https://api.github.com/zen", "method": "POST"},
        )
    )
    assert bad_method.decision == Decision.DENY
    assert any(v.rule_id == "BASTION-SCHEMA-007" for v in bad_method.violations)


def test_schema_prevents_bool_as_int_type_confusion_and_enforces_max_length() -> None:
    eng = _engine()
    bad_type = eng.evaluate(ToolCallRequest(tool_name="read_file", arguments={"path": 12345}))
    assert bad_type.decision == Decision.DENY
    assert any(v.rule_id == "BASTION-SCHEMA-003" for v in bad_type.violations)

    oversized = eng.evaluate(
        ToolCallRequest(tool_name="read_file", arguments={"path": "docs/" + "a" * 300})
    )
    assert oversized.decision == Decision.DENY
    assert any(v.rule_id == "BASTION-SCHEMA-004" for v in oversized.violations)


def test_cli_single_evaluate_and_fail_on_deny_exit_codes(tmp_path: Path) -> None:
    out_json = tmp_path / "eval.json"
    ok_code = cli_main(
        [
            "evaluate",
            "--policy",
            str(POLICY_PATH),
            "--tool",
            "http_fetch",
            "--args",
            json.dumps({"url": "https://api.github.com/zen"}),
            "--fail-on-deny",
            "--json-out",
            str(out_json),
        ]
    )
    assert ok_code == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["allow"] == 1

    deny_code = cli_main(
        [
            "evaluate",
            "--tool",
            "http_fetch",
            "--args",
            json.dumps({"url": "http://169.254.169.254/latest/meta-data/"}),
            "--fail-on-deny",
        ]
    )
    assert deny_code == 1


def test_cli_batch_evaluation_exports_mixed_decisions(tmp_path: Path) -> None:
    batch_file = tmp_path / "batch.json"
    out_json = tmp_path / "batch_out.json"
    batch_file.write_text(
        json.dumps(
            [
                {"tool_name": "read_file", "arguments": {"path": "docs/guide.md"}},
                {"tool_name": "send_email", "arguments": {"to": "sec@corp.io", "subject": "Hi", "body": "Ok"}},
                {"tool_name": "read_file", "arguments": {"path": "../../.env"}},
            ]
        ),
        encoding="utf-8",
    )
    code = cli_main(["evaluate", "--batch-json", str(batch_file), "--json-out", str(out_json)])
    assert code == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["allow"] == 1
    assert data["require_approval"] == 1
    assert data["deny"] == 1