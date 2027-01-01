# Bastion - Zero-Trust Runtime Security Firewall for Agentic AI

[![Bastion CI](https://github.com/marysm-ux/bastion-agent-firewall/actions/workflows/ci.yml/badge.svg)](https://github.com/marysm-ux/bastion-agent-firewall/actions/workflows/ci.yml)

A zero-trust runtime guardrail proxy and stateful taint firewall protecting tool-calling LLM agents against OWASP Agentic Security risks (`ASI01` Prompt Injection, `ASI02` Tool Misuse & SSRF/Path/Shell Escapes, `ASI06` Data Exfiltration, `ASI07` Cross-Agent Taint Laundering, and MCP Tool Poisoning).

## Implemented Components
* **Stage 1 - Stateless Guards (Days 36-38 - Complete):**
  * Zero-Trust Tool-Call Policy Engine (`bastion/policy.py`): fail-closed RBAC allowlists, strict schema validation, and deep SSRF/path-traversal/shell guards.
  * Multi-Layer Prompt-Injection Detector (`bastion/injection.py`): zero-width/BiDi stripping, Unicode Tag-block (`U+E0020`-`U+E007E`) smuggling decoder, Cyrillic/Greek homoglyph folding, Base64 unwrapping, and weighted ASI01 scoring.
  * Egress DLP & Canary Traps (`bastion/dlp.py`): cloud/API/PEM/JWT/DB-URI secret scanners, Shannon-entropy filtering, Luhn-verified PII redaction with interval-merged spans, and evasion-resistant canary exfiltration traps.
* **Stage 2 - Stateful Taint Firewall & Evaluation Suite (Days 39-40 - Complete):**
  * `SessionTaintGuard` & `BastionFirewall` (`bastion/taint_guard.py`): multi-turn Lethal Trifecta blocking, compromised-session quarantine, runaway tool-loop circuit breakers, and Union-Find multi-agent provenance tracking.
  * Adversarial Evaluation Harness (`bastion/benchmark.py`): 58-case multi-layer corpus (`F1 = 1.0000`, `FPR = 0.0000`), 3-way Quickselect tail-latency gates, and Markdown scorecards.
* **Stage 3 - Live Guardrail Gateway (Day 41):**
  * OpenAI-Compatible FastAPI Proxy (`bastion/proxy.py`, `bastion/gateway_controls.py`): `/v1/chat/completions` inbound/outbound interception, control-plane endpoints (`/v1/firewall/*`, `/v1/sessions/*`, `/v1/audit/events`), bounded-LRU Token Bucket rate limiting (`429`), ring-buffer audit telemetry, and `bastion serve` (72 automated `pytest` tests).

## Quickstart

    # Launch the FastAPI guardrail proxy
    python -m bastion.cli serve --host 127.0.0.1 --port 8000

    # Run Stage 2 benchmark gate & full test suite (72 tests)
    python -m bastion.cli benchmark --min-f1 0.99 --max-fpr 0.01 --md-out reports/benchmark_scorecard.md
    pytest -v
