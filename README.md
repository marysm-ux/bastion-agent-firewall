# Bastion - Zero-Trust Runtime Security Firewall for Agentic AI

[![Bastion CI](https://github.com/marysm-ux/bastion-agent-firewall/actions/workflows/ci.yml/badge.svg)](https://github.com/marysm-ux/bastion-agent-firewall/actions/workflows/ci.yml)

A zero-trust runtime guardrail proxy and stateful taint firewall protecting tool-calling LLM agents against OWASP Agentic Security risks (`ASI01` Prompt Injection, `ASI02` Tool Misuse & SSRF/Path/Shell Escapes, `ASI06` Data Exfiltration, `ASI07` Cross-Agent Taint Laundering, and MCP Tool Poisoning / Rug Pulls).

## Implemented Components
* **Stage 1 - Stateless Guards (Days 36-38 - Complete):**
  * Zero-Trust Tool-Call Policy Engine (`bastion/policy.py`), Multi-Layer Prompt-Injection & Evasion Detector (`bastion/injection.py`), and Egress DLP + Canary Traps (`bastion/dlp.py`).
* **Stage 2 - Stateful Taint Firewall & Evaluation Suite (Days 39-40 - Complete):**
  * `SessionTaintGuard` & `BastionFirewall` (`bastion/taint_guard.py`) with Lethal Trifecta blocking, quarantine, loop circuit breakers, and Union-Find multi-agent provenance; 58-case adversarial benchmark (`bastion/benchmark.py`, `F1 = 1.0000`, `FPR = 0.0000`).
* **Stage 3 - Live Guardrail Gateway & MCP Security Firewall (Days 41-42):**
  * OpenAI-Compatible FastAPI Proxy (`bastion/proxy.py`, `bastion/gateway_controls.py`): `/v1/chat/completions`, bounded-LRU Token Bucket rate limiting (`429`), and ring-buffer audit telemetry.
  * MCP JSON-RPC 2.0 Firewall (`bastion/mcp_guard.py`): tool-poisoning detection across descriptions and nested `inputSchema` fields, cross-server shadowing & homoglyph spoofing defense, cryptographic SHA-256 + Merkle-root rug-pull pinning, `/v1/mcp/{inspect-catalog,rpc,servers}`, and `bastion mcp-scan` (84 automated `pytest` tests).

## Quickstart

    # Scan an MCP tools/list catalog for poisoning, shadowing, and rug pulls
    python -m bastion.cli mcp-scan --catalog scenarios/mcp_poisoned_catalog.json --json-out reports/mcp_scan.json

    # Launch the FastAPI + MCP guardrail proxy
    python -m bastion.cli serve --host 127.0.0.1 --port 8000

    # Run Stage 2 benchmark gate & full test suite (84 tests)
    python -m bastion.cli benchmark --min-f1 0.99 --max-fpr 0.01 --md-out reports/benchmark_scorecard.md
    pytest -v
