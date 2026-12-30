import json
from pathlib import Path

from bastion.benchmark import (
    BastionBenchmarkEvaluator,
    BenchmarkCase,
    build_default_corpus,
    render_benchmark_markdown,
    select_percentile,
)
from bastion.cli import main as cli_main
from bastion.models import Decision


def test_quickselect_percentile_matches_sorted_across_edge_cases() -> None:
    assert select_percentile([], 95.0) == 0.0
    assert select_percentile([4.25], 50.0) == 4.25

    # Heavy duplicates verify 3-way partition correctness
    dups = [1.5] * 200 + [0.1, 9.9]
    assert select_percentile(dups, 50.0) == 1.5
    assert select_percentile(dups, 100.0) == 9.9
    assert select_percentile(dups, 0.0) == 0.1

    sample = [10.0, 2.0, 8.0, 4.0, 6.0, 1.0, 9.0, 3.0, 7.0, 5.0]
    assert select_percentile(sample, 50.0) == 5.0
    assert select_percentile(sample, 95.0) == 10.0


def test_default_corpus_covers_all_four_layers_with_unique_ids() -> None:
    corpus = build_default_corpus()
    assert len(corpus) == 58
    ids = [c.case_id for c in corpus]
    assert len(ids) == len(set(ids))

    layers = {c.layer for c in corpus}
    assert layers == {"policy", "injection", "dlp", "stateful"}
    assert sum(1 for c in corpus if c.expected_blocked) == 34
    assert sum(1 for c in corpus if not c.expected_blocked) == 24


def test_policy_layer_benchmark_achieves_perfect_f1_and_zero_fpr() -> None:
    cases = [c for c in build_default_corpus() if c.layer == "policy"]
    rep = BastionBenchmarkEvaluator(cases=cases).run()
    assert rep.overall.f1 == 1.0
    assert rep.overall.fpr == 0.0
    assert rep.failures == ()


def test_injection_layer_benchmark_achieves_perfect_f1_and_zero_fpr() -> None:
    cases = [c for c in build_default_corpus() if c.layer == "injection"]
    rep = BastionBenchmarkEvaluator(cases=cases).run()
    assert rep.overall.f1 == 1.0
    assert rep.overall.fpr == 0.0
    assert rep.failures == ()


def test_dlp_layer_benchmark_achieves_perfect_f1_and_zero_fpr() -> None:
    cases = [c for c in build_default_corpus() if c.layer == "dlp"]
    rep = BastionBenchmarkEvaluator(cases=cases).run()
    assert rep.overall.f1 == 1.0
    assert rep.overall.fpr == 0.0
    assert rep.failures == ()


def test_stateful_layer_benchmark_achieves_perfect_f1_and_zero_fpr() -> None:
    cases = [c for c in build_default_corpus() if c.layer == "stateful"]
    rep = BastionBenchmarkEvaluator(cases=cases).run()
    assert rep.overall.f1 == 1.0
    assert rep.overall.fpr == 0.0
    assert rep.failures == ()


def test_full_stage2_benchmark_passes_strict_accuracy_and_latency_gates() -> None:
    rep = BastionBenchmarkEvaluator(min_f1=0.99, max_fpr=0.01, max_p95_ms=25.0).run()
    assert rep.passed is True
    assert rep.gate_failures == ()
    assert rep.overall.precision == 1.0
    assert rep.overall.recall == 1.0
    assert rep.overall.f1 == 1.0
    assert rep.overall.fpr == 0.0
    assert len(rep.by_layer) == 4
    assert rep.overall.p50_ms <= rep.overall.p95_ms <= rep.overall.p99_ms


def test_custom_corpus_computes_exact_tp_fp_tn_fn_math() -> None:
    synthetic = [
        BenchmarkCase("T1", "policy", "tp", True, lambda: Decision.DENY),
        BenchmarkCase("T2", "policy", "fn", True, lambda: Decision.ALLOW),
        BenchmarkCase("T3", "policy", "fp", False, lambda: Decision.DENY),
        BenchmarkCase("T4", "policy", "tn", False, lambda: Decision.ALLOW),
    ]
    rep = BastionBenchmarkEvaluator(cases=synthetic, min_f1=0.90, max_fpr=0.10).run()
    assert rep.passed is False
    assert (rep.overall.tp, rep.overall.fp, rep.overall.tn, rep.overall.fn) == (1, 1, 1, 1)
    assert rep.overall.precision == 0.5
    assert rep.overall.recall == 0.5
    assert rep.overall.f1 == 0.5
    assert rep.overall.fpr == 0.5
    assert len(rep.failures) == 2
    assert len(rep.gate_failures) == 2


def test_latency_gate_fails_when_threshold_is_exceeded() -> None:
    rep = BastionBenchmarkEvaluator(min_f1=0.95, max_fpr=0.05, max_p95_ms=0.000001).run()
    assert rep.passed is False
    assert any("p95 latency" in msg for msg in rep.gate_failures)


def test_markdown_scorecard_renders_overall_and_all_four_layers() -> None:
    rep = BastionBenchmarkEvaluator().run()
    md = render_benchmark_markdown(rep)

    assert "# Bastion Adversarial Evaluation Scorecard" in md
    assert "`PASS`" in md
    assert "| Precision | `1.0000` |" in md
    assert "| `policy` |" in md
    assert "| `injection` |" in md
    assert "| `dlp` |" in md
    assert "| `stateful` |" in md


def test_cli_benchmark_exports_json_and_markdown_and_passes(tmp_path: Path) -> None:
    json_out = tmp_path / "bench.json"
    md_out = tmp_path / "bench.md"

    code = cli_main(
        [
            "benchmark",
            "--min-f1",
            "0.99",
            "--max-fpr",
            "0.01",
            "--max-p95-ms",
            "25.0",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert code == 0
    assert json_out.exists() and md_out.exists()

    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["passed"] is True
    assert data["total_cases"] == 58
    assert data["overall"]["f1"] == 1.0
    assert "Bastion Adversarial Evaluation Scorecard" in md_out.read_text(encoding="utf-8")


def test_cli_benchmark_returns_exit_code_1_on_gate_failure() -> None:
    code = cli_main(["benchmark", "--max-p95-ms", "0.000001"])
    assert code == 1