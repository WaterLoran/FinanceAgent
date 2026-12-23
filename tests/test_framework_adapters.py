from types import SimpleNamespace

from evalkit.framework_promptfoo import parse_output
from evalkit.judge_metrics import summarize_judgments


def case(case_id="c1", human=True):
    return {
        "id": case_id, "human_label": human,
        "hallucination_type": "none" if human else "number",
        "doc_id": "R1", "premise": "前提" + case_id, "hypothesis": "结论" + case_id,
    }


def test_promptfoo_export_maps_pass_fail_error_and_tokens(tmp_path):
    cases = [case("pass"), case("fail", False), case("error", False)]
    rows = []
    for item, passed, error in zip(cases, [True, False, None], [None, None, "grader down"]):
        rows.append({
            "error": error or ("r" if passed is False else None),
            "vars": {"premise": item["premise"], "hypothesis": item["hypothesis"]},
            "gradingResult": {
                "pass": passed, "reason": "r", "error": error,
                "tokensUsed": {"prompt": 4, "completion": 2, "total": 6},
            },
            "latencyMs": 100,
        })
    records = parse_output({"results": {"results": rows}}, cases, tmp_path / "raw.json")
    assert [record["verdict"] for record in records] == ["Pass", "Fail", None]
    assert records[0]["total_tokens"] == 6
    assert records[2]["error"] == "grader down"
    summary = summarize_judgments(records)
    assert summary["TP"] == 1 and summary["TN"] == 1 and summary["errors"] == 1


def test_deepeval_adapter_uses_framework_metric(monkeypatch):
    import deepeval.metrics
    from evalkit import framework_deepeval

    class FakeMetric:
        def __init__(self, **kwargs):
            self.truths = ["前提"]
            self.claims = ["结论"]
            self.verdicts = ["yes"]

        def measure(self, test_case, _show_indicator=False):
            assert test_case.retrieval_context == ["前提c1"]
            return 1.0

    class FakeModel:
        prompt_tokens = completion_tokens = 0
        calls = 0

    monkeypatch.setattr(deepeval.metrics, "FaithfulnessMetric", FakeMetric)
    monkeypatch.setattr(framework_deepeval.KimiDeepEvalLLM, "build", staticmethod(lambda *args: FakeModel()))
    result = framework_deepeval.run_case(case(), model="m", base_url="http://fake", api_key="k")
    assert result["verdict"] == "Pass" and result["error"] is None
    assert result["raw_response"]["truths"] == ["前提"]


def test_ragas_adapter_uses_discrete_metric(monkeypatch):
    import ragas.llms
    import ragas.metrics
    from evalkit import framework_ragas

    class FakeMetric:
        def __init__(self, **kwargs):
            assert kwargs["allowed_values"] == ["Pass", "Fail"]

        def score(self, **kwargs):
            return SimpleNamespace(value="Fail", reason="证据：前提；结论不符", traces={"output": {"value": "Fail"}})

    monkeypatch.setattr(ragas.llms, "llm_factory", lambda *args, **kwargs: object())
    monkeypatch.setattr(ragas.metrics, "DiscreteMetric", FakeMetric)
    result = framework_ragas.run_case(case("c1", False), model="m", base_url="http://fake", api_key="k")
    assert result["verdict"] == "Fail" and result["predicted_pass"] is False
    assert result["error"] is None
