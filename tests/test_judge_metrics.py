from evalkit.judge_metrics import cohen_kappa, summarize_judgments


def record(case_id, human, predicted, kind="none", error=None):
    return {
        "id": case_id,
        "human_label": human,
        "predicted_pass": predicted,
        "hallucination_type": kind,
        "error": error,
        "total_tokens": 1,
    }


def test_confusion_matrix_uses_hallucination_as_positive_class():
    records = [
        record("tp", False, False, "number"),
        record("tn", True, True),
        record("fp", True, False),
        record("fn", False, True, "negation"),
        record("error", False, None, "scope", "api down"),
    ]
    summary = summarize_judgments(records)
    assert {key: summary[key] for key in ("TP", "TN", "FP", "FN")} == {
        "TP": 1, "TN": 1, "FP": 1, "FN": 1,
    }
    assert summary["FPR"] == 0.5
    assert summary["FNR"] == 0.5
    assert summary["errors"] == 1
    assert summary["judged"] == 4
    assert summary["cohen_kappa"] == 0
    assert summary["by_hallucination_type"]["number"]["TP"] == 1
    assert summary["by_hallucination_type"]["negation"]["FNR"] == 1


def test_kappa_and_empty_denominators():
    assert cohen_kappa([True, False], [True, False]) == 1
    assert cohen_kappa([], []) is None
    assert cohen_kappa([True, True], [True, True]) is None
    empty = summarize_judgments([])
    assert empty["FPR"] is None and empty["FNR"] is None
