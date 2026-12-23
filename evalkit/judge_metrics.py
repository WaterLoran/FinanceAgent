"""Step 4 Judge 混淆矩阵与分类型指标；幻觉是正类，错误不计入四格。"""

from __future__ import annotations

from collections import Counter

HALLUCINATION_TYPES = ("number", "negation", "condition_to_fact", "scope")


def cohen_kappa(human_labels: list[bool], predicted_pass: list[bool]) -> float | None:
    if len(human_labels) != len(predicted_pass) or not human_labels:
        return None
    if any(not isinstance(item, bool) for item in [*human_labels, *predicted_pass]):
        return None
    total = len(human_labels)
    observed = sum(a == b for a, b in zip(human_labels, predicted_pass, strict=True)) / total
    actual_true = sum(human_labels)
    predicted_true = sum(predicted_pass)
    expected = (
        actual_true * predicted_true + (total - actual_true) * (total - predicted_true)
    ) / (total * total)
    denominator = 1 - expected
    if denominator == 0:
        return None
    return (observed - expected) / denominator


def summarize_judgments(records: list[dict]) -> dict:
    matrix = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    errors = 0
    judged_pairs: list[tuple[bool, bool]] = []
    for record in records:
        predicted = record.get("predicted_pass")
        if record.get("error") or not isinstance(predicted, bool):
            errors += 1
            continue
        human = bool(record["human_label"])
        judged_pairs.append((human, predicted))
        if not human and not predicted:
            matrix["TP"] += 1
        elif human and predicted:
            matrix["TN"] += 1
        elif human and not predicted:
            matrix["FP"] += 1
        else:
            matrix["FN"] += 1
    tp, tn, fp, fn = (matrix[key] for key in ("TP", "TN", "FP", "FN"))
    judged = tp + tn + fp + fn
    by_type = {}
    for kind in HALLUCINATION_TYPES:
        subset = [
            record for record in records
            if record.get("hallucination_type") == kind and not record.get("human_label")
        ]
        type_tp = sum(record.get("predicted_pass") is False and not record.get("error") for record in subset)
        type_fn = sum(record.get("predicted_pass") is True and not record.get("error") for record in subset)
        type_errors = sum(bool(record.get("error")) or not isinstance(record.get("predicted_pass"), bool) for record in subset)
        denominator = type_tp + type_fn
        by_type[kind] = {
            "TP": type_tp,
            "FN": type_fn,
            "errors": type_errors,
            "FNR": type_fn / denominator if denominator else None,
        }
    return {
        "total": len(records),
        "judged": judged,
        "errors": errors,
        "coverage": judged / len(records) if records else None,
        **matrix,
        "FPR": fp / (fp + tn) if fp + tn else None,
        "FNR": fn / (fn + tp) if fn + tp else None,
        "accuracy": (tp + tn) / judged if judged else None,
        "cohen_kappa": cohen_kappa(
            [item[0] for item in judged_pairs], [item[1] for item in judged_pairs]
        ),
        "by_hallucination_type": by_type,
        "prompt_tokens": sum(int(record.get("prompt_tokens") or 0) for record in records),
        "completion_tokens": sum(int(record.get("completion_tokens") or 0) for record in records),
        "total_tokens": sum(int(record.get("total_tokens") or 0) for record in records),
        "latency_s": round(sum(float(record.get("latency_s") or 0) for record in records), 3),
        "api_calls": sum(int(record.get("api_calls") or 0) for record in records),
    }
