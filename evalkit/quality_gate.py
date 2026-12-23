"""Step 4 RAG 回答的逐句事实支撑质检与最终降级。"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Callable

from judge import JudgeResult

Citation = re.compile(r"\[([^\[\]\s]+)\]")


@dataclass
class ClaimCheck:
    sentence: str
    premise: str = ""
    doc_ids: list[str] = field(default_factory=list)
    fund_evidence_used: bool = False
    verdict: str | None = None
    evidence: str | None = None
    reason: str | None = None
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class QualityAssessment:
    status: str
    checks: list[ClaimCheck] = field(default_factory=list)
    skipped_reason: str | None = None
    supplemental_evidence: list[dict] = field(default_factory=list)

    @property
    def failures(self) -> list[ClaimCheck]:
        return [check for check in self.checks if check.verdict == "Fail" and not check.error]

    @property
    def errors(self) -> list[ClaimCheck]:
        return [check for check in self.checks if check.error]

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "checks": [asdict(check) for check in self.checks],
            "skipped_reason": self.skipped_reason,
            "supplemental_evidence": self.supplemental_evidence,
        }


def split_claims(text: str) -> list[str]:
    """按中文句界和换行拆分，保留句号后的句内 [doc_id]。"""
    claims: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = re.findall(r".+?(?:[。！？!?]+(?:\[[^\[\]\n]+\])*|$)", line)
        claims.extend(part.strip() for part in parts if part.strip())
    return claims


def is_pure_refusal(text: str) -> bool:
    compact = re.sub(r"[\s。！!]", "", text)
    return compact in {
        "资料中未提及",
        "未找到相关资料",
        "该部分未找到原文支撑",
        "无法根据现有资料回答",
    }


def evidence_map(retrieval_trace: list[dict]) -> dict[str, str]:
    evidence: dict[str, str] = {}
    for trace in retrieval_trace:
        for item in trace.get("results") or []:
            doc_id = str(item.get("doc_id", ""))
            text = item.get("text") or item.get("content") or ""
            if doc_id and text:
                evidence[doc_id] = text
    return evidence


def assess_answer(
    answer: str,
    retrieval_trace: list[dict],
    judge_fn: Callable[[str, str], JudgeResult],
    supplemental_evidence: list[dict] | None = None,
) -> QualityAssessment:
    fund_evidence = list(supplemental_evidence or [])
    if is_pure_refusal(answer):
        return QualityAssessment("skipped", skipped_reason="纯拒答",
                                 supplemental_evidence=fund_evidence)
    claims = split_claims(answer)
    if not claims:
        return QualityAssessment("skipped", skipped_reason="无待核验结论",
                                 supplemental_evidence=fund_evidence)
    if len(claims) == 1 and claims[0].endswith(("？", "?")) and not Citation.search(claims[0]):
        return QualityAssessment("skipped", skipped_reason="澄清追问",
                                 supplemental_evidence=fund_evidence)

    available = evidence_map(retrieval_trace)
    fund_text = json.dumps(fund_evidence, ensure_ascii=False) if fund_evidence else ""

    def compose_premise(report_text: str) -> str:
        if not fund_text:
            return report_text
        sections = []
        if report_text.strip():
            sections.append("【研报证据】\n" + report_text)
        sections.append("【基金快照结构化证据】\n" + fund_text)
        return "\n".join(sections)

    checks: list[ClaimCheck] = []
    for sentence in claims:
        cited = Citation.findall(sentence)
        check = ClaimCheck(
            sentence=sentence, doc_ids=cited, fund_evidence_used=bool(fund_text)
        )
        if cited:
            missing = [doc_id for doc_id in cited if doc_id not in available]
            if missing:
                check.error = f"引用未出现在检索结果中: {', '.join(missing)}"
                checks.append(check)
                continue
            report_text = "\n".join(available[doc_id] for doc_id in dict.fromkeys(cited))
        else:
            report_text = "\n".join(available.values())
        check.premise = compose_premise(report_text)
        if not check.premise.strip():
            check.error = "无可用研报或基金证据，不能核验"
            checks.append(check)
            continue
        try:
            judged = judge_fn(check.premise, sentence)
        except Exception as exc:
            judged = JudgeResult(strategy="B", error=f"{type(exc).__name__}: {exc}")
        check.verdict = judged.verdict
        check.evidence = judged.evidence
        check.reason = judged.reason
        check.error = judged.error
        check.prompt_tokens = judged.prompt_tokens
        check.completion_tokens = judged.completion_tokens
        if judged.predicted_pass is None and not check.error:
            check.error = "Judge 未返回有效 Pass/Fail"
        checks.append(check)

    if any(check.verdict == "Fail" and not check.error for check in checks):
        status = "failed"
    elif any(check.error for check in checks):
        status = "unverifiable"
    else:
        status = "passed"
    return QualityAssessment(status, checks=checks, supplemental_evidence=fund_evidence)


def rewrite_feedback(assessment: QualityAssessment, remaining: int) -> str:
    problems = assessment.failures + assessment.errors
    details = []
    for check in problems:
        details.append(
            f"- 原结论：{check.sentence}\n"
            f"  Judge evidence：{check.evidence or '无'}\n"
            f"  失败原因：{check.error or check.reason or '原文不能完整支撑该结论'}"
        )
    message = (
        "以下结论未通过事实支撑检查。请依据已检索研报重写，只修正这些问题，"
        "保留其他有依据内容与正确 [doc_id]；没有依据就删除或明确说未找到支撑，"
        "不得把本反馈当作新的事实来源。\n"
        + "\n".join(details)
    )
    if remaining == 1:
        message += "\n这是最后一次重写机会。"
    return message


def degrade_answer(answer: str, assessment: QualityAssessment) -> str:
    """删除可定位的 Fail 句；保留通过句，Judge 异常只标未核验。"""
    final = answer
    for check in assessment.failures:
        final = final.replace(check.sentence, "")
    final = re.sub(r"\n{3,}", "\n\n", final).strip()
    notes = []
    if assessment.failures:
        notes.append("该部分未找到原文支撑，已删除未通过质检的结论。")
    if assessment.errors:
        notes.append("部分结论质量核验未完成，请人工复核；未将其视为质检通过。")
    if not final:
        final = "该部分未找到原文支撑。"
    if notes:
        final = final + "\n\n" + "\n".join(notes)
    return final
