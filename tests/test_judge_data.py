from collections import Counter

from evalkit.judge_data import load_gold, normalize_text, validate_gold


def test_step4_gold_balance_quotas_and_source_location():
    records = load_gold()
    assert validate_gold(records) == []
    assert Counter(record["human_label"] for record in records) == {True: 25, False: 25}
    negative = Counter(
        record["hallucination_type"] for record in records if not record["human_label"]
    )
    assert negative == {"number": 7, "negation": 6, "condition_to_fact": 6, "scope": 6}
    assert len({(record["premise"], record["hypothesis"]) for record in records}) == 50
    assert all(normalize_text(record["quote"]) for record in records)
    assert all(record["gold_version"] == "v2" for record in records)


def test_v2_known_subject_and_time_terms_are_enforced():
    records = load_gold()
    by_id = {record["id"]: record for record in records}
    expectations = {
        "NEG03_T": "美光", "NEG05_T": "格恩半导体", "CON03_T": "博通",
        "CON04_T": "公司", "SCO05_T": "2026 年第二季度", "CON06_T": "预计",
        "SCO03_T": "宜兴基地", "NEG04_T": "Overpass", "SCO02_T": "三星",
    }
    for case_id, term in expectations.items():
        assert term in by_id[case_id]["required_premise_terms"]
        assert normalize_text(term) in normalize_text(by_id[case_id]["premise"])

    broken = [dict(record) for record in records]
    broken[0]["premise"] = "证据中缺少 143"
    problems = validate_gold(broken)
    assert any("缺必要主体/时间/证据" in problem for problem in problems)
