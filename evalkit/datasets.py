"""数据层：加载并校验评测用例（纯数据，不含任何调用逻辑）。"""

import json
from dataclasses import dataclass
from pathlib import Path

REQUIRED_FIELDS = ("id", "input", "expected", "tag")


@dataclass(frozen=True)
class Case:
    id: str
    input: str
    expected: str
    tag: str


def load_cases(path: str | Path, tags: list[str] | None = None) -> list[Case]:
    """从 jsonl 加载用例。tags 非空时只保留指定标签的用例。"""
    path = Path(path)
    cases: list[Case] = []
    seen_ids: set[str] = set()

    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)

        missing = set(REQUIRED_FIELDS) - item.keys()
        if missing:
            raise ValueError(f"{path}:{lineno} 缺少字段 {missing}")
        if item["id"] in seen_ids:
            raise ValueError(f"{path}:{lineno} id 重复: {item['id']}")
        seen_ids.add(item["id"])

        if tags and item["tag"] not in tags:
            continue
        cases.append(Case(**{k: item[k] for k in REQUIRED_FIELDS}))

    return cases
