"""模型层（被测系统 SUT）：统一调用接口 + 重试。

评测系统只通过 ask_llm / ask_llm_async 接触模型，
换 provider 或换模型只需改这里。
"""

import asyncio
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI

load_dotenv()

KIMI_BASE_URL = "https://api.kimi.com/coding/v1"
DEFAULT_MODEL = "k2.8preview"
DEFAULT_SYSTEM_PROMPT_FILE = "prompts/financial_judge_system_v1.txt"
MAX_RETRIES = 3


def load_system_prompt(path: str = DEFAULT_SYSTEM_PROMPT_FILE) -> str:
    return Path(path).read_text(encoding="utf-8").strip()


_sync_client = OpenAI(api_key=os.environ["KIMI_API_KEY"], base_url=KIMI_BASE_URL)
_async_client = AsyncOpenAI(api_key=os.environ["KIMI_API_KEY"], base_url=KIMI_BASE_URL)


def _messages(question: str, system_prompt: str) -> list[dict]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": question})
    return messages


def ask_llm(
    question: str,
    system_prompt: str = "",
    model: str = DEFAULT_MODEL,
    max_retries: int = MAX_RETRIES,
) -> tuple[str, object]:
    """同步调用，返回 (文本, usage)。"""
    for attempt in range(1, max_retries + 1):
        try:
            resp = _sync_client.chat.completions.create(
                model=model, messages=_messages(question, system_prompt)
            )
            return resp.choices[0].message.content.strip(), resp.usage
        except Exception:
            if attempt == max_retries:
                raise
            time.sleep(2**attempt)


async def ask_llm_async(
    question: str,
    system_prompt: str = "",
    model: str = DEFAULT_MODEL,
    max_retries: int = MAX_RETRIES,
) -> tuple[str, object]:
    """异步调用，返回 (文本, usage)。"""
    for attempt in range(1, max_retries + 1):
        try:
            resp = await _async_client.chat.completions.create(
                model=model, messages=_messages(question, system_prompt)
            )
            return resp.choices[0].message.content.strip(), resp.usage
        except Exception:
            if attempt == max_retries:
                raise
            await asyncio.sleep(2**attempt)
