"""兼容入口：旧代码 `from llm_client import ask_llm` 仍然可用。"""

from evalkit.llm import DEFAULT_MODEL, ask_llm, load_system_prompt

DEFAULT_SYSTEM_PROMPT = load_system_prompt()

__all__ = ["ask_llm", "DEFAULT_MODEL", "DEFAULT_SYSTEM_PROMPT"]
