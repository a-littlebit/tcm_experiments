"""LLM 客户端（OpenAI 兼容协议）。

不引入 langchain/openai 依赖：这里只做一件事——按 OpenAI 协议发一次
/chat/completions 请求。将来若要换回 init_chat_model，只需替换 `chat()`。

配置与用户的 init_chat_model 参数一一对应：
    model="qwen3.8-flash"
    model_provider="openai"
    api_key=os.getenv("DASHSCOPE_API_KEY")
    base_url="https://maas.qianwenaiapi.com/compatible-mode/v1"

省钱措施
--------
1. 响应按 (model, messages) 做内容哈希缓存，重复调用不再花钱。
2. 每次调用记录 token 用量到 `.cache/llm/usage.json`，可随时查看剩余额度。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache" / "llm"
USAGE_FILE = CACHE_DIR / "usage.json"

# 各模型对推理开关的约束不同，实测：
# - qwen3 系列是推理模型，reasoning_tokens 约占 70% 且拖慢响应，必须显式关掉；
# - glm-5.3 反过来，`enable_thinking` 只接受 True，传 False 会 400。
# 所以默认值不能全局统一，按模型查表。
MODEL_EXTRA: dict[str, dict] = {"glm-5.3": {}}
# glm 的 enable_thinking 只能为 True，思维链会吃掉输出预算，
# 900 token 时正文只剩一个 "["。给它单独的预算。
MODEL_MAX_TOKENS: dict[str, int] = {"glm-5.3": 4000}


@dataclass
class LLMConfig:
    model: str = "qwen3.8-flash"
    base_url: str = "https://maas.qianwenaiapi.com/compatible-mode/v1"
    api_key_env: str = "DASHSCOPE_API_KEY"
    timeout: int = 60
    max_tokens: int | None = None
    temperature: float = 0.4
    use_cache: bool = True
    # None = 按 MODEL_EXTRA 查表；显式传入则以此为准
    extra: dict | None = None

    def __post_init__(self) -> None:
        if self.extra is None:
            self.extra = MODEL_EXTRA.get(self.model, {"enable_thinking": False})
        if self.max_tokens is None:
            self.max_tokens = MODEL_MAX_TOKENS.get(self.model, 900)

    @property
    def api_key(self) -> str:
        return os.getenv(self.api_key_env, "")

    def available(self) -> bool:
        return bool(self.api_key)


class LLMError(RuntimeError):
    pass


def _cache_key(cfg: LLMConfig, messages: list[dict]) -> str:
    payload = json.dumps({"model": cfg.model, "messages": messages},
                         ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _read_cache(key: str) -> str | None:
    path = CACHE_DIR / f"{key}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))["content"]
    except Exception:
        return None


def _write_cache(key: str, content: str, usage: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f"{key}.json").write_text(
        json.dumps({"content": content, "usage": usage}, ensure_ascii=False),
        encoding="utf-8",
    )


def _log_usage(usage: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    data = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if USAGE_FILE.exists():
        try:
            data.update(json.loads(USAGE_FILE.read_text(encoding="utf-8")))
        except Exception:
            pass
    data["calls"] += 1
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        data[k] = data.get(k, 0) + int(usage.get(k, 0) or 0)
    data["last_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    USAGE_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def usage_summary() -> dict:
    if not USAGE_FILE.exists():
        return {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    return json.loads(USAGE_FILE.read_text(encoding="utf-8"))


def chat(messages: list[dict], cfg: LLMConfig | None = None) -> str:
    """发一次对话请求。失败抛 LLMError，由调用方降级到模板。"""
    cfg = cfg or LLMConfig()
    if not cfg.available():
        raise LLMError(f"未设置环境变量 {cfg.api_key_env}")

    key = _cache_key(cfg, messages)
    if cfg.use_cache:
        cached = _read_cache(key)
        if cached is not None:
            return cached

    payload: dict = {
        "model": cfg.model,
        "messages": messages,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
    }
    payload.update(cfg.extra or {})
    body = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        f"{cfg.base_url.rstrip('/')}/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg.api_key}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=cfg.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:300]
        raise LLMError(f"HTTP {e.code}: {detail}") from e
    except Exception as e:  # 网络、超时、JSON 解析
        raise LLMError(f"{type(e).__name__}: {e}") from e

    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as e:
        raise LLMError(f"响应格式异常：{str(payload)[:200]}") from e

    if not isinstance(content, str) or not content.strip():
        raise LLMError("模型返回空内容")

    usage = payload.get("usage") or {}
    _log_usage(usage)
    if cfg.use_cache:
        _write_cache(key, content, usage)
    return content
