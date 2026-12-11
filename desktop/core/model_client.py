from __future__ import annotations

import json
from typing import Any, Generator, Union

import requests


class ModelError(RuntimeError):
    pass


def _dig(data: Any, *keys: str) -> Any:
    """按路径安全地取嵌套字典里的值，取不到就返回 None。"""
    cur = data
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _first_not_none(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def _first_text(*values: Any) -> str:
    """取第一个非空字符串；思考内容的字段名各家不同，用它统一兼容。"""
    for value in values:
        if isinstance(value, str) and value:
            return value
    return ""


def extract_usage_details(usage: dict[str, Any]) -> dict[str, Any]:
    """从各家服务商的 usage 里捞出「缓存命中」与「思考」token 数。

    各家字段名不统一，这里按常见写法逐个尝试：
      缓存命中：prompt_tokens_details.cached_tokens（OpenAI / 火山 / 通义 / 智谱）
                prompt_cache_hit_tokens（DeepSeek）
                cached_tokens / prompt_tokens_details.cache_read_input_tokens
      思考 token：completion_tokens_details.reasoning_tokens（OpenAI / 火山 / 通义 / DeepSeek）
                reasoning_tokens / thoughts_token_count / thinking_tokens
    注意：思考 token 已包含在 completion_tokens 内，缓存命中已包含在 prompt_tokens 内，
    这里只是把它们单独拎出来展示，不做任何加减。
    """
    if not isinstance(usage, dict):
        return {}

    cached = _first_not_none(
        _dig(usage, "prompt_tokens_details", "cached_tokens"),
        _dig(usage, "prompt_cache_hit_tokens"),
        _dig(usage, "cached_tokens"),
        _dig(usage, "prompt_tokens_details", "cache_read_input_tokens"),
        _dig(usage, "input_tokens_details", "cached_tokens"),
    )
    reasoning = _first_not_none(
        _dig(usage, "completion_tokens_details", "reasoning_tokens"),
        _dig(usage, "output_tokens_details", "reasoning_tokens"),
        _dig(usage, "reasoning_tokens"),
        _dig(usage, "completion_tokens_details", "reasoning"),
        _dig(usage, "thoughts_token_count"),
        _dig(usage, "thinking_tokens"),
    )

    details: dict[str, Any] = {}
    for name, value in (("cached_tokens", cached), ("reasoning_tokens", reasoning)):
        try:
            if value is not None:
                details[name] = int(value)
        except (TypeError, ValueError):
            pass
    return details


# chat_stream 的分片类型：
#   str  = 正常的文本增量
#   dict = {"type": "usage", "prompt_tokens": ..., "completion_tokens": ...} 服务端返回的真实用量
#        = {"type": "reasoning", "text": "..."} 思考过程（思维链）增量
StreamChunk = Union[str, dict[str, Any]]


class ModelClient:
    def __init__(self, config: dict[str, Any]):
        self.config = dict(config)
        self.session = requests.Session()

    def chat_stream(
        self,
        system_prompt: str,
        user_text: str,
        images_data: list[tuple[str, str]] | None = None,
    ) -> Generator[StreamChunk, None, None]:
        # images_data 格式: [(mime_type, base64_string), ...]
        images_data = images_data or []
        provider = self.config.get("provider", "openai_compatible")

        if provider == "ollama":
            yield from self._chat_ollama_stream(system_prompt, user_text, images_data)
        else:
            yield from self._chat_openai_compatible_stream(system_prompt, user_text, images_data)

    def _chat_openai_compatible_stream(
        self,
        system_prompt: str,
        user_text: str,
        images_data: list[tuple[str, str]],
    ) -> Generator[StreamChunk, None, None]:
        base_url = str(self.config.get("base_url", "")).strip().rstrip("/")
        if not base_url:
            raise ModelError("Base URL 不能为空")

        endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"

        headers = {"Content-Type": "application/json"}
        api_key = str(self.config.get("api_key", "")).strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        if images_data:
            content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
            for mime_type, encoded in images_data:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
                })
            user_message = {"role": "user", "content": content}
        else:
            user_message = {"role": "user", "content": user_text}

        payload: dict[str, Any] = {
            "model": self.config.get("model", ""),
            "messages": [
                {"role": "system", "content": system_prompt},
                user_message,
            ],
            "stream": True,
            # 要求服务端在流结束时附带真实 token 用量
            # （放在 custom_payload 之前，允许用自定义 payload 覆盖）
            "stream_options": {"include_usage": True},
        }

        custom_payload_str = str(self.config.get("custom_payload", "")).strip()
        if custom_payload_str:
            try:
                custom_data = json.loads(custom_payload_str)
                if isinstance(custom_data, dict):
                    payload.update(custom_data)
            except json.JSONDecodeError:
                pass

        try:
            response = self.session.post(
                endpoint, headers=headers, json=payload,
                timeout=float(self.config.get("timeout", 180)), stream=True,
            )
        except requests.RequestException as exc:
            raise ModelError(f"网络请求失败：{exc}") from exc

        # 部分本地/旧版服务不认识 stream_options 会报 400，去掉后重试一次
        if (
            not response.ok
            and response.status_code == 400
            and "stream_options" in payload
            and "stream_options" in response.text.lower()
        ):
            payload.pop("stream_options", None)
            try:
                response = self.session.post(
                    endpoint, headers=headers, json=payload,
                    timeout=float(self.config.get("timeout", 180)), stream=True,
                )
            except requests.RequestException as exc:
                raise ModelError(f"网络请求失败：{exc}") from exc

        if not response.ok:
            raise ModelError(f"模型接口返回 HTTP {response.status_code}：\n{response.text[:2000]}")

        for line in response.iter_lines():
            if not line:
                continue
            line_str = line.decode("utf-8").strip()
            if line_str.startswith("data: "):
                data_str = line_str[6:]
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                    # 真实用量（include_usage 开启后，最后一个分片会带 usage，choices 为空）
                    usage = data.get("usage")
                    if isinstance(usage, dict) and usage:
                        yield {
                            "type": "usage",
                            "prompt_tokens": usage.get("prompt_tokens"),
                            "completion_tokens": usage.get("completion_tokens"),
                            **extract_usage_details(usage),
                        }
                    choices = data.get("choices") or []
                    if choices:
                        choice = choices[0]
                        delta = choice.get("delta") or {}
                        # 思考过程：DeepSeek / 通义 / vLLM 用 reasoning_content，
                        # OpenRouter 用 reasoning，少数实现放在 message 里，也可能叫 thinking
                        reasoning_piece = _first_text(
                            delta.get("reasoning_content"),
                            delta.get("reasoning"),
                            delta.get("thinking"),
                            _dig(choice, "message", "reasoning_content"),
                            _dig(choice, "message", "reasoning"),
                        )
                        if reasoning_piece:
                            yield {"type": "reasoning", "text": reasoning_piece}
                        content_piece = delta.get("content")
                        if content_piece:
                            yield content_piece
                except json.JSONDecodeError:
                    continue

    def _chat_ollama_stream(
        self,
        system_prompt: str,
        user_text: str,
        images_data: list[tuple[str, str]],
    ) -> Generator[StreamChunk, None, None]:
        base_url = str(self.config.get("base_url", "http://localhost:11434/")).strip().rstrip("/")
        endpoint = base_url if base_url.endswith("/api/chat") else f"{base_url}/api/chat"

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]

        if images_data:
            encoded_images = [encoded for _, encoded in images_data]
            messages[-1]["images"] = encoded_images

        payload: dict[str, Any] = {
            "model": self.config.get("model", ""),
            "messages": messages,
            "stream": True,
        }

        custom_payload_str = str(self.config.get("custom_payload", "")).strip()
        if custom_payload_str:
            try:
                custom_data = json.loads(custom_payload_str)
                if isinstance(custom_data, dict):
                    payload.update(custom_data)
            except json.JSONDecodeError:
                pass

        try:
            response = self.session.post(
                endpoint, json=payload, timeout=float(self.config.get("timeout", 180)), stream=True
            )
        except requests.RequestException as exc:
            raise ModelError(f"Ollama 请求失败：{exc}") from exc

        if not response.ok:
            raise ModelError(f"Ollama 返回 HTTP {response.status_code}：\n{response.text[:2000]}")

        for line in response.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line.decode("utf-8"))
                if data.get("error"):
                    raise ModelError(str(data["error"]))
                message = data.get("message") or {}
                # Ollama 的思考模式把思维链放在 message.thinking
                thinking_piece = message.get("thinking")
                if thinking_piece:
                    yield {"type": "reasoning", "text": thinking_piece}
                content_piece = message.get("content")
                if content_piece:
                    yield content_piece
                if data.get("done"):
                    # Ollama 在结束块返回真实用量（含图片 token）
                    prompt_tokens = data.get("prompt_eval_count")
                    completion_tokens = data.get("eval_count")
                    if prompt_tokens is not None or completion_tokens is not None:
                        yield {
                            "type": "usage",
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                        }
                    break
            except json.JSONDecodeError:
                continue
