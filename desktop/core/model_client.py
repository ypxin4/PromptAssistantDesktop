from __future__ import annotations

import json
from typing import Any, Generator

import requests


class ModelError(RuntimeError):
    pass


class ModelClient:
    def __init__(self, config: dict[str, Any]):
        self.config = dict(config)
        self.session = requests.Session()

    def chat_stream(
        self,
        system_prompt: str,
        user_text: str,
        images_data: list[tuple[str, str]] | None = None,
    ) -> Generator[str, None, None]:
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
    ) -> Generator[str, None, None]:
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
                    choices = data.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta", {})
                        # 只提取 content，强行过滤 reasoning_content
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
    ) -> Generator[str, None, None]:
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
                content_piece = message.get("content")
                if content_piece:
                    yield content_piece
                if data.get("done"):
                    break
            except json.JSONDecodeError:
                continue
