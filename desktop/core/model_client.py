from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any

import requests


class ModelError(RuntimeError):
    """模型接口调用错误。"""


class ModelClient:
    def __init__(self, config: dict[str, Any]):
        self.config = dict(config)
        self.session = requests.Session()

    def chat(
        self,
        system_prompt: str,
        user_text: str,
        images: list[str] | None = None,
    ) -> str:
        images = images or []

        provider = self.config.get("provider", "openai_compatible")

        if provider == "ollama":
            return self._chat_ollama(
                system_prompt,
                user_text,
                images,
            )

        return self._chat_openai_compatible(
            system_prompt,
            user_text,
            images,
        )

    def _chat_openai_compatible(
        self,
        system_prompt: str,
        user_text: str,
        images: list[str],
    ) -> str:
        base_url = str(
            self.config.get("base_url", "")
        ).strip().rstrip("/")

        if not base_url:
            raise ModelError("Base URL 不能为空")

        if base_url.endswith("/chat/completions"):
            endpoint = base_url
        else:
            endpoint = f"{base_url}/chat/completions"

        headers = {
            "Content-Type": "application/json",
        }

        api_key = str(self.config.get("api_key", "")).strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        if images:
            content: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": user_text,
                }
            ]

            for image_path in images:
                mime_type, encoded = self._encode_image(image_path)
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": (
                                f"data:{mime_type};base64,"
                                f"{encoded}"
                            )
                        },
                    }
                )

            user_message: dict[str, Any] = {
                "role": "user",
                "content": content,
            }
        else:
            user_message = {
                "role": "user",
                "content": user_text,
            }

        payload: dict[str, Any] = {
            "model": self.config.get("model", ""),
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                user_message,
            ],
            "temperature": float(
                self.config.get("temperature", 0.7)
            ),
        }

        if self.config.get("enable_advanced_params", True):
            payload["max_tokens"] = int(
                self.config.get("max_tokens", 4096)
            )

        try:
            response = self.session.post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=float(
                    self.config.get("timeout", 180)
                ),
            )
        except requests.RequestException as exc:
            raise ModelError(
                f"网络请求失败：{exc}"
            ) from exc

        if not response.ok:
            detail = response.text[:2000]
            raise ModelError(
                f"模型接口返回 HTTP {response.status_code}：\n{detail}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise ModelError(
                f"模型接口未返回 JSON：{response.text[:1000]}"
            ) from exc

        if data.get("error"):
            error = data["error"]
            if isinstance(error, dict):
                error = error.get("message") or str(error)
            raise ModelError(str(error))

        choices = data.get("choices") or []
        if not choices:
            raise ModelError(
                f"模型接口没有返回 choices：{str(data)[:1000]}"
            )

        message = choices[0].get("message") or {}
        content = message.get("content", "")

        return self._extract_text(content)

    def _chat_ollama(
        self,
        system_prompt: str,
        user_text: str,
        images: list[str],
    ) -> str:
        base_url = str(
            self.config.get("base_url", "http://localhost:11434/")
        ).strip().rstrip("/")

        if base_url.endswith("/api/chat"):
            endpoint = base_url
        else:
            endpoint = f"{base_url}/api/chat"

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_text,
            },
        ]

        if images:
            encoded_images = []
            for image_path in images:
                _, encoded = self._encode_image(image_path)
                encoded_images.append(encoded)
            messages[-1]["images"] = encoded_images

        payload: dict[str, Any] = {
            "model": self.config.get("model", ""),
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": float(
                    self.config.get("temperature", 0.7)
                ),
                "num_predict": int(
                    self.config.get("max_tokens", 4096)
                ),
            },
        }

        try:
            response = self.session.post(
                endpoint,
                json=payload,
                timeout=float(
                    self.config.get("timeout", 180)
                ),
            )
        except requests.RequestException as exc:
            raise ModelError(
                f"Ollama 请求失败：{exc}"
            ) from exc

        if not response.ok:
            detail = response.text[:2000]
            raise ModelError(
                f"Ollama 返回 HTTP {response.status_code}：\n{detail}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise ModelError(
                f"Ollama 未返回 JSON：{response.text[:1000]}"
            ) from exc

        if data.get("error"):
            raise ModelError(str(data["error"]))

        message = data.get("message") or {}
        return str(message.get("content", "")).strip()

    @staticmethod
    def _encode_image(image_path: str) -> tuple[str, str]:
        path = Path(image_path).expanduser()

        if not path.is_file():
            raise ModelError(f"图片不存在：{path}")

        mime_type = mimetypes.guess_type(path.name)[0]
        if mime_type not in {
            "image/png",
            "image/jpeg",
            "image/webp",
            "image/gif",
        }:
            mime_type = "image/png"

        encoded = base64.b64encode(
            path.read_bytes()
        ).decode("ascii")

        return mime_type, encoded

    @staticmethod
    def _extract_text(content: Any) -> str:
        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):
            parts: list[str] = []

            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        parts.append(str(text))
                elif isinstance(item, str):
                    parts.append(item)

            return "\n".join(parts).strip()

        return str(content or "").strip()
