from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any, Generator

import requests
from PIL import Image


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
        images: list[str] | None = None,
    ) -> Generator[str, None, None]:
        images = images or []
        provider = self.config.get("provider", "openai_compatible")

        if provider == "ollama":
            yield from self._chat_ollama_stream(system_prompt, user_text, images)
        else:
            yield from self._chat_openai_compatible_stream(system_prompt, user_text, images)

    def _chat_openai_compatible_stream(
        self,
        system_prompt: str,
        user_text: str,
        images: list[str],
    ) -> Generator[str, None, None]:
        base_url = str(self.config.get("base_url", "")).strip().rstrip("/")
        if not base_url:
            raise ModelError("Base URL 不能为空")

        endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"

        headers = {"Content-Type": "application/json"}
        api_key = str(self.config.get("api_key", "")).strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        if images:
            content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
            for image_path in images:
                mime_type, encoded = self._encode_image(image_path)
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
                })
            user_message = {"role": "user", "content": content}
        else:
            user_message = {"role": "user", "content": user_text}

        # 基础 Payload
        payload: dict[str, Any] = {
            "model": self.config.get("model", ""),
            "messages": [
                {"role": "system", "content": system_prompt},
                user_message,
            ],
            "stream": True,
        }

        # 合并用户自定义的高级参数 (如思考模式)
        custom_payload_str = str(self.config.get("custom_payload", "")).strip()
        if custom_payload_str:
            try:
                custom_data = json.loads(custom_payload_str)
                if isinstance(custom_data, dict):
                    payload.update(custom_data)
            except json.JSONDecodeError:
                print(f"警告：自定义参数不是合法的 JSON 格式，已忽略。输入内容: {custom_payload_str}")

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
                        # 优先获取思考过程(reasoning_content)或正文(content)
                        content_piece = delta.get("content") or delta.get("reasoning_content", "")
                        if content_piece:
                            yield content_piece
                except json.JSONDecodeError:
                    continue

    def _chat_ollama_stream(
        self,
        system_prompt: str,
        user_text: str,
        images: list[str],
    ) -> Generator[str, None, None]:
        base_url = str(self.config.get("base_url", "http://localhost:11434/")).strip().rstrip("/")
        endpoint = base_url if base_url.endswith("/api/chat") else f"{base_url}/api/chat"

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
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
                content_piece = message.get("content") or message.get("thinking", "")
                if content_piece:
                    yield content_piece
                if data.get("done"):
                    break
            except json.JSONDecodeError:
                continue

    @staticmethod
    def _encode_image(image_path: str) -> tuple[str, str]:
        path = Path(image_path).expanduser()
        if not path.is_file():
            raise ModelError(f"图片不存在：{path}")

        try:
            img = Image.open(path)
            if img.mode != "RGB":
                img = img.convert("RGB")

            max_dim = 512
            if max(img.size) > max_dim:
                img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

            target_bytes = 40 * 1024  # 40KB
            quality = 80
            buffer = io.BytesIO()
            
            while True:
                buffer.seek(0)
                buffer.truncate()
                img.save(buffer, format="JPEG", quality=quality, optimize=True)
                if len(buffer.getvalue()) <= target_bytes:
                    break
                if quality > 20:
                    quality -= 10
                else:
                    width, height = img.size
                    new_width, new_height = int(width * 0.85), int(height * 0.85)
                    if new_width < 100 or new_height < 100:
                        break
                    img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                    quality = 70

            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            return "image/jpeg", encoded
        except Exception as exc:
            raise ModelError(f"图片读取或压缩失败：{exc}") from exc
