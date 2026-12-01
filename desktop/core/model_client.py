from __future__ import annotations

import base64
import mimetypes
import io
import json
from pathlib import Path
from typing import Any, Generator

import requests
from PIL import Image


class ModelError(RuntimeError):
    """模型接口调用错误。"""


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
        """流式生成，返回一个生成器，不断产出文字片段。"""
        images = images or []

        provider = self.config.get("provider", "openai_compatible")

        if provider == "ollama":
            yield from self._chat_ollama_stream(
                system_prompt,
                user_text,
                images,
            )
        else:
            yield from self._chat_openai_compatible_stream(
                system_prompt,
                user_text,
                images,
            )

    def _chat_openai_compatible_stream(
        self,
        system_prompt: str,
        user_text: str,
        images: list[str],
    ) -> Generator[str, None, None]:
        base_url = str(self.config.get("base_url", "")).strip().rstrip("/")
        if not base_url:
            raise ModelError("Base URL 不能为空")

        endpoint = (
            base_url if base_url.endswith("/chat/completions") 
            else f"{base_url}/chat/completions"
        )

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

        payload: dict[str, Any] = {
            "model": self.config.get("model", ""),
            "messages": [
                {"role": "system", "content": system_prompt},
                user_message,
            ],
            "temperature": float(self.config.get("temperature", 0.7)),
            "stream": True,  # 开启流式输出
        }

        if self.config.get("enable_advanced_params", True):
            payload["max_tokens"] = int(self.config.get("max_tokens", 4096))

        try:
            response = self.session.post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=float(self.config.get("timeout", 180)),
                stream=True,  # requests 开启流式
            )
        except requests.RequestException as exc:
            raise ModelError(f"网络请求失败：{exc}") from exc

        if not response.ok:
            detail = response.text[:2000]
            raise ModelError(f"模型接口返回 HTTP {response.status_code}：\n{detail}")

        # 逐行解析 SSE (Server-Sent Events) 数据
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
                        content_piece = delta.get("content", "")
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
        base_url = str(
            self.config.get("base_url", "http://localhost:11434/")
        ).strip().rstrip("/")
        
        endpoint = (
            base_url if base_url.endswith("/api/chat") 
            else f"{base_url}/api/chat"
        )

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
            "stream": True,  # 开启流式输出
            "options": {
                "temperature": float(self.config.get("temperature", 0.7)),
                "num_predict": int(self.config.get("max_tokens", 4096)),
            },
        }

        try:
            response = self.session.post(
                endpoint,
                json=payload,
                timeout=float(self.config.get("timeout", 180)),
                stream=True,
            )
        except requests.RequestException as exc:
            raise ModelError(f"Ollama 请求失败：{exc}") from exc

        if not response.ok:
            detail = response.text[:2000]
            raise ModelError(f"Ollama 返回 HTTP {response.status_code}：\n{detail}")

        # 逐行解析 Ollama 的 JSON 流
        for line in response.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line.decode("utf-8"))
                if data.get("error"):
                    raise ModelError(str(data["error"]))
                message = data.get("message") or {}
                content_piece = message.get("content", "")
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
            # 记录原始大小用于控制台打印（后台确认）
            original_size_kb = path.stat().st_size / 1024

            img = Image.open(path)
            
            # 强制转为 RGB，去除透明通道
            if img.mode != "RGB":
                img = img.convert("RGB")

            # 1. 限制初始最大边长为 1024。1024px 对于反推绝对足够，且更容易压进100K
            max_dim = 1024
            if max(img.size) > max_dim:
                img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

            target_bytes = 100 * 1024  # 100KB
            quality = 85

            buffer = io.BytesIO()
            
            # 2. 极限循环压缩
            while True:
                buffer.seek(0)
                buffer.truncate()
                # optimize=True 会进一步优化体积
                img.save(buffer, format="JPEG", quality=quality, optimize=True)
                size = len(buffer.getvalue())

                if size <= target_bytes:
                    break

                if quality > 20:
                    # 每次降 15 的质量，降得更狠
                    quality -= 15
                else:
                    # 如果质量已经压到 20 还不行（极小概率），只能暴力缩小尺寸
                    width, height = img.size
                    new_width = int(width * 0.8)
                    new_height = int(height * 0.8)
                    if new_width < 100 or new_height < 100:
                        break # 极小图兜底
                    img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                    quality = 60

            final_size_kb = len(buffer.getvalue()) / 1024
            print(f"[图片压缩] 原始: {original_size_kb:.1f}KB -> 压缩后: {final_size_kb:.1f}KB")

            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            return "image/jpeg", encoded
        except Exception as exc:
            raise ModelError(f"图片读取或压缩失败：{exc}") from exc
