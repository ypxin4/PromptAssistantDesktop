from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import sys
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtCore import QThread, Qt, Signal, QTimer, QBuffer, QEvent
from PySide6.QtGui import (
    QGuiApplication, QIcon, QPixmap, QDragEnterEvent, QDropEvent, QImage, QKeySequence
)
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPlainTextEdit, QPushButton,
    QSplitter, QTabWidget, QVBoxLayout, QWidget, QInputDialog,
    QSizePolicy, QLayout
)
from PySide6.QtCore import QSize

from core.model_client import ModelClient, ModelError
from core.store import (
    get_api_key, load_config,
    load_user_rules, save_config, save_user_rules, set_api_key
)


def get_default_web_drop_dir() -> Path:
    """默认路径：系统文档目录下的 PromptAssistantWebDrops"""
    home = Path.home()
    candidates = [
        home / "Documents",
        home / "文档",
        home / "My Documents",
    ]
    for c in candidates:
        if c.exists():
            return c / "PromptAssistantWebDrops"
    return home / "PromptAssistantWebDrops"


DEFAULT_WEB_DROP_DIR = get_default_web_drop_dir()


def get_web_drop_dir() -> Path:
    """从配置读取自定义路径，不存在则返回默认路径"""
    config = load_config()
    custom_dir = config.get("web_drop_dir", "")
    if custom_dir:
        p = Path(custom_dir)
        if p.is_absolute():
            return p
    return DEFAULT_WEB_DROP_DIR


def set_web_drop_dir(path: Path):
    """保存自定义路径到配置"""
    config = load_config()
    config["web_drop_dir"] = str(path)
    save_config(config)


def _format_to_ext(fmt: str | None) -> str:
    fmt = (fmt or "PNG").upper()
    return {
        "JPEG": "jpg", "JPG": "jpg", "PNG": "png",
        "WEBP": "webp", "GIF": "gif", "BMP": "bmp",
    }.get(fmt, "png")


def save_web_drop_bytes(data: bytes) -> Path | None:
    """保存网页拖拽图片（自动去重）。

    - 用「解码后的像素」算 SHA256 作为文件名，同一张图只会保留一份；
    - 目录里已存在同哈希文件时直接复用，不再新增；
    - 若不是有效图片则返回 None，由调用方决定提示或跳过。
    """
    if not data:
        return None

    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            fmt = im.format
            key = hashlib.sha256(im.convert("RGBA").tobytes()).hexdigest()[:32]
    except Exception:
        return None

    drop_dir = get_web_drop_dir()
    drop_dir.mkdir(parents=True, exist_ok=True)

    # 命中已有文件（兼容旧的时间戳命名）则直接复用
    for exist in drop_dir.glob(f"web_drop_*{key}*"):
        if exist.is_file() and exist.suffix != ".part" and exist.stat().st_size > 0:
            return exist

    path = drop_dir / f"web_drop_{key}.{_format_to_ext(fmt)}"
    try:
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)  # 原子写入，避免产生半截文件
    except Exception:
        return None
    return path


PROVIDER_PRESETS = [
    ("OpenAI 兼容接口", "openai_compatible"),
    ("LM Studio (本地)", "lmstudio"),
]

# 仅用于切换服务商时自动填 Base URL
PROVIDER_DEFAULT_BASE = {
    "lmstudio": "http://127.0.0.1:1234/v1",
}

MAX_BASE_URL_HISTORY = 10


def fetch_model_ids(base_url: str, api_key: str) -> list[str]:
    """向 OpenAI 兼容的 /models 接口拉模型列表。
    先试 {base}/models，再试 {base}/v1/models（兼容各种服务商写法）。
    """
    base = (base_url or "").strip().rstrip("/")
    if not base:
        raise ValueError("请先填写 Base URL")
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")]

    candidates = [f"{base}/models"]
    if not re.search(r"/v\d+$", base):
        candidates.append(f"{base}/v1/models")

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err = ""
    for url in candidates:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                payload = json.loads(resp.read().decode("utf-8", "replace"))
            ids: list[str] = []
            if isinstance(payload, dict):
                data = payload.get("data")
                if isinstance(data, list):
                    for item in data:
                        if isinstance(item, dict):
                            mid = item.get("id") or item.get("model") or item.get("name")
                            if mid:
                                ids.append(str(mid))
                elif isinstance(payload.get("models"), list):
                    for item in payload["models"]:
                        if isinstance(item, dict):
                            mid = item.get("name") or item.get("model") or item.get("id")
                            if mid:
                                ids.append(str(mid))
            if ids:
                return sorted(dict.fromkeys(ids))
            last_err = f"{url} 没返回模型列表"
        except Exception as exc:
            last_err = f"{url} → {exc}"
    raise RuntimeError(last_err or "获取模型列表失败")


class FetchModelsWorker(QThread):
    loaded = Signal(list)
    failed = Signal(str)

    def __init__(self, base_url: str, api_key: str):
        super().__init__()
        self.base_url = base_url
        self.api_key = api_key

    def run(self):
        try:
            self.loaded.emit(fetch_model_ids(self.base_url, self.api_key))
        except Exception as exc:
            self.failed.emit(str(exc))


def open_directory(path: Path):
    """跨平台打开文件夹"""
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        subprocess.run(["open", str(path)])
    elif sys.platform == "win32":
        subprocess.run(["explorer", str(path)])
    else:
        subprocess.run(["xdg-open", str(path)])


def app_icon() -> QIcon:
    """程序图标：desktop/assets/app.ico；文件缺失时返回空图标，不报错。"""
    icon_path = Path(__file__).resolve().parent / "assets" / "app.ico"
    return QIcon(str(icon_path)) if icon_path.exists() else QIcon()


MODERN_QSS = """
QMainWindow { background-color: #f5f6f8; }
QTabWidget::pane { border: 1px solid #e0e0e0; background-color: #ffffff; border-radius: 8px; margin-top: 5px; }
QTabBar::tab { background: transparent; padding: 10px 20px; margin-right: 5px; font-size: 14px; font-weight: 500; color: #555; border-bottom: 3px solid transparent; }
QTabBar::tab:selected { color: #0078d4; border-bottom: 3px solid #0078d4; }
QTabBar::tab:hover:!selected { color: #333; border-bottom: 3px solid #ccc; }
QGroupBox { font-weight: bold; border: 1px solid #e0e0e0; border-radius: 6px; margin-top: 12px; padding-top: 15px; background-color: #ffffff; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; padding: 0 5px; color: #333; }
QLineEdit, QPlainTextEdit { border: 1px solid #ccc; border-radius: 6px; padding: 6px; background-color: #fafafa; font-size: 14px; }
QLineEdit:focus, QPlainTextEdit:focus { border: 1px solid #0078d4; background-color: #ffffff; }
QPushButton { background-color: #ffffff; border: 1px solid #ccc; border-radius: 6px; padding: 8px 16px; font-size: 14px; color: #333; }
QPushButton:hover { background-color: #f0f0f0; border-color: #bbb; }
QPushButton:disabled { background-color: #e0e0e0; color: #999; }
QPushButton#primaryBtn { background-color: #0078d4; color: white; border: none; font-weight: bold; }
QPushButton#primaryBtn:hover { background-color: #005a9e; }
QPushButton#primaryBtn:disabled { background-color: #99c5ec; }
QPushButton#dangerBtn { background-color: #dc3545; color: white; border: none; font-weight: bold; }
QPushButton#dangerBtn:hover { background-color: #c82333; }
QPushButton#actionBtn { background-color: #e6f4ea; color: #1e8e3e; border-color: #1e8e3e; font-weight: 500; }
QPushButton#actionBtn:hover { background-color: #d4edda; }
"""


PAYLOAD_REFERENCE = """一、可关闭模型思考模式
适用：DeepSeek、豆包Seed、GLM-5.2及更早、MiniMax-M3、讯飞星火、腾讯混元Hy3、Kimi原生K2.6、百川M2、小米Mimo系列
{"thinking":{"type":"disabled"}}

适用：Qwen系列、文心ERNIE 4.5-VL等、Kimi百炼部署k2.6/k3.1-pro
{"enable_thinking":false}

适用：腾讯混元Hy4
{"reasoning_effort":"no_think"}

二、不可关闭的模型启用低思考模式（几乎通用）
适用：GLM-5.3/5.3-FLASH/5.3-FLASHX/5.4、MiniMax-M3.1-Flash、Kimi K3/K3.1-Pro/K3.1-Pro-Highspeed、阶跃Step-3.7-Flash/Step-5-Preview、商汤日日新6.8-Flash
{"reasoning_effort":"low"}
"""


def _mime_for_format(fmt: str) -> str:
    mapping = {
        "PNG": "image/png",
        "JPEG": "image/jpeg",
        "JPG": "image/jpeg",
        "WEBP": "image/webp",
        "GIF": "image/gif",
    }
    return mapping.get((fmt or "").upper(), "image/jpeg")


def _flatten_to_rgb(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


@dataclass
class CompressResult:
    mime: str
    base64: str
    pixmap: QPixmap
    size_kb: float
    orig_size_kb: float
    orig_w: int
    orig_h: int
    new_w: int
    new_h: int
    action: str
    kept_original: bool


def compress_image(
    path: str,
    max_dim: int = 1024,
    align: int = 0,
) -> CompressResult:
    path_obj = Path(path)
    orig_bytes = path_obj.read_bytes()
    orig_size = len(orig_bytes)

    img = Image.open(path)
    img.load()
    orig_format = (img.format or "").upper()
    orig_mime = _mime_for_format(orig_format)
    orig_w, orig_h = img.size
    had_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)

    def _pack(final_bytes: bytes, mime: str, new_w: int, new_h: int, action: str) -> CompressResult:
        qimg = QImage.fromData(final_bytes)
        pixmap = QPixmap.fromImage(qimg)
        b64 = base64.b64encode(final_bytes).decode("ascii")
        return CompressResult(
            mime=mime,
            base64=b64,
            pixmap=pixmap,
            size_kb=len(final_bytes) / 1024,
            orig_size_kb=orig_size / 1024,
            orig_w=orig_w,
            orig_h=orig_h,
            new_w=new_w,
            new_h=new_h,
            action=action,
            kept_original=(new_w == orig_w and new_h == orig_h),
        )

    def _original_payload(action: str = "原图直传") -> CompressResult:
        return _pack(orig_bytes, orig_mime, orig_w, orig_h, action)

    short = max(1, min(orig_w, orig_h))
    ratio = max(orig_w, orig_h) / short
    is_long = ratio > 3

    if not is_long and max(orig_w, orig_h) <= max_dim:
        return _original_payload("原图直传（尺寸在阈值内，保留原始清晰度）")

    if is_long:
        target_area = max_dim * max_dim
        scale = (target_area / max(1, orig_w * orig_h)) ** 0.5
        new_w = round(orig_w * scale)
        new_h = round(orig_h * scale)
        long_cap = max_dim * 3
        if max(new_w, new_h) > long_cap:
            s2 = long_cap / max(new_w, new_h)
            new_w = round(new_w * s2)
            new_h = round(new_h * s2)
    else:
        scale = max_dim / max(orig_w, orig_h)
        new_w = round(orig_w * scale)
        new_h = round(orig_h * scale)

    new_w = max(1, new_w)
    new_h = max(1, new_h)

    if align and align > 1:
        new_w = max(align, (new_w // align) * align)
        new_h = max(align, (new_h // align) * align)

    work = _flatten_to_rgb(img)
    resized = work.resize((new_w, new_h), Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    if orig_format == "PNG":
        resized.save(buffer, format="PNG", optimize=True)
        out_mime = "image/png"
        out_fmt = "PNG(无损)"
    else:
        resized.save(buffer, format="JPEG", quality=95, optimize=True, subsampling=0)
        out_mime = "image/jpeg"
        out_fmt = "JPEG(q95)"
    final_bytes = buffer.getvalue()

    parts = []
    parts.append("超长图按面积缩放" if is_long else "等比缩放")
    if had_alpha:
        parts.append("透明转白底")
    if align and align > 1:
        parts.append(f"{align}对齐")
    parts.append(out_fmt)
    action = "，".join(parts)

    return _pack(final_bytes, out_mime, new_w, new_h, action)


def append_stream_text(edit: QPlainTextEdit, text: str) -> None:
    """流式追加文本，并照顾用户的滚动位置。

    规则：如果追加前光标/视口就在最底部，就跟着往下走（自动跟随）；
    如果用户已经往上翻看，就原样保持滚动条位置，不把视图拽回底部。
    插入时用独立游标，避免 setTextCursor / ensureCursorVisible 强制滚动。
    """
    if not text:
        return
    bar = edit.verticalScrollBar()
    # QPlainTextEdit 的纵向滚动条以「行」为单位，这里用严格贴底判断：
    # 只要用户往上翻了一行，就不再打断他
    at_bottom = bar.value() >= bar.maximum()
    keep_value = bar.value()

    cursor = edit.textCursor()
    cursor.movePosition(cursor.MoveOperation.End)
    cursor.insertText(text)

    if at_bottom:
        bar.setValue(bar.maximum())
    else:
        bar.setValue(keep_value)


class BoundedTextEdit(QPlainTextEdit):
    def sizeHint(self) -> QSize:
        return QSize(320, 160)

    def minimumSizeHint(self) -> QSize:
        return QSize(80, 60)


# 中日韩文字（含假名、谚文）与全角符号：估算时按「1 字 ≈ 1 Token」计
_CJK_RE = re.compile(
    r"[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff"
    r"\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]"
)


def estimate_tokens(text: str) -> int:
    """本地粗估 token 数（服务端未返回真实用量时的兜底）。

    经验值：中日韩文字约 1 字 ≈ 1 Token；其余字符约 4 个 ≈ 1 Token。
    注意：此估算不含图片所占 token；服务端返回真实用量时不再使用本函数。
    """
    if not text:
        return 0
    cjk_count = len(_CJK_RE.findall(text))
    other_count = len(text) - cjk_count
    return cjk_count + (other_count + 3) // 4


class GenerateWorker(QThread):
    chunk_received = Signal(str)
    reasoning_received = Signal(str)   # 思考过程（思维链）增量
    usage_received = Signal(dict)      # 服务端返回的真实 token 用量
    failed = Signal(str)

    def __init__(self, config: dict[str, Any], system_prompt: str, user_text: str, images_data: list[tuple[str, str]]):
        super().__init__()
        self.config = dict(config)
        self.system_prompt = system_prompt
        self.user_text = user_text
        self.images_data = list(images_data)

    def run(self):
        try:
            client = ModelClient(self.config)
            for chunk in client.chat_stream(self.system_prompt, self.user_text, self.images_data):
                if isinstance(chunk, dict):
                    if chunk.get("type") == "reasoning":
                        self.reasoning_received.emit(str(chunk.get("text") or ""))
                    else:
                        self.usage_received.emit(chunk)   # 用量分片
                else:
                    self.chunk_received.emit(chunk)
        except ModelError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"未预期的错误：{exc}")


class ImageDropArea(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.StrongFocus)   # 让图片区能接收 Ctrl+V
        self.setObjectName("ImageDropArea")
        self.image_path = ""
        self.current_pixmap: QPixmap | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)

        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.info_label = QLabel(self)
        self.info_label.setAlignment(Qt.AlignCenter)
        self.info_label.setWordWrap(True)
        self.info_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.info_label.setFixedHeight(64)

        layout.addWidget(self.image_label, 1)
        layout.addWidget(self.info_label, 0)
        self._set_default_style()
        self.clear_image()

    def _set_default_style(self):
        self.setStyleSheet("QWidget#ImageDropArea { border: 2px dashed #b0b0b0; border-radius: 12px; background-color: #f9f9f9; }")
        self.info_label.setStyleSheet("color: #777; font-size: 13px; border: none; background: transparent;")
        self.image_label.setStyleSheet("border: none; background: transparent; color: #777; font-size: 15px;")

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls() or event.mimeData().hasHtml() or event.mimeData().hasImage() or event.mimeData().hasText():
            event.acceptProposedAction()
            self.setStyleSheet("QWidget#ImageDropArea { border: 2px dashed #0078d4; background-color: #e5f1fb; }")
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self._set_default_style()

    def _set_from_qimage(self, qimg: QImage) -> bool:
        """把内存中的 QImage 去重保存后设为当前图片。"""
        if qimg is None or qimg.isNull():
            return False
        buf = QBuffer()
        buf.open(QBuffer.ReadWrite)
        if not qimg.save(buf, "PNG"):
            return False
        path = save_web_drop_bytes(bytes(buf.data()))
        if path is not None:
            self.set_image(str(path))
            return True
        return False

    def _try_from_image_data(self) -> bool:
        if not self.mimeData.hasImage():
            return False
        data = self.mimeData.imageData()
        qimg = data.toImage() if isinstance(data, QPixmap) else QImage(data)
        return self._set_from_qimage(qimg)

    def _try_from_urls(self) -> bool:
        for url in self.mimeData.urls():
            path = url.toLocalFile()
            if path:
                try:
                    with Image.open(path) as _test:
                        _test.verify()
                except Exception:
                    continue
                self.set_image(path)
                return True

            http_url = url.toString()
            if http_url.startswith("http://") or http_url.startswith("https://"):
                try:
                    req = urllib.request.Request(
                        http_url,
                        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
                    )
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        data = resp.read()
                    saved = save_web_drop_bytes(data)
                    if saved is not None:
                        self.set_image(str(saved))
                        return True
                except Exception:
                    pass
        return False

    def _try_from_html(self) -> bool:
        html = self.mimeData.html()
        if html:
            match = re.search(r'<img[^>]+src\s*=\s*["\']([^"\']+)["\']', html, re.IGNORECASE)
            if match:
                src = match.group(1)
                if not src.startswith("http://") and not src.startswith("https://") and not src.startswith("//"):
                    try:
                        with Image.open(src) as _test:
                            _test.verify()
                        self.set_image(src)
                        return True
                    except Exception:
                        pass

                full_url = src
                if full_url.startswith("//"):
                    full_url = "https:" + full_url
                if full_url.startswith("http://") or full_url.startswith("https://"):
                    try:
                        req = urllib.request.Request(
                            full_url,
                            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
                        )
                        with urllib.request.urlopen(req, timeout=10) as resp:
                            data = resp.read()
                        saved = save_web_drop_bytes(data)
                        if saved is not None:
                            self.set_image(str(saved))
                            return True
                    except Exception:
                        pass
        return False

    def paste_from_clipboard(self) -> bool:
        """从系统剪贴板读取图片。

        支持：
        - 截图 / 复制的图片数据（QQ、微信、系统截图等）
        - 在资源管理器中复制的本地图片文件
        - 复制的网页图片地址（http/https）
        """
        mime = QGuiApplication.clipboard().mimeData()
        if mime is None:
            return False

        # 1) 剪贴板里直接是图片数据（最常见：截图后 Ctrl+V）
        if mime.hasImage():
            data = mime.imageData()
            qimg = data.toImage() if isinstance(data, QPixmap) else QImage(data)
            if not qimg.isNull() and self._set_from_qimage(qimg):
                return True

        # 2) 剪贴板里是文件路径（资源管理器里复制了图片文件）
        if mime.hasUrls():
            for url in mime.urls():
                path = url.toLocalFile()
                if path:
                    try:
                        with Image.open(path) as _test:
                            _test.verify()
                    except Exception:
                        continue
                    self.set_image(path)
                    return True

                http_url = url.toString()
                if http_url.startswith("http://") or http_url.startswith("https://"):
                    try:
                        req = urllib.request.Request(
                            http_url,
                            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
                        )
                        with urllib.request.urlopen(req, timeout=10) as resp:
                            data = resp.read()
                        saved = save_web_drop_bytes(data)
                        if saved is not None:
                            self.set_image(str(saved))
                            return True
                    except Exception:
                        pass

        # 3) 剪贴板里是图片 URL 文本
        text = mime.text().strip() if mime.hasText() else ""
        if text.startswith("http://") or text.startswith("https://"):
            try:
                req = urllib.request.Request(
                    text,
                    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = resp.read()
                saved = save_web_drop_bytes(data)
                if saved is not None:
                    self.set_image(str(saved))
                    return True
            except Exception:
                pass

        return False

    def dropEvent(self, event: QDropEvent):
        self.mimeData = event.mimeData()

        if self._try_from_image_data():
            self._set_default_style()
            return

        if self._try_from_urls():
            self._set_default_style()
            return

        if self._try_from_html():
            self._set_default_style()
            return

        text = self.mimeData.text().strip()
        if text.startswith("http://") or text.startswith("https://"):
            try:
                req = urllib.request.Request(
                    text,
                    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = resp.read()
                saved = save_web_drop_bytes(data)
                if saved is not None:
                    self.set_image(str(saved))
                    self._set_default_style()
                    return
            except Exception:
                pass

        QMessageBox.warning(self, "提示", "无法识别该拖拽内容为图片，请尝试其他方式")
        self._set_default_style()

    def mousePressEvent(self, event):
        # 单击先获取焦点，之后可直接 Ctrl+V；打开文件改为双击
        if event.button() == Qt.LeftButton:
            self.setFocus(Qt.MouseFocusReason)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            parent = self.parent()
            while parent and not hasattr(parent, "_choose_image"):
                parent = parent.parent()
            if parent:
                parent._choose_image()

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.Paste):
            if self.paste_from_clipboard():
                self._set_default_style()
            else:
                QMessageBox.warning(self, "提示", "剪贴板中没有可用的图片")
            return
        super().keyPressEvent(event)

    def _update_pixmap(self):
        if self.current_pixmap and not self.current_pixmap.isNull():
            if self.image_label.width() > 50 and self.image_label.height() > 50:
                scaled = self.current_pixmap.scaled(
                    self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
                self.image_label.setPixmap(scaled)
            else:
                QTimer.singleShot(50, self._update_pixmap)

    def _current_max_dim(self) -> int:
        parent = self.parent()
        while parent and not hasattr(parent, "_compress_max_dim"):
            parent = parent.parent()
        if parent:
            return parent._compress_max_dim()
        return 1024

    def _current_drop_dir_name(self) -> str:
        parent = self.parent()
        while parent and not hasattr(parent, "_drop_dir_name"):
            parent = parent.parent()
        if parent:
            return parent._drop_dir_name()
        return "PromptAssistantWebDrops"

    def set_image(self, path: str):
        self.image_path = path
        qimg = QImage(path)
        if not qimg.isNull():
            self.current_pixmap = QPixmap.fromImage(qimg)
            self.setToolTip(path)
            try:
                with Image.open(path) as _im:
                    w, h = _im.size
                file_size_kb = Path(path).stat().st_size / 1024
                size_text = f"{file_size_kb/1024:.2f}MB" if file_size_kb > 1024 else f"{file_size_kb:.0f}KB"
                max_dim = self._current_max_dim()
                saved_icon = " ｜ 💾已存"
                self.info_label.setText(
                    f"原图 {w}x{h}px ｜ {size_text}{saved_icon}\n"
                    f"点击运行后自动处理（超 {max_dim}px 时缩放，PNG无损）"
                )
            except Exception:
                pass
            QTimer.singleShot(10, self._update_pixmap)
        else:
            self.image_label.setText("图片加载失败")

    def show_compressed_image(self, result: CompressResult):
        self.current_pixmap = result.pixmap
        if result.kept_original and result.orig_w == result.new_w and result.orig_h == result.new_h:
            dim_text = f"{result.new_w}x{result.new_h}px（未缩放）"
        else:
            dim_text = f"{result.orig_w}x{result.orig_h}px → {result.new_w}x{result.new_h}px"
        self.info_label.setText(
            f"处理完成：{dim_text} ｜ 发送 {result.size_kb:.1f}KB\n"
            f"{result.action}，发送给 AI 的就是这张图"
        )
        QTimer.singleShot(10, self._update_pixmap)

    def clear_image(self):
        self.image_path = ""
        self.current_pixmap = None
        self.image_label.clear()
        self.image_label.setText("将图片拖拽至此\n或点击后按 Ctrl+V 粘贴（双击浏览文件）")
        self.info_label.setText(
            "支持：拖拽 / 粘贴（Ctrl+V）/ 双击选择本地图片\n"
            "网页图片自动保存到 文档/PromptAssistantWebDrops/"
        )

    def resizeEvent(self, event):
        self._update_pixmap()
        super().resizeEvent(event)


class TaskPage(QWidget):
    # 「补充编辑要求」旁边那个小保存按钮的两种样式（常态 / 保存成功的绿色反馈）
    SAVE_BTN_STYLE = "QPushButton { padding: 3px 12px; font-size: 12px; }"
    SAVE_BTN_STYLE_OK = (
        "QPushButton { padding: 3px 12px; font-size: 12px;"
        " background-color: #e6f4ea; color: #1e8e3e; border-color: #1e8e3e; font-weight: bold; }"
    )

    def __init__(self, mode: str, title: str, rule_items: list[tuple[str, str]] | None = None, default_rule_id: str | None = None):
        super().__init__()
        self.mode = mode
        self.rule_items = rule_items or []
        self.original_btn_text = f"生成：{title}"

        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        layout.setContentsMargins(15, 15, 15, 15)

        if self.rule_items:
            rule_box = QGroupBox("规则")
            rule_layout = QHBoxLayout(rule_box)
            self.rule_combo = QComboBox()
            for label, rule_id in self.rule_items:
                self.rule_combo.addItem(label, rule_id)
            if default_rule_id is not None:
                idx = self.rule_combo.findData(default_rule_id)
                if idx >= 0:
                    self.rule_combo.setCurrentIndex(idx)
            rule_layout.addWidget(self.rule_combo, 1)
            layout.addWidget(rule_box)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.source_edit = BoundedTextEdit()
        self.source_edit.setPlaceholderText(
            "在这里粘贴或输入需要优化的提示词…" if mode == "expand" else "输入编辑要求（可选）"
        )
        self.output_edit = BoundedTextEdit()
        self.output_edit.setReadOnly(True)
        self.output_edit.setPlaceholderText("生成的提示词将在此处实时显示...")

        # 输出框下方的统计条：模型 / Token（含缓存命中与思考）/ 字数 / 耗时，压成一行显示
        self.stats_label = QLabel()
        self.stats_label.setWordWrap(False)
        self.stats_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.stats_label.setText("生成完成后将在此显示：模型、Token（含缓存命中与思考）、字数、耗时")
        self.stats_label.setStyleSheet(
            "color: #666; background-color: #f6f7f9; border: 1px solid #e2e5ea;"
            " border-radius: 6px; padding: 3px 8px; font-size: 11px;"
        )
        self.stats_label.setToolTip(
            "模型名为本次请求实际使用的模型（设置页保存的那个）。\n"
            "「输入」含系统提示词与图片，「输出」为生成文本；两者之和即本次总量。\n"
            "命中 = 服务端缓存命中的提示词 token（按缓存价计费的部分），由服务商返回。\n"
            "思考 = 本次推理/思维链消耗的 token，已包含在「输出」里（正文见「思考过程」框）。\n"
            "「命中」「思考」显示「—」表示服务商这次没有回传该字段，并不代表是 0（0 会照原样显示 0）。\n"
            "服务端不返回用量时退回本地估算：中日韩文字约 1 字≈1 Token、其余约 4 字符≈1 Token，不含图片，也不显示命中/思考。"
        )

        # 思考过程框：默认隐藏，只有本次响应真的流出了 reasoning 才显示
        self.reasoning_container = QWidget()
        reasoning_layout = QVBoxLayout(self.reasoning_container)
        reasoning_layout.setContentsMargins(0, 0, 0, 0)
        reasoning_layout.setSpacing(4)

        reasoning_header = QHBoxLayout()
        reasoning_header.setContentsMargins(0, 0, 0, 0)
        reasoning_header.setSpacing(8)
        reasoning_header.addWidget(QLabel("思考过程："))
        reasoning_header.addStretch(1)
        self.reasoning_toggle = QPushButton("收起")
        self.reasoning_toggle.setToolTip("收起 / 展开思考内容")
        self.reasoning_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reasoning_toggle.setStyleSheet(self.SAVE_BTN_STYLE)
        self.reasoning_toggle.clicked.connect(self._toggle_reasoning)
        reasoning_header.addWidget(self.reasoning_toggle)
        reasoning_layout.addLayout(reasoning_header)

        self.reasoning_edit = BoundedTextEdit()
        self.reasoning_edit.setReadOnly(True)
        self.reasoning_edit.setPlaceholderText("模型返回的思考过程会在这里实时滚动显示")
        self.reasoning_edit.setFixedHeight(120)
        self.reasoning_edit.setStyleSheet(
            "QPlainTextEdit { background-color: #fbfbfc; border: 1px solid #e2e5ea;"
            " border-radius: 6px; padding: 6px; font-size: 12px; color: #555; }"
        )
        reasoning_layout.addWidget(self.reasoning_edit)
        self.reasoning_container.setVisible(False)

        if mode == "caption":
            self.image_drop = ImageDropArea(self)
            right_widget = QWidget()
            right_layout = QVBoxLayout(right_widget)
            right_layout.setContentsMargins(0, 0, 0, 0)

            # 「补充编辑要求」标题行：右边放一个小号保存按钮
            source_header = QHBoxLayout()
            source_header.setContentsMargins(0, 0, 0, 0)
            source_header.setSpacing(8)
            source_header.addWidget(QLabel("补充编辑要求："))
            source_header.addStretch(1)
            self.save_source_button = QPushButton("保存要求")
            self.save_source_button.setToolTip("把「补充编辑要求」记在软件里，下次打开自动填回这个框")
            self.save_source_button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.save_source_button.setStyleSheet(self.SAVE_BTN_STYLE)
            source_header.addWidget(self.save_source_button)
            right_layout.addLayout(source_header)

            right_layout.addWidget(self.source_edit, 1)
            right_layout.addWidget(self.reasoning_container)
            right_layout.addWidget(QLabel("生成结果："))
            right_layout.addWidget(self.output_edit, 2)
            right_layout.addWidget(self.stats_label)
            self.splitter.addWidget(self.image_drop)
            self.splitter.addWidget(right_widget)
            self.splitter.setSizes([500, 700])
        else:
            # 提示词优化页：左边上大框放提示词、下面小框放其他要求；右边思考过程独立一行，下面是结果
            input_group = QGroupBox("提示词输入")
            input_layout = QVBoxLayout(input_group)
            input_layout.addWidget(self.source_edit, 1)

            self.extra_edit = BoundedTextEdit()
            self.extra_edit.setPlaceholderText("其他要求（可选）：比如风格、画面比例、不要出现什么…")
            self.extra_edit.setFixedHeight(90)
            input_layout.addWidget(QLabel("其他要求："))
            input_layout.addWidget(self.extra_edit)

            output_group = QGroupBox("生成结果")
            output_layout = QVBoxLayout(output_group)
            output_layout.addWidget(self.output_edit)
            output_layout.addWidget(self.stats_label)

            right_widget = QWidget()
            right_layout = QVBoxLayout(right_widget)
            right_layout.setContentsMargins(0, 0, 0, 0)
            right_layout.addWidget(self.reasoning_container)
            right_layout.addWidget(output_group, 1)

            self.splitter.addWidget(input_group)
            self.splitter.addWidget(right_widget)
            self.splitter.setSizes([600, 600])

        layout.addWidget(self.splitter, 1)

        button_row = QHBoxLayout()
        if mode == "caption":
            self.browse_button = QPushButton("浏览图片")
            self.browse_button.clicked.connect(self._choose_image)
            button_row.addWidget(self.browse_button)

            self.paste_button = QPushButton("粘贴图片 (Ctrl+V)")
            self.paste_button.setObjectName("actionBtn")
            self.paste_button.clicked.connect(self._paste_image)
            button_row.addWidget(self.paste_button)

            self.open_web_drops_button = QPushButton("📁 打开网页图片目录")
            self.open_web_drops_button.setObjectName("actionBtn")
            self.open_web_drops_button.clicked.connect(self._open_web_drops)
            button_row.addWidget(self.open_web_drops_button)

        self.generate_button = QPushButton(self.original_btn_text)
        self.generate_button.setObjectName("primaryBtn")
        self.generate_button.setMinimumHeight(40)

        self.copy_button = QPushButton("复制结果")
        self.copy_button.clicked.connect(self._copy_result)

        save_button = QPushButton("保存结果")
        save_button.clicked.connect(self._save_result)

        button_row.addWidget(self.generate_button, 1)
        button_row.addWidget(self.copy_button)
        button_row.addWidget(save_button)
        layout.addLayout(button_row)

    def append_reasoning(self, text: str):
        """把流式思考片段追加进思考框；首次收到时自动显示出来。"""
        if not text:
            return
        if self.reasoning_container.isHidden():
            self.reasoning_container.setVisible(True)
            self.reasoning_edit.setVisible(True)
            self.reasoning_toggle.setText("收起")
        append_stream_text(self.reasoning_edit, text)

    def reset_reasoning(self):
        """开始新一轮生成前清空并隐藏思考框。"""
        self.reasoning_edit.clear()
        self.reasoning_edit.setVisible(True)
        self.reasoning_toggle.setText("收起")
        self.reasoning_container.setVisible(False)

    def _toggle_reasoning(self):
        """收起 / 展开思考正文（标题行始终保留）。"""
        collapsed = not self.reasoning_edit.isHidden()
        self.reasoning_edit.setVisible(not collapsed)
        self.reasoning_toggle.setText("展开" if collapsed else "收起")

    def _copy_result(self):
        content = self.output_edit.toPlainText().strip()
        if not content:
            QMessageBox.warning(self, "提示", "当前没有可复制的结果")
            return

        QGuiApplication.clipboard().setText(content)

        self.copy_button.setText("已复制")
        self.copy_button.setStyleSheet("background-color: #e6f4ea; color: #1e8e3e; border-color: #1e8e3e; font-weight: bold;")

        def reset_button():
            self.copy_button.setText("复制结果")
            self.copy_button.setStyleSheet("")

        QTimer.singleShot(1500, reset_button)

    def _choose_image(self):
        filename, _ = QFileDialog.getOpenFileName(self, "选择参考图片", "", "图片 (*.png *.jpg *.jpeg *.webp *.gif);;所有文件 (*.*)")
        if filename:
            self.image_drop.set_image(filename)

    def _paste_image(self):
        if not self.image_drop.paste_from_clipboard():
            QMessageBox.information(
                self, "提示",
                "剪贴板中没有可用的图片。\n请先截图或复制一张图片再试。"
            )

    def _open_web_drops(self):
        try:
            drop_dir = get_web_drop_dir()
            open_directory(drop_dir)
        except Exception as e:
            QMessageBox.warning(self, "打开失败", f"无法打开目录：{e}\n\n路径为：{get_web_drop_dir()}")

    def flash_saved(self, text: str = "已保存"):
        """按钮短暂变成绿色的「已保存 / 已清空」，再恢复原样。"""
        button = self.save_source_button
        button.setText(text)
        button.setStyleSheet(self.SAVE_BTN_STYLE_OK)

        def reset_button():
            button.setText("保存要求")
            button.setStyleSheet(self.SAVE_BTN_STYLE)

        QTimer.singleShot(1500, reset_button)

    def _save_result(self):
        content = self.output_edit.toPlainText().strip()
        if not content:
            QMessageBox.warning(self, "提示", "当前没有可保存的结果")
            return
        filename, _ = QFileDialog.getSaveFileName(self, "保存结果", "提示词结果.txt", "文本文件 (*.txt);;所有文件 (*.*)")
        if filename:
            Path(filename).write_text(content, encoding="utf-8")


class ModelComboBox(QComboBox):
    """模型下拉框：展开后在列表顶部提供搜索框，输入关键字即时过滤列表。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._search_edit: QLineEdit | None = None
        self._full_items: list = []
        self.activated.connect(self._on_item_picked)

    # ---------- 对外 ----------

    def set_full_models(self, models: list):
        """刷新模型后保存完整列表，并按搜索框当前内容重新过滤。"""
        self._full_items = list(models)
        if self._search_edit is not None:
            self._apply_filter(self._search_edit.text())

    def clear_search(self):
        if self._search_edit is not None and self._search_edit.text():
            self._search_edit.clear()

    # ---------- 弹出层 ----------

    def showPopup(self):
        self._ensure_search_box()
        super().showPopup()
        if self._search_edit is not None:
            # 展开即可直接输入，无需先点搜索框
            self._search_edit.setFocus(Qt.FocusReason.PopupFocusReason)
            self._search_edit.selectAll()

    def _ensure_search_box(self):
        if not self._full_items:
            return  # 还没刷新过模型，列表只有一条，不需要搜索
        view = self.view()
        container = view.parentWidget() if view is not None else None
        layout = container.layout() if container is not None else None
        if layout is None:
            return
        if self._search_edit is None:
            edit = QLineEdit(container)
            edit.setObjectName("modelPopupSearch")
            edit.setPlaceholderText("输入关键字过滤模型列表，如 m2.5")
            edit.setClearButtonEnabled(True)
            edit.textChanged.connect(self._apply_filter)
            edit.installEventFilter(self)
            self._search_edit = edit
        elif self._search_edit.parentWidget() is not container:
            self._search_edit.setParent(container)
        if layout.indexOf(self._search_edit) < 0:
            layout.insertWidget(0, self._search_edit)

    def _apply_filter(self, text: str = ""):
        if not self._full_items:
            return
        needle = (text or "").strip().lower()
        if needle:
            wanted = [m for m in self._full_items if needle in m.lower()]
        else:
            wanted = list(self._full_items)
        if wanted == [self.itemText(i) for i in range(self.count())]:
            return
        keep = self.currentText()
        self.blockSignals(True)
        super().clear()
        for m in wanted:
            self.addItem(m)
        self.blockSignals(False)
        if keep:
            # 可编辑下拉：只改显示文本，不会往列表里新增条目
            self.setCurrentText(keep)

    def _on_item_picked(self, _index: int):
        # 从列表里选中模型后清空搜索，下次展开是完整列表
        self.clear_search()

    # ---------- 搜索框里的键盘操作 ----------

    def eventFilter(self, obj, event):
        if obj is self._search_edit and event.type() == QEvent.KeyPress:
            view = self.view()
            model = view.model()
            key = event.key()
            if key in (Qt.Key_Down, Qt.Key_Up) and model is not None and model.rowCount() > 0:
                cur = view.currentIndex()
                if cur.isValid():
                    row = cur.row() + (1 if key == Qt.Key_Down else -1)
                else:
                    row = 0 if key == Qt.Key_Down else model.rowCount() - 1
                row = max(0, min(row, model.rowCount() - 1))
                idx = model.index(row, 0)
                view.setCurrentIndex(idx)
                view.scrollTo(idx)
                return True
            if key in (Qt.Key_Return, Qt.Key_Enter):
                cur = view.currentIndex()
                if not cur.isValid() and model is not None and model.rowCount() > 0:
                    cur = model.index(0, 0)
                if cur.isValid():
                    self.setCurrentIndex(cur.row())
                self.hidePopup()
                self.clear_search()
                return True
            if key == Qt.Key_Escape:
                self.hidePopup()
                return True
        return super().eventFilter(obj, event)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("提示词小助手 Desktop")
        self.setWindowIcon(app_icon())
        self.resize(1300, 850)
        self.setMinimumSize(1000, 700)
        self.config = load_config()
        self.api_key = get_api_key(self.config)
        self.rules = load_user_rules()

        self.worker: GenerateWorker | None = None
        self.active_output: QPlainTextEdit | None = None
        self.active_stats_label: QLabel | None = None
        self.active_page: TaskPage | None = None
        self._gen_input_tokens = 0
        self._gen_usage: dict | None = None
        self._gen_started_at = 0.0
        self.generate_buttons: list[QPushButton] = []
        self._models_worker: FetchModelsWorker | None = None
        self._notes_editing = False
        self._build_ui()
        self.centralWidget().layout().setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        QApplication.instance().installEventFilter(self)

    def eventFilter(self, obj, event):
        # 图片反推页：在非文本输入控件上按 Ctrl+V，直接粘贴剪贴板图片
        if event.type() == QEvent.KeyPress and event.matches(QKeySequence.Paste):
            page = getattr(self, "caption_page", None)
            if (page is not None and getattr(self, "tabs", None) is not None
                    and self.tabs.currentWidget() is page):
                focus = QApplication.focusWidget()
                # 焦点在文本框/输入框时放行，保持正常文字粘贴
                if not isinstance(focus, (QLineEdit, QPlainTextEdit)):
                    if page.image_drop.paste_from_clipboard():
                        return True
        return super().eventFilter(obj, event)

    def _save_caption_requirement(self):
        """把「补充编辑要求」记进配置，下次打开软件自动填回输入框。"""
        page = self.caption_page
        text = page.source_edit.toPlainText().strip()
        self.config["caption_requirement"] = text
        try:
            save_config(self.config)
        except Exception as exc:
            QMessageBox.warning(self, "保存失败", f"无法写入配置：{exc}")
            return
        # 存空内容等于取消记住，给个不一样的反馈
        page.flash_saved("已保存" if text else "已清空")

    def _compress_max_dim(self) -> int:
        try:
            return max(64, int(self.config.get("compress_max_dim", 1024)))
        except Exception:
            return 1024

    def _compress_align(self) -> int:
        try:
            v = int(self.config.get("compress_align", 0))
            return v if v >= 0 else 0
        except Exception:
            return 0

    def _drop_dir_name(self) -> str:
        return get_web_drop_dir().name

    def _build_ui(self):
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 10, 10, 10)
        self.setCentralWidget(central)

        tabs = QTabWidget()
        self.tabs = tabs
        layout.addWidget(tabs)

        expand_items = self._get_prompt_items("expand_prompts")
        caption_items = self._get_prompt_items("vision_prompts")
        default_sel = self.rules.get("default_selection", {}) or {}

        self.caption_page = TaskPage("caption", "图片反推", caption_items, default_sel.get("vision_prompts"))
        self.caption_page.generate_button.clicked.connect(lambda: self._run_task(self.caption_page))
        self.caption_page.save_source_button.clicked.connect(self._save_caption_requirement)
        # 上次保存过的「补充编辑要求」自动填回，省得每次重打
        saved_requirement = str(self.config.get("caption_requirement", "") or "")
        if saved_requirement:
            self.caption_page.source_edit.setPlainText(saved_requirement)
        tabs.addTab(self.caption_page, "图片反推")

        self.expand_page = TaskPage("expand", "提示词优化", expand_items, default_sel.get("expand_prompts"))
        self.expand_page.generate_button.clicked.connect(lambda: self._run_task(self.expand_page))
        tabs.addTab(self.expand_page, "提示词优化")

        tabs.addTab(self._build_rules_page(), "规则管理")
        tabs.addTab(self._build_settings_page(), "设置")

        self.generate_buttons.append(self.caption_page.generate_button)
        self.generate_buttons.append(self.expand_page.generate_button)

    def _get_prompt_items(self, group_name: str) -> list[tuple[str, str]]:
        result = []
        group = self.rules.get(group_name, {})
        if not isinstance(group, dict):
            return result
        for rule_id, rule in group.items():
            if not isinstance(rule, dict):
                continue
            show_in = rule.get("showIn", ["frontend", "node"])
            if "frontend" not in show_in:
                continue
            result.append((str(rule.get("name", rule_id)), str(rule_id)))
        return result

    def _build_rules_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(15, 15, 15, 15)

        selector_row = QHBoxLayout()
        self.rule_category_combo = QComboBox()
        self.rule_category_combo.addItem("图片反推规则", "vision_prompts")
        self.rule_category_combo.addItem("提示词优化规则", "expand_prompts")

        self.rule_combo = QComboBox()
        selector_row.addWidget(self.rule_category_combo)
        selector_row.addWidget(self.rule_combo, 1)
        layout.addLayout(selector_row)

        self.rule_editor = QPlainTextEdit()
        layout.addWidget(self.rule_editor, 1)

        btn_row = QHBoxLayout()

        add_btn = QPushButton("新增规则")
        add_btn.clicked.connect(self._add_rule)

        del_btn = QPushButton("删除当前规则")
        del_btn.setObjectName("dangerBtn")
        del_btn.clicked.connect(self._delete_rule)

        save_btn = QPushButton("保存当前修改")
        save_btn.setObjectName("primaryBtn")
        save_btn.clicked.connect(self._save_current_rule)

        set_default_btn = QPushButton("设为默认")
        set_default_btn.clicked.connect(self._set_current_as_default)

        btn_row.addWidget(add_btn)
        btn_row.addWidget(del_btn)
        btn_row.addStretch()
        btn_row.addWidget(set_default_btn)
        btn_row.addWidget(save_btn)

        layout.addLayout(btn_row)

        self.rule_category_combo.currentIndexChanged.connect(self._populate_rule_combo)
        self.rule_combo.currentIndexChanged.connect(self._load_selected_rule)
        self._populate_rule_combo()
        return page

    def _populate_rule_combo(self):
        group_name = self.rule_category_combo.currentData()
        group = self.rules.get(group_name, {})
        self.rule_combo.blockSignals(True)
        self.rule_combo.clear()
        if isinstance(group, dict):
            for rule_id, rule in group.items():
                if not isinstance(rule, dict):
                    continue
                self.rule_combo.addItem(str(rule.get("name", rule_id)), str(rule_id))
        self.rule_combo.blockSignals(False)
        self._load_selected_rule()

    def _load_selected_rule(self):
        group_name = self.rule_category_combo.currentData()
        rule_id = self.rule_combo.currentData()
        group = self.rules.get(group_name, {})
        rule = group.get(rule_id, {}) if isinstance(group, dict) else {}
        self.rule_editor.setPlainText(str(rule.get("content", "")))

    def _save_current_rule(self):
        group_name = self.rule_category_combo.currentData()
        rule_id = self.rule_combo.currentData()
        if not rule_id:
            return

        group = self.rules.get(group_name)
        if not isinstance(group, dict):
            return
        rule = group.get(rule_id)
        if not isinstance(rule, dict):
            return
        rule["content"] = self.rule_editor.toPlainText()
        try:
            save_user_rules(self.rules)
            QMessageBox.information(self, "保存成功", "规则修改已保存。")
            self._refresh_main_pages()
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", str(exc))

    def _add_rule(self):
        text, ok = QInputDialog.getText(self, "新增规则", "请输入新规则的名称:")
        if ok and text.strip():
            rule_name = text.strip()
            group_name = self.rule_category_combo.currentData()
            group = self.rules.setdefault(group_name, {})

            rule_id = f"custom_{int(time.time())}"
            group[rule_id] = {
                "name": rule_name,
                "content": "请在这里输入新的规则内容...",
                "showIn": ["frontend", "node"]
            }

            try:
                save_user_rules(self.rules)
                self._populate_rule_combo()
                index = self.rule_combo.findData(rule_id)
                if index >= 0:
                    self.rule_combo.setCurrentIndex(index)
                self._refresh_main_pages()
            except Exception as exc:
                QMessageBox.critical(self, "保存失败", str(exc))

    def _delete_rule(self):
        group_name = self.rule_category_combo.currentData()
        rule_id = self.rule_combo.currentData()
        if not rule_id:
            return

        reply = QMessageBox.question(
            self, '确认删除',
            '确定要删除当前选中的规则吗？此操作不可恢复！',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )

        if reply == QMessageBox.StandardButton.Yes:
            group = self.rules.get(group_name, {})
            if rule_id in group:
                del group[rule_id]
                try:
                    save_user_rules(self.rules)
                    self._populate_rule_combo()
                    self._refresh_main_pages()
                    QMessageBox.information(self, "删除成功", "规则已删除。")
                except Exception as exc:
                    QMessageBox.critical(self, "保存失败", str(exc))

    def _set_current_as_default(self):
        group_name = self.rule_category_combo.currentData()
        rule_id = self.rule_combo.currentData()
        if not rule_id:
            QMessageBox.warning(self, "提示", "当前分类下还没有可选的规则，请先新增一条。")
            return
        defaults = self.rules.setdefault("default_selection", {})
        defaults[group_name] = rule_id
        try:
            save_user_rules(self.rules)
            QMessageBox.information(
                self, "已设置",
                f"已将「{self.rule_combo.currentText()}」设为「{self.rule_category_combo.currentText()}」的默认规则。\n下次启动将自动选中。"
            )
            self._refresh_main_pages()
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", str(exc))

    def _refresh_main_pages(self):
        self._refresh_page_combo(self.caption_page, "vision_prompts")
        self._refresh_page_combo(self.expand_page, "expand_prompts")

    def _refresh_page_combo(self, page: TaskPage, group_name: str):
        combo = getattr(page, "rule_combo", None)
        if combo is None:
            return
        combo.blockSignals(True)
        combo.clear()
        for label, rule_id in self._get_prompt_items(group_name):
            combo.addItem(label, rule_id)
        default_id = (self.rules.get("default_selection", {}) or {}).get(group_name)
        if default_id is not None:
            idx = combo.findData(default_id)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def _build_settings_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(15, 15, 15, 15)
        form = QFormLayout()

        # ---- 1. 服务商 ----
        self.provider_combo = QComboBox()
        for label, pid in PROVIDER_PRESETS:
            self.provider_combo.addItem(label, pid)
        provider = str(self.config.get("provider", "openai_compatible"))
        if provider not in {pid for _, pid in PROVIDER_PRESETS}:
            provider = "openai_compatible"  # 兼容旧配置里的 ollama
        idx = self.provider_combo.findData(provider)
        if idx >= 0:
            self.provider_combo.setCurrentIndex(idx)
        self._last_provider = provider

        # ---- 2. Base URL（可编辑下拉，带历史记录）----
        self.base_url_combo = QComboBox()
        self.base_url_combo.setEditable(True)
        self.base_url_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.base_url_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.base_url_combo.setToolTip(f"下拉可选最近用过的 Base URL（最多 {MAX_BASE_URL_HISTORY} 条）")
        for h in self._base_url_history():
            self.base_url_combo.addItem(h)
        current_base = str(self.config.get("base_url", ""))
        if current_base:
            self.base_url_combo.setCurrentText(current_base)
        elif self.base_url_combo.count() > 0:
            self.base_url_combo.setCurrentText(self.base_url_combo.itemText(0))
        if self.base_url_combo.lineEdit():
            self.base_url_combo.lineEdit().setPlaceholderText("https://api.deepseek.com  或  http://127.0.0.1:1234/v1")

        # ---- 3. API Key ----
        self.api_key_edit = QLineEdit(self.api_key)
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)

        # ---- 4. 模型名称：可编辑下拉 + 刷新 ----
        self.model_combo = ModelComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        saved_model = str(self.config.get("model", ""))
        if saved_model:
            self.model_combo.addItem(saved_model)
            self.model_combo.setCurrentText(saved_model)
        if self.model_combo.lineEdit():
            self.model_combo.lineEdit().setPlaceholderText("填写模型名，或点右侧「刷新模型」自动获取")

        self.refresh_models_btn = QPushButton("刷新模型")
        self.refresh_models_btn.setFixedWidth(96)
        self.refresh_models_btn.clicked.connect(self._refresh_models)

        model_row = QHBoxLayout()
        model_row.setSpacing(8)
        model_row.addWidget(self.model_combo, 1)
        model_row.addWidget(self.refresh_models_btn)

        # ---- 5. 高级参数（单行）----
        self.custom_payload_edit = QLineEdit(str(self.config.get("custom_payload", "")))
        self.custom_payload_edit.setPlaceholderText(
            '例如：{"enable_thinking": false}  或  {"thinking": {"type": "disabled"}}'
        )
        self.custom_payload_edit.setToolTip("合法 JSON，会合并进接口请求体；留空表示不附加")

        form.addRow("服务商", self.provider_combo)
        form.addRow("Base URL", self.base_url_combo)
        form.addRow("API Key", self.api_key_edit)
        form.addRow("模型名称", model_row)
        form.addRow("高级参数(JSON)", self.custom_payload_edit)
        layout.addLayout(form)

        # ---- 6. 最后一行：最长边 / 对齐 / 保存路径 ----
        self.max_dim_edit = QLineEdit(str(self.config.get("compress_max_dim", 1024)))
        self.max_dim_edit.setFixedWidth(64)
        self.max_dim_edit.setToolTip("默认 1024；Claude 可设 1568，Gemini 档位制可设更大")

        self.align_edit = QLineEdit(str(self.config.get("compress_align", 0)))
        self.align_edit.setFixedWidth(64)
        self.align_edit.setToolTip("0=不对齐；Qwen 系可填 28/32，OpenAI tile 可填 512")

        self.web_drop_dir_edit = QLineEdit(str(get_web_drop_dir()))
        self.web_drop_dir_edit.setMinimumWidth(200)
        self.web_drop_dir_browse_btn = QPushButton("浏览...")
        self.web_drop_dir_browse_btn.setFixedWidth(80)
        self.web_drop_dir_browse_btn.clicked.connect(self._browse_web_drop_dir)

        def _hint(text: str) -> QLabel:
            lbl = QLabel(text)
            lbl.setStyleSheet("color: #666;")
            return lbl

        compact_row = QHBoxLayout()
        compact_row.setSpacing(6)
        compact_row.addWidget(_hint("最长边"))
        compact_row.addWidget(self.max_dim_edit)
        compact_row.addWidget(_hint("px ｜ 对齐"))
        compact_row.addWidget(self.align_edit)
        compact_row.addWidget(_hint("px ｜ 网页图片路径"))
        compact_row.addWidget(self.web_drop_dir_edit, 1)
        compact_row.addWidget(self.web_drop_dir_browse_btn)
        layout.addLayout(compact_row)

        save_button = QPushButton("保存设置")
        save_button.setObjectName("primaryBtn")
        save_button.clicked.connect(self._save_settings)
        layout.addWidget(save_button)

        note = QLabel("提示：高级参数请填写合法的 JSON，软件会自动合并到接口请求体中。\n"
                      "图片压缩：token 与像素面积成正比，最长边越小越省；PNG 源缩放后保留无损 PNG。")
        note.setStyleSheet("color: #888; margin-top: 10px;")
        note.setWordWrap(True)
        layout.addWidget(note)

        # ---- 7. 备注：只读，点「编辑」才可修改 ----
        header_row = QHBoxLayout()
        header_row.setSpacing(8)
        header_row.setContentsMargins(0, 8, 0, 0)
        notes_title = QLabel("备注")
        notes_title.setStyleSheet("color: #333; font-weight: 600;")
        header_row.addWidget(notes_title)
        header_row.addStretch()
        self.notes_edit_btn = QPushButton("编辑")
        self.notes_edit_btn.setFixedWidth(80)
        self.notes_edit_btn.setToolTip("点击后可修改备注内容")
        self.notes_edit_btn.clicked.connect(self._toggle_notes_edit)
        header_row.addWidget(self.notes_edit_btn)
        layout.addLayout(header_row)

        self.payload_ref_edit = QPlainTextEdit()
        self.payload_ref_edit.setReadOnly(True)
        self.payload_ref_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.payload_ref_edit.setMinimumHeight(240)
        notes = self.config.get("payload_notes")
        self.payload_ref_edit.setPlainText(PAYLOAD_REFERENCE if notes is None else str(notes))
        layout.addWidget(self.payload_ref_edit, 1)

        # 放在最后连接，避免构建过程中触发槽函数
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        return page

    # ---------- 备注编辑流程 ----------

    def _toggle_notes_edit(self):
        if not self._notes_editing:
            # 进入编辑
            self._notes_editing = True
            self.payload_ref_edit.setReadOnly(False)
            self.payload_ref_edit.setFocus()
            self.payload_ref_edit.moveCursor(self.payload_ref_edit.textCursor().MoveOperation.End)
            self.notes_edit_btn.setText("保存")
            self.notes_edit_btn.setToolTip("保存备注内容")
            QMessageBox.information(self, "编辑备注", "已进入编辑模式，修改完成后点「保存」。")
            return

        # 保存
        try:
            self.config["payload_notes"] = self.payload_ref_edit.toPlainText()
            save_config(self.config)
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", f"备注保存失败：{exc}")
            return

        self._notes_editing = False
        self.payload_ref_edit.setReadOnly(True)
        self.notes_edit_btn.setText("编辑")
        self.notes_edit_btn.setToolTip("点击后可修改备注内容")
        QMessageBox.information(self, "已保存", "备注已保存。")

    # ---------- Base URL 历史记录 ----------

    def _base_url_history(self) -> list[str]:
        raw = self.config.get("base_url_history", [])
        if not isinstance(raw, list):
            return []
        return [str(x).strip() for x in raw if str(x).strip()]

    def _remember_base_url(self, url: str):
        url = (url or "").strip().rstrip("/")
        if not url:
            return
        history = [url] + [h for h in self._base_url_history() if h.rstrip("/") != url]
        self.config["base_url_history"] = history[:MAX_BASE_URL_HISTORY]
        self._rebuild_base_url_items()

    def _rebuild_base_url_items(self):
        combo = getattr(self, "base_url_combo", None)
        if combo is None:
            return
        current = combo.currentText()
        history = self._base_url_history()
        combo.blockSignals(True)
        combo.clear()
        for h in history:
            combo.addItem(h)
        combo.setCurrentText(current if current else (history[0] if history else ""))
        combo.blockSignals(False)

    def _on_provider_changed(self):
        pid = self.provider_combo.currentData()
        if pid == self._last_provider:
            return
        prev_default = PROVIDER_DEFAULT_BASE.get(self._last_provider, "")
        cur = self.base_url_combo.currentText().strip()
        if not cur or cur.rstrip("/") == prev_default.rstrip("/"):
            new_default = PROVIDER_DEFAULT_BASE.get(pid, "")
            self.base_url_combo.setCurrentText(new_default)
        self._last_provider = pid
        self.api_key_edit.setPlaceholderText(
            "LM Studio 本地接口可留空" if pid == "lmstudio" else ""
        )

    # ---------- 模型列表 ----------

    def _refresh_models(self):
        if self._models_worker and self._models_worker.isRunning():
            return
        base = self.base_url_combo.currentText().strip()
        if not base:
            QMessageBox.warning(self, "提示", "请先填写 Base URL。")
            return

        self.refresh_models_btn.setEnabled(False)
        self.refresh_models_btn.setText("获取中...")
        # 按钮被禁用后，焦点会按 tab 顺序自动跳到下一个控件（高级参数输入框），
        # 这里主动把焦点放到模型下拉上，避免用户误以为选中了高级参数。
        self.model_combo.setFocus()

        self._models_worker = FetchModelsWorker(base, self.api_key_edit.text().strip())
        self._models_worker.loaded.connect(self._on_models_loaded)
        self._models_worker.failed.connect(self._on_models_failed)
        self._models_worker.finished.connect(self._on_models_worker_done)
        self._models_worker.start()

    def _on_models_loaded(self, models: list):
        self._remember_base_url(self.base_url_combo.currentText())
        if not models:
            QMessageBox.warning(self, "提示", "接口没有返回任何模型，可手动输入。")
            self.model_combo.setFocus()
            return
        self.model_combo.clear_search()  # 刷新后先清掉上次的搜索词
        current = self.model_combo.currentText().strip()
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for m in models:
            self.model_combo.addItem(m)
        self.model_combo.blockSignals(False)
        self.model_combo.set_full_models(models)
        if current and current in models:
            self.model_combo.setCurrentText(current)
        else:
            self.model_combo.setCurrentIndex(0)
        # 获取成功后自动展开下拉列表，直接可选。
        self.model_combo.setFocus()
        QTimer.singleShot(0, self.model_combo.showPopup)

    def _on_models_failed(self, msg: str):
        QMessageBox.warning(
            self, "获取失败",
            f"无法获取模型列表：\n{msg}\n\n"
            "可手动输入模型名称；线上服务商记得先填好 API Key。"
        )

    def _on_models_worker_done(self):
        self.refresh_models_btn.setEnabled(True)
        self.refresh_models_btn.setText("刷新模型")
        if self._models_worker:
            self._models_worker.deleteLater()
            self._models_worker = None

    def _browse_web_drop_dir(self):
        current = self.web_drop_dir_edit.text().strip()
        start_dir = current if current and Path(current).is_absolute() else str(DEFAULT_WEB_DROP_DIR)
        directory = QFileDialog.getExistingDirectory(self, "选择网页图片保存路径", start_dir)
        if directory:
            self.web_drop_dir_edit.setText(directory)

    def _save_settings(self):
        custom_payload = self.custom_payload_edit.text().strip()
        if custom_payload:
            try:
                json.loads(custom_payload)
            except json.JSONDecodeError:
                QMessageBox.warning(self, "格式错误", "高级参数必须是合法的 JSON 格式！")
                return

        try:
            max_dim = int(self.max_dim_edit.text().strip() or 1024)
            if max_dim < 64:
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, "格式错误", "图片最长边需为不小于 64 的整数（像素）。")
            return
        try:
            align = int(self.align_edit.text().strip() or 0)
            if align < 0:
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, "格式错误", "边长对齐需为不小于 0 的整数（0 表示不对齐）。")
            return

        base_url = self.base_url_combo.currentText().strip()
        if not base_url:
            QMessageBox.warning(self, "提示", "请填写 Base URL。")
            return

        model_name = self.model_combo.currentText().strip()
        if not model_name:
            QMessageBox.warning(self, "提示", "请填写或选择模型名称。")
            return

        self.config.update({
            "provider": self.provider_combo.currentData(),
            "base_url": base_url,
            "model": model_name,
            "custom_payload": custom_payload,
            "compress_max_dim": max_dim,
            "compress_align": align,
        })
        self._remember_base_url(base_url)

        new_key = self.api_key_edit.text().strip()
        self.api_key = new_key

        if set_api_key(new_key):
            self.config.pop("api_key", None)
        else:
            self.config["api_key"] = new_key

        web_drop_dir = self.web_drop_dir_edit.text().strip()
        if web_drop_dir:
            try:
                p = Path(web_drop_dir)
                p.mkdir(parents=True, exist_ok=True)
                set_web_drop_dir(p)
            except Exception as exc:
                QMessageBox.warning(self, "路径无效", f"无法使用该路径：{exc}")
                return

        try:
            save_config(self.config)
            QMessageBox.information(self, "保存成功", "设置已保存。")
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", str(exc))

    def _run_task(self, page: TaskPage):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, "提示", "当前还有任务正在执行。")
            return

        user_text = page.source_edit.toPlainText().strip()
        system_prompt = ""
        images: list[str] = []

        if page.mode == "expand":
            if not user_text:
                QMessageBox.warning(self, "提示", "请输入需要优化的提示词。")
                return
            # 「其他要求」是可选的，拼在提示词后面一起送模型
            extra_text = page.extra_edit.toPlainText().strip() if hasattr(page, "extra_edit") else ""
            if extra_text:
                user_text = f"{user_text}\n\n其他要求：\n{extra_text}"
            rule_combo = getattr(page, "rule_combo", None)
            if rule_combo is None or rule_combo.currentData() is None:
                QMessageBox.warning(self, "提示", "当前还没有可用的规则，请先在「规则管理」中新增一条规则。")
                return
            rule = self.rules.get("expand_prompts", {}).get(page.rule_combo.currentData(), {})
            system_prompt = str(rule.get("content", ""))

        elif page.mode == "caption":
            image_path = page.image_drop.image_path
            if not image_path:
                QMessageBox.warning(self, "提示", "请拖拽或选择一张参考图片。")
                return
            rule_combo = getattr(page, "rule_combo", None)
            if rule_combo is None or rule_combo.currentData() is None:
                QMessageBox.warning(self, "提示", "当前还没有可用的规则，请先在「规则管理」中新增一条规则。")
                return
            rule = self.rules.get("vision_prompts", {}).get(page.rule_combo.currentData(), {})
            system_prompt = str(rule.get("content", ""))
            images = [image_path]
            if not user_text:
                user_text = "请根据提供的参考图生成完整、可直接用于图像生成的提示词。"

        if not system_prompt:
            QMessageBox.warning(self, "提示", "没有找到对应的系统规则。")
            return

        self._start_generation(system_prompt, user_text, images, page)

    def _start_generation(self, system_prompt: str, user_text: str, images: list[str], page: TaskPage):
        if not self.config.get("model"):
            QMessageBox.warning(self, "提示", "请先在【设置】中填写模型名称。")
            return

        request_config = dict(self.config)
        request_config["api_key"] = self.api_key
        self.active_output = page.output_edit
        self.active_output.clear()
        self.active_stats_label = page.stats_label
        self.active_page = page
        page.reset_reasoning()
        self._gen_usage = None
        self._gen_input_tokens = estimate_tokens(system_prompt) + estimate_tokens(user_text)
        page.stats_label.setText("正在生成...")

        for btn in self.generate_buttons:
            btn.setEnabled(False)

        images_data = []
        if images:
            page.generate_button.setText("正在处理图片...")
            QApplication.processEvents()

            try:
                for img_path in images:
                    result = compress_image(
                        img_path,
                        max_dim=self._compress_max_dim(),
                        align=self._compress_align(),
                    )
                    images_data.append((result.mime, result.base64))

                    if page.mode == "caption":
                        page.image_drop.show_compressed_image(result)
                        QApplication.processEvents()
            except Exception as e:
                QMessageBox.critical(self, "图片处理失败", str(e))
                for btn in self.generate_buttons:
                    btn.setEnabled(True)
                page.generate_button.setText(page.original_btn_text)
                self.active_output = None
                self.active_stats_label = None
                self._gen_usage = None
                return

        page.generate_button.setText("正在生成，请稍候...")
        QApplication.processEvents()

        self.worker = GenerateWorker(request_config, system_prompt, user_text, images_data)
        self.worker.chunk_received.connect(self._generation_chunk)
        self.worker.reasoning_received.connect(self._generation_reasoning)
        self.worker.usage_received.connect(self._generation_usage)
        self.worker.failed.connect(self._generation_failed)
        self.worker.finished.connect(lambda: self._generation_finished(page))
        self._gen_started_at = time.time()
        self.worker.start()

    def _generation_chunk(self, text: str):
        if self.active_output:
            append_stream_text(self.active_output, text)
            self._refresh_stats()

    def _generation_reasoning(self, text: str):
        """收到思考过程增量。"""
        if self.active_page:
            self.active_page.append_reasoning(text)
            # 思考阶段正文还没输出，统计条也要跟着刷新成预估信息，
            # 否则开启思考后会一直停在「正在生成...」不动
            self._refresh_stats()

    def _generation_usage(self, usage: dict):
        """收到服务端返回的真实 token 用量（流结束前到达）。"""
        self._gen_usage = usage
        if self.active_output and self.active_output.toPlainText().strip():
            self._refresh_stats()

    def _refresh_stats(self):
        if not self.active_stats_label or not self.active_output:
            return

        output_text = self.active_output.toPlainText()
        # 思考阶段正文还没出来，把思考文本也纳入估算，数值才会随生成增长
        reasoning_edit = getattr(self.active_page, "reasoning_edit", None)
        reasoning_text = reasoning_edit.toPlainText() if reasoning_edit is not None else ""
        # 字数按「思考 + 正文」总量统计，和 token 口径一致，正文出现时不会回落
        chars = len("".join((reasoning_text + output_text).split()))   # 不含空白
        elapsed = max(0.0, time.time() - self._gen_started_at) if self._gen_started_at else 0.0
        model_name = str(self.config.get("model", "")).strip() or "未知模型"

        usage = self._gen_usage or {}
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        cached_tok = usage.get("cached_tokens")
        think_tok = usage.get("reasoning_tokens")

        # 服务商没返回的项统一显示「—」，保证每次格式一致、方便逐条对比
        cached_part = f"{int(cached_tok):,}" if cached_tok is not None else "—"
        think_part = f"{int(think_tok):,}" if think_tok is not None else "—"

        if in_tok or out_tok:
            # 服务端返回了真实用量（含图片 token）
            text = (
                f"{model_name} ｜ 总 Token {in_tok + out_tok:,}"
                f"＝输入 {in_tok:,}（命中 {cached_part}）"
                f"＋输出 {out_tok:,}（思考 {think_part}）"
                f" ｜ {chars:,} 字 ｜ 耗时 {elapsed:.1f}s"
            )
        else:
            # 服务端没给用量，退回本地估算（估算拿不到命中/思考，此时不显示「—」，免得误读成服务商没给）
            # 输出 = 思考 + 正文：思考 token 最终也计入 completion，估算阶段一并算上才不会显示 ≈0
            in_tok = self._gen_input_tokens
            out_tok = estimate_tokens(reasoning_text) + estimate_tokens(output_text)
            text = (
                f"{model_name} ｜ 总 Token ≈{in_tok + out_tok:,}（本地估算）"
                f"＝输入 ≈{in_tok:,} ＋输出 ≈{out_tok:,}"
                f" ｜ {chars:,} 字 ｜ 耗时 {elapsed:.1f}s"
            )
        self.active_stats_label.setText(text)

    def _generation_failed(self, message: str):
        QMessageBox.critical(self, "生成失败", message)

    def _generation_finished(self, page: TaskPage):
        for btn in self.generate_buttons:
            btn.setEnabled(True)
        page.generate_button.setText(page.original_btn_text)

        if self.active_output and self.active_output.toPlainText().strip():
            self._refresh_stats()
        elif self.active_stats_label is not None:
            self.active_stats_label.setText("本次未生成内容（请查看错误提示）")

        self.active_output = None
        self.active_stats_label = None
        self.active_page = None
        self._gen_usage = None
        self._gen_input_tokens = 0
        self._gen_started_at = 0.0

        if self.worker:
            self.worker.deleteLater()
            self.worker = None


def main():
    if hasattr(Qt, 'AA_EnableHighDpiScaling'):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    if hasattr(Qt, 'AA_UseHighDpiPixmaps'):
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setApplicationName("PromptAssistantDesktop")
    app.setOrganizationName("PromptAssistant")
    app.setStyleSheet(MODERN_QSS)
    app.setWindowIcon(app_icon())
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
