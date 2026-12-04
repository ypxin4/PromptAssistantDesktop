from __future__ import annotations

import base64
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtCore import QThread, Qt, Signal, QTimer
from PySide6.QtGui import QGuiApplication, QPixmap, QDragEnterEvent, QDropEvent, QImage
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


def compress_image(path: str) -> tuple[str, str, QPixmap, float]:
    path_obj = Path(path)
    orig_bytes = path_obj.read_bytes()
    orig_size = len(orig_bytes)

    img = Image.open(path)
    orig_format = (img.format or "").upper()
    orig_mime = _mime_for_format(orig_format)

    def _original_payload() -> tuple[str, str, QPixmap, float]:
        qimg = QImage.fromData(orig_bytes)
        pixmap = QPixmap.fromImage(qimg)
        b64 = base64.b64encode(orig_bytes).decode("ascii")
        return orig_mime, b64, pixmap, orig_size / 1024

    # 小图不放大、不再压缩，直接使用原图
    if max(img.size) <= 512 and orig_size <= 40 * 1024:
        return _original_payload()

    if img.mode != "RGB":
        img = img.convert("RGB")

    max_dim = 512
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    target_bytes = 40 * 1024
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

    final_bytes = buffer.getvalue()

    # 压缩后反而更大，回退原图
    if len(final_bytes) >= orig_size:
        return _original_payload()

    final_size_kb = len(final_bytes) / 1024
    qimg = QImage.fromData(final_bytes)
    pixmap = QPixmap.fromImage(qimg)
    base64_str = base64.b64encode(final_bytes).decode("ascii")

    return "image/jpeg", base64_str, pixmap, final_size_kb


class BoundedTextEdit(QPlainTextEdit):
    def sizeHint(self) -> QSize:
        return QSize(320, 160)

    def minimumSizeHint(self) -> QSize:
        return QSize(80, 60)


class GenerateWorker(QThread):
    chunk_received = Signal(str)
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
                self.chunk_received.emit(chunk)
        except ModelError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"未预期的错误：{exc}")


class ImageDropArea(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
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
        self.info_label.setFixedHeight(50)

        layout.addWidget(self.image_label, 1)
        layout.addWidget(self.info_label, 0)
        self._set_default_style()
        self.clear_image()

    def _set_default_style(self):
        self.setStyleSheet("QWidget#ImageDropArea { border: 2px dashed #b0b0b0; border-radius: 12px; background-color: #f9f9f9; }")
        self.info_label.setStyleSheet("color: #777; font-size: 13px; border: none; background: transparent;")
        self.image_label.setStyleSheet("border: none; background: transparent; color: #777; font-size: 15px;")

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.setStyleSheet("QWidget#ImageDropArea { border: 2px dashed #0078d4; background-color: #e5f1fb; }")
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self._set_default_style()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path.lower().endswith(('.png', '.jpg', '.jpeg', '.webp', '.gif')):
                self.set_image(path)
            else:
                QMessageBox.warning(self, "提示", "请拖入图片文件（PNG、JPG、WebP等）")
        self._set_default_style()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            parent = self.parent()
            while parent and not hasattr(parent, "_choose_image"):
                parent = parent.parent()
            if parent:
                parent._choose_image()

    def _update_pixmap(self):
        if self.current_pixmap and not self.current_pixmap.isNull():
            if self.image_label.width() > 50 and self.image_label.height() > 50:
                scaled = self.current_pixmap.scaled(
                    self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
                self.image_label.setPixmap(scaled)
            else:
                QTimer.singleShot(50, self._update_pixmap)

    def set_image(self, path: str):
        self.image_path = path
        qimg = QImage(path)
        if not qimg.isNull():
            self.current_pixmap = QPixmap.fromImage(qimg)

            self.setToolTip(path)
            try:
                file_size_kb = Path(path).stat().st_size / 1024
                size_text = f"{file_size_kb/1024:.2f} MB" if file_size_kb > 1024 else f"{file_size_kb:.0f} KB"
                self.info_label.setText(f"原图大小：{size_text}\n点击运行后将进行极速压缩")
            except:
                pass

            # 先设置文本撑开布局，延迟更新图片防止瞬间跳动
            QTimer.singleShot(10, self._update_pixmap)
        else:
            self.image_label.setText("图片加载失败")

    def show_compressed_image(self, compressed_pixmap: QPixmap, size_kb: float):
        self.current_pixmap = compressed_pixmap

        # 改为两行显示，并先更新文本
        self.info_label.setText(f"✅ 已极限压缩至 {size_kb:.1f} KB，正在分析中...\n(发送给 AI 的就是这张图)")

        # 延迟更新图片，避免布局重算导致的跳位
        QTimer.singleShot(10, self._update_pixmap)

    def clear_image(self):
        self.image_path = ""
        self.current_pixmap = None
        self.image_label.clear()
        self.image_label.setText("📸\n\n将图片拖拽至此\n或点击下方【浏览】按钮")
        self.info_label.setText("支持 PNG、JPG、WebP\n点击运行后自动极速压缩 (512px / ~40KB)")

    def resizeEvent(self, event):
        self._update_pixmap()
        super().resizeEvent(event)


class TaskPage(QWidget):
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
        self.source_edit.setPlaceholderText("输入编辑要求（可选）")
        self.output_edit = BoundedTextEdit()
        self.output_edit.setReadOnly(True)
        self.output_edit.setPlaceholderText("生成的提示词将在此处实时显示...")

        if mode == "caption":
            self.image_drop = ImageDropArea(self)
            right_widget = QWidget()
            right_layout = QVBoxLayout(right_widget)
            right_layout.setContentsMargins(0, 0, 0, 0)
            right_layout.addWidget(QLabel("补充编辑要求："))
            right_layout.addWidget(self.source_edit, 1)
            right_layout.addWidget(QLabel("生成结果："))
            right_layout.addWidget(self.output_edit, 2)
            self.splitter.addWidget(self.image_drop)
            self.splitter.addWidget(right_widget)
            self.splitter.setSizes([500, 700])
        else:
            input_group = QGroupBox("编辑要求 / 提示词输入")
            input_layout = QVBoxLayout(input_group)
            input_layout.addWidget(self.source_edit)
            output_group = QGroupBox("生成结果")
            output_layout = QVBoxLayout(output_group)
            output_layout.addWidget(self.output_edit)
            self.splitter.addWidget(input_group)
            self.splitter.addWidget(output_group)
            self.splitter.setSizes([600, 600])

        layout.addWidget(self.splitter, 1)

        button_row = QHBoxLayout()
        if mode == "caption":
            self.browse_button = QPushButton("浏览图片")
            self.browse_button.clicked.connect(self._choose_image)
            button_row.addWidget(self.browse_button)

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

    def _copy_result(self):
        content = self.output_edit.toPlainText().strip()
        if not content:
            QMessageBox.warning(self, "提示", "当前没有可复制的结果")
            return

        QGuiApplication.clipboard().setText(content)

        self.copy_button.setText("✅ 已复制")
        self.copy_button.setStyleSheet("background-color: #e6f4ea; color: #1e8e3e; border-color: #1e8e3e; font-weight: bold;")

        def reset_button():
            self.copy_button.setText("复制结果")
            self.copy_button.setStyleSheet("")

        QTimer.singleShot(1500, reset_button)

    def _choose_image(self):
        filename, _ = QFileDialog.getOpenFileName(self, "选择参考图片", "", "图片 (*.png *.jpg *.jpeg *.webp *.gif);;所有文件 (*.*)")
        if filename:
            self.image_drop.set_image(filename)

    def _save_result(self):
        content = self.output_edit.toPlainText().strip()
        if not content:
            QMessageBox.warning(self, "提示", "当前没有可保存的结果")
            return
        filename, _ = QFileDialog.getSaveFileName(self, "保存结果", "提示词结果.txt", "文本文件 (*.txt);;所有文件 (*.*)")
        if filename:
            Path(filename).write_text(content, encoding="utf-8")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("提示词小助手 Desktop")
        self.resize(1300, 850)
        self.setMinimumSize(1000, 700)
        self.config = load_config()
        self.api_key = get_api_key(self.config)
        self.rules = load_user_rules()

        self.worker: GenerateWorker | None = None
        self.active_output: QPlainTextEdit | None = None
        self.generate_buttons: list[QPushButton] = []
        self._build_ui()
        self.centralWidget().layout().setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)

    def _build_ui(self):
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 10, 10, 10)
        self.setCentralWidget(central)

        tabs = QTabWidget()
        layout.addWidget(tabs)

        expand_items = self._get_prompt_items("expand_prompts")
        caption_items = self._get_prompt_items("vision_prompts")
        default_sel = self.rules.get("default_selection", {}) or {}

        self.caption_page = TaskPage("caption", "图片反推", caption_items, default_sel.get("vision_prompts"))
        self.caption_page.generate_button.clicked.connect(lambda: self._run_task(self.caption_page))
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

    # ================= 规则管理页面 =================
    def _build_rules_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(15, 15, 15, 15)

        selector_row = QHBoxLayout()
        self.rule_category_combo = QComboBox()
        self.rule_category_combo.addItem("提示词优化规则", "expand_prompts")
        self.rule_category_combo.addItem("图片反推规则", "vision_prompts")

        self.rule_combo = QComboBox()
        selector_row.addWidget(self.rule_category_combo)
        selector_row.addWidget(self.rule_combo, 1)
        layout.addLayout(selector_row)

        self.rule_editor = QPlainTextEdit()
        layout.addWidget(self.rule_editor, 1)

        btn_row = QHBoxLayout()

        add_btn = QPushButton("➕ 新增规则")
        add_btn.clicked.connect(self._add_rule)

        del_btn = QPushButton("🗑️ 删除当前规则")
        del_btn.setObjectName("dangerBtn")
        del_btn.clicked.connect(self._delete_rule)

        save_btn = QPushButton("💾 保存当前修改")
        save_btn.setObjectName("primaryBtn")
        save_btn.clicked.connect(self._save_current_rule)

        set_default_btn = QPushButton("⭐ 设为默认")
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
    # ================================================

    def _build_settings_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(15, 15, 15, 15)
        form = QFormLayout()

        self.provider_combo = QComboBox()
        self.provider_combo.addItem("OpenAI 兼容接口", "openai_compatible")
        self.provider_combo.addItem("Ollama", "ollama")
        provider_index = self.provider_combo.findData(self.config.get("provider", "openai_compatible"))
        if provider_index >= 0:
            self.provider_combo.setCurrentIndex(provider_index)

        self.base_url_edit = QLineEdit(str(self.config.get("base_url", "")))
        self.model_edit = QLineEdit(str(self.config.get("model", "")))
        self.api_key_edit = QLineEdit(self.api_key)
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)

        self.custom_payload_edit = QPlainTextEdit()
        self.custom_payload_edit.setPlaceholderText('例如：\n{"enable_thinking": true}\n或\n{"thinking": {"type": "enabled"}}')
        self.custom_payload_edit.setMaximumHeight(100)
        self.custom_payload_edit.setPlainText(str(self.config.get("custom_payload", "")))

        form.addRow("服务商", self.provider_combo)
        form.addRow("Base URL", self.base_url_edit)
        form.addRow("模型名称", self.model_edit)
        form.addRow("API Key", self.api_key_edit)
        form.addRow("高级参数(JSON)", self.custom_payload_edit)
        layout.addLayout(form)

        save_button = QPushButton("保存设置")
        save_button.setObjectName("primaryBtn")
        save_button.clicked.connect(self._save_settings)
        layout.addWidget(save_button)

        note = QLabel("提示：高级参数请填写合法的 JSON，软件会自动合并到接口请求体中。")
        note.setStyleSheet("color: #888; margin-top: 10px;")
        note.setWordWrap(True)
        layout.addWidget(note)

        # ============ 高级参数参考（可直接复制） ============
        ref_box = QGroupBox("高级参数参考（可直接复制）")
        ref_layout = QVBoxLayout(ref_box)

        self.payload_ref_edit = QPlainTextEdit()
        self.payload_ref_edit.setReadOnly(True)
        self.payload_ref_edit.setPlainText(PAYLOAD_REFERENCE)
        self.payload_ref_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.payload_ref_edit.setFixedHeight(260)
        ref_layout.addWidget(self.payload_ref_edit)

        ref_btn_row = QHBoxLayout()
        ref_btn_row.addStretch()
        self.copy_ref_button = QPushButton("复制全部示例")
        self.copy_ref_button.clicked.connect(self._copy_payload_reference)
        ref_btn_row.addWidget(self.copy_ref_button)
        ref_layout.addLayout(ref_btn_row)

        layout.addWidget(ref_box)
        # ===================================================

        layout.addStretch()
        return page

    def _copy_payload_reference(self):
        QGuiApplication.clipboard().setText(PAYLOAD_REFERENCE)

        self.copy_ref_button.setText("✅ 已复制")
        self.copy_ref_button.setStyleSheet(
            "background-color: #e6f4ea; color: #1e8e3e; border-color: #1e8e3e; font-weight: bold;"
        )

        def reset_button():
            self.copy_ref_button.setText("复制全部示例")
            self.copy_ref_button.setStyleSheet("")

        QTimer.singleShot(1500, reset_button)

    def _save_settings(self):
        custom_payload = self.custom_payload_edit.toPlainText().strip()
        if custom_payload:
            try:
                json.loads(custom_payload)
            except json.JSONDecodeError:
                QMessageBox.warning(self, "格式错误", "高级参数必须是合法的 JSON 格式！")
                return

        self.config.update({
            "provider": self.provider_combo.currentData(),
            "base_url": self.base_url_edit.text().strip(),
            "model": self.model_edit.text().strip(),
            "custom_payload": custom_payload,
        })
        new_key = self.api_key_edit.text().strip()
        self.api_key = new_key

        if set_api_key(new_key):
            self.config.pop("api_key", None)
        else:
            self.config["api_key"] = new_key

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

        for btn in self.generate_buttons:
            btn.setEnabled(False)

        images_data = []
        if images:
            page.generate_button.setText("正在压缩图片...")
            QApplication.processEvents()

            try:
                for img_path in images:
                    mime, b64, pixmap, size_kb = compress_image(img_path)
                    images_data.append((mime, b64))

                    if page.mode == "caption":
                        page.image_drop.show_compressed_image(pixmap, size_kb)
                        QApplication.processEvents()
            except Exception as e:
                QMessageBox.critical(self, "图片处理失败", str(e))
                for btn in self.generate_buttons:
                    btn.setEnabled(True)
                page.generate_button.setText(page.original_btn_text)
                return

        page.generate_button.setText("正在生成，请稍候...")
        QApplication.processEvents()

        self.worker = GenerateWorker(request_config, system_prompt, user_text, images_data)
        self.worker.chunk_received.connect(self._generation_chunk)
        self.worker.failed.connect(self._generation_failed)
        self.worker.finished.connect(lambda: self._generation_finished(page))
        self.worker.start()

    def _generation_chunk(self, text: str):
        if self.active_output:
            cursor = self.active_output.textCursor()
            cursor.movePosition(cursor.MoveOperation.End)
            cursor.insertText(text)
            self.active_output.setTextCursor(cursor)
            self.active_output.ensureCursorVisible()

    def _generation_failed(self, message: str):
        QMessageBox.critical(self, "生成失败", message)

    def _generation_finished(self, page: TaskPage):
        for btn in self.generate_buttons:
            btn.setEnabled(True)
        page.generate_button.setText(page.original_btn_text)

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
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
