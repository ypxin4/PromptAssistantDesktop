from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.model_client import ModelClient, ModelError
from core.store import (
    get_api_key,
    load_config,
    load_resource_json,
    load_user_rules,
    save_config,
    save_user_rules,
    set_api_key,
)


class GenerateWorker(QThread):
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        config: dict[str, Any],
        system_prompt: str,
        user_text: str,
        images: list[str],
    ):
        super().__init__()
        self.config = dict(config)
        self.system_prompt = system_prompt
        self.user_text = user_text
        self.images = list(images)

    def run(self):
        try:
            client = ModelClient(self.config)
            result = client.chat(
                self.system_prompt,
                self.user_text,
                self.images,
            )
            self.succeeded.emit(result)
        except ModelError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"未预期的错误：{exc}")


class TaskPage(QWidget):
    def __init__(
        self,
        mode: str,
        title: str,
        rule_items: list[tuple[str, str]] | None = None,
    ):
        super().__init__()

        self.mode = mode
        self.rule_items = rule_items or []

        layout = QVBoxLayout(self)

        rule_box = QGroupBox("规则")
        rule_layout = QHBoxLayout(rule_box)

        self.rule_combo = QComboBox()
        for label, rule_id in self.rule_items:
            self.rule_combo.addItem(label, rule_id)

        rule_layout.addWidget(self.rule_combo, 1)

        if self.rule_items:
            layout.addWidget(rule_box)

        self.image_row = QWidget()
        image_layout = QHBoxLayout(self.image_row)
        image_layout.setContentsMargins(0, 0, 0, 0)

        image_layout.addWidget(QLabel("参考图片"))

        self.image_edit = QLineEdit()
        self.image_edit.setPlaceholderText(
            "选择本地图片，支持 PNG、JPG、WebP"
        )

        browse_button = QPushButton("浏览")
        browse_button.clicked.connect(self._choose_image)

        image_layout.addWidget(self.image_edit, 1)
        image_layout.addWidget(browse_button)

        self.image_row.setVisible(
            mode in {"caption", "edit", "kontext"}
        )
        layout.addWidget(self.image_row)

        io_splitter = QSplitter(Qt.Orientation.Horizontal)

        input_group = QGroupBox("输入")
        input_layout = QVBoxLayout(input_group)

        self.source_edit = QPlainTextEdit()
        self.source_edit.setPlaceholderText(
            "输入原始提示词、翻译内容或编辑要求"
        )
        input_layout.addWidget(self.source_edit)

        output_group = QGroupBox("输出")
        output_layout = QVBoxLayout(output_group)

        self.output_edit = QPlainTextEdit()
        self.output_edit.setReadOnly(True)
        output_layout.addWidget(self.output_edit)

        io_splitter.addWidget(input_group)
        io_splitter.addWidget(output_group)
        io_splitter.setSizes([650, 650])

        layout.addWidget(io_splitter, 1)

        button_row = QHBoxLayout()

        self.generate_button = QPushButton(f"生成：{title}")
        self.generate_button.setMinimumHeight(36)

        copy_button = QPushButton("复制结果")
        copy_button.clicked.connect(
            lambda: QGuiApplication.clipboard().setText(
                self.output_edit.toPlainText()
            )
        )

        save_button = QPushButton("保存结果")
        save_button.clicked.connect(self._save_result)

        button_row.addWidget(self.generate_button)
        button_row.addWidget(copy_button)
        button_row.addWidget(save_button)
        button_row.addStretch()

        layout.addLayout(button_row)

    def _choose_image(self):
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "选择参考图片",
            "",
            "图片 (*.png *.jpg *.jpeg *.webp *.gif);;所有文件 (*.*)",
        )
        if filename:
            self.image_edit.setText(filename)

    def _save_result(self):
        content = self.output_edit.toPlainText().strip()
        if not content:
            QMessageBox.warning(self, "提示", "当前没有可保存的结果")
            return

        filename, _ = QFileDialog.getSaveFileName(
            self,
            "保存结果",
            "提示词结果.txt",
            "文本文件 (*.txt);;所有文件 (*.*)",
        )

        if filename:
            Path(filename).write_text(content, encoding="utf-8")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("提示词小助手 Desktop")
        self.resize(1350, 850)

        self.config = load_config()
        self.api_key = get_api_key(self.config)

        self.rules = load_user_rules()

        try:
            self.kontext = load_resource_json(
                "kontext_presets_template.json"
            )
        except Exception as exc:
            self.kontext = {}
            print(f"Kontext 预设加载失败：{exc}")

        try:
            self.tags = load_resource_json(
                "tags_template.json"
            )
        except Exception as exc:
            self.tags = {}
            print(f"标签库加载失败：{exc}")

        self.worker: GenerateWorker | None = None
        self.active_output: QPlainTextEdit | None = None
        self.generate_buttons: list[QPushButton] = []

        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        layout = QVBoxLayout(central)
        self.setCentralWidget(central)

        tabs = QTabWidget()
        layout.addWidget(tabs)

        expand_items = self._get_prompt_items("expand_prompts")
        caption_items = self._get_prompt_items("vision_prompts")

        edit_items = [
            (label, rule_id)
            for label, rule_id in expand_items
            if (
                "Qwen" in rule_id
                or "Qwen" in label
                or "编辑指令" in label
            )
        ]

        kontext_items = []
        kontext_presets = self.kontext.get(
            "kontext_presets", {}
        )
        for rule_id, rule in kontext_presets.items():
            if isinstance(rule, dict):
                kontext_items.append(
                    (str(rule.get("name", rule_id)), rule_id)
                )

        self.expand_page = TaskPage(
            "expand",
            "提示词优化",
            expand_items,
        )
        self.expand_page.generate_button.clicked.connect(
            lambda: self._run_task(self.expand_page)
        )

        self.translate_page = TaskPage(
            "translate",
            "中英翻译",
        )
        self.translate_page.generate_button.clicked.connect(
            lambda: self._run_task(self.translate_page)
        )

        self.caption_page = TaskPage(
            "caption",
            "图片反推",
            caption_items,
        )
        self.caption_page.generate_button.clicked.connect(
            lambda: self._run_task(self.caption_page)
        )

        self.edit_page = TaskPage(
            "edit",
            "图像编辑指令",
            edit_items,
        )
        self.edit_page.generate_button.clicked.connect(
            lambda: self._run_task(self.edit_page)
        )

        self.kontext_page = TaskPage(
            "kontext",
            "Kontext 指令",
            kontext_items,
        )
        self.kontext_page.generate_button.clicked.connect(
            lambda: self._run_task(self.kontext_page)
        )

        tabs.addTab(self.expand_page, "提示词优化")
        tabs.addTab(self.translate_page, "中英翻译")
        tabs.addTab(self.caption_page, "图片反推")
        tabs.addTab(self.edit_page, "图像编辑")
        tabs.addTab(self.kontext_page, "Kontext")
        tabs.addTab(self._build_tags_page(), "标签库")
        tabs.addTab(self._build_rules_page(), "规则管理")
        tabs.addTab(self._build_settings_page(), "设置")

        for page in (
            self.expand_page,
            self.translate_page,
            self.caption_page,
            self.edit_page,
            self.kontext_page,
        ):
            self.generate_buttons.append(page.generate_button)

    def _get_prompt_items(
        self,
        group_name: str,
    ) -> list[tuple[str, str]]:
        result = []

        group = self.rules.get(group_name, {})
        if not isinstance(group, dict):
            return result

        for rule_id, rule in group.items():
            if not isinstance(rule, dict):
                continue

            show_in = rule.get(
                "showIn",
                ["frontend", "node"],
            )

            if "frontend" not in show_in:
                continue

            result.append(
                (
                    str(rule.get("name", rule_id)),
                    str(rule_id),
                )
            )

        return result

    def _build_tags_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        search_edit = QLineEdit()
        search_edit.setPlaceholderText(
            "搜索标签名称或英文标签值"
        )

        layout.addWidget(search_edit)

        self.tag_list = QListWidget()
        layout.addWidget(self.tag_list, 1)

        self.tag_entries = list(
            self._flatten_tags(self.tags)
        )

        def refresh(keyword: str = ""):
            keyword = keyword.strip().lower()
            self.tag_list.clear()

            for path, value in self.tag_entries:
                display = " / ".join(path)

                if keyword and keyword not in display.lower():
                    if keyword not in value.lower():
                        continue

                item = QListWidgetItem(display)
                item.setData(
                    Qt.ItemDataRole.UserRole,
                    value,
                )
                item.setToolTip(value)
                self.tag_list.addItem(item)

        search_edit.textChanged.connect(refresh)
        refresh()

        self.tag_list.itemDoubleClicked.connect(
            lambda item: QGuiApplication.clipboard().setText(
                item.data(Qt.ItemDataRole.UserRole)
            )
        )

        hint = QLabel(
            "双击标签可复制英文标签值。"
        )
        hint.setStyleSheet("color: #888;")
        layout.addWidget(hint)

        return page

    @staticmethod
    def _flatten_tags(
        data: Any,
        path: tuple[str, ...] = (),
    ):
        if isinstance(data, dict):
            for key, value in data.items():
                yield from MainWindow._flatten_tags(
                    value,
                    path + (str(key),),
                )
        elif path:
            yield path, str(data)

    def _build_rules_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        selector_row = QHBoxLayout()

        self.rule_category_combo = QComboBox()
        self.rule_category_combo.addItem(
            "提示词优化规则",
            "expand_prompts",
        )
        self.rule_category_combo.addItem(
            "图片反推规则",
            "vision_prompts",
        )
        self.rule_category_combo.addItem(
            "视频规则",
            "video_prompts",
        )

        self.rule_combo = QComboBox()

        selector_row.addWidget(self.rule_category_combo)
        selector_row.addWidget(self.rule_combo, 1)
        layout.addLayout(selector_row)

        self.rule_editor = QPlainTextEdit()
        layout.addWidget(self.rule_editor, 1)

        save_button = QPushButton("保存当前规则")
        save_button.clicked.connect(self._save_current_rule)
        layout.addWidget(save_button)

        self.rule_category_combo.currentIndexChanged.connect(
            self._populate_rule_combo
        )
        self.rule_combo.currentIndexChanged.connect(
            self._load_selected_rule
        )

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
                self.rule_combo.addItem(
                    str(rule.get("name", rule_id)),
                    str(rule_id),
                )

        self.rule_combo.blockSignals(False)
        self._load_selected_rule()

    def _load_selected_rule(self):
        group_name = self.rule_category_combo.currentData()
        rule_id = self.rule_combo.currentData()

        group = self.rules.get(group_name, {})
        rule = group.get(rule_id, {}) if isinstance(group, dict) else {}

        self.rule_editor.setPlainText(
            str(rule.get("content", ""))
        )

    def _save_current_rule(self):
        group_name = self.rule_category_combo.currentData()
        rule_id = self.rule_combo.currentData()

        group = self.rules.get(group_name)
        if not isinstance(group, dict):
            return

        rule = group.get(rule_id)
        if not isinstance(rule, dict):
            return

        rule["content"] = self.rule_editor.toPlainText()

        try:
            save_user_rules(self.rules)
            QMessageBox.information(
                self,
                "保存成功",
                "规则已经保存到用户配置目录。",
            )
        except Exception as exc:
            QMessageBox.critical(
                self,
                "保存失败",
                str(exc),
            )

    def _build_settings_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        form = QFormLayout()

        self.provider_combo = QComboBox()
        self.provider_combo.addItem(
            "OpenAI 兼容接口",
            "openai_compatible",
        )
        self.provider_combo.addItem(
            "Ollama",
            "ollama",
        )

        provider_index = self.provider_combo.findData(
            self.config.get(
                "provider",
                "openai_compatible",
            )
        )
        if provider_index >= 0:
            self.provider_combo.setCurrentIndex(provider_index)

        self.base_url_edit = QLineEdit(
            str(self.config.get("base_url", ""))
        )
        self.base_url_edit.setPlaceholderText(
            "https://api.openai.com/v1"
        )

        self.model_edit = QLineEdit(
            str(self.config.get("model", ""))
        )

        self.api_key_edit = QLineEdit(self.api_key)
        self.api_key_edit.setEchoMode(
            QLineEdit.EchoMode.Password
        )
        self.api_key_edit.setPlaceholderText(
            "OpenAI 兼容接口需要填写 API Key；Ollama 可留空"
        )

        self.temperature_spin = QDoubleSpinBox()
        self.temperature_spin.setRange(0.0, 2.0)
        self.temperature_spin.setSingleStep(0.1)
        self.temperature_spin.setValue(
            float(self.config.get("temperature", 0.7))
        )

        self.max_tokens_spin = QSpinBox()
        self.max_tokens_spin.setRange(1, 131072)
        self.max_tokens_spin.setValue(
            int(self.config.get("max_tokens", 4096))
        )

        form.addRow("服务商", self.provider_combo)
        form.addRow("Base URL", self.base_url_edit)
        form.addRow("模型名称", self.model_edit)
        form.addRow("API Key", self.api_key_edit)
        form.addRow("Temperature", self.temperature_spin)
        form.addRow("Max Tokens", self.max_tokens_spin)

        layout.addLayout(form)

        save_button = QPushButton("保存设置")
        save_button.clicked.connect(self._save_settings)
        layout.addWidget(save_button)

        note = QLabel(
            "Windows 下 API Key 优先保存到系统凭据管理器；"
            "配置文件保存在 %APPDATA%\\PromptAssistantDesktop。"
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #888;")
        layout.addWidget(note)

        layout.addStretch()

        return page

    def _save_settings(self):
        self.config.update(
            {
                "provider": self.provider_combo.currentData(),
                "base_url": self.base_url_edit.text().strip(),
                "model": self.model_edit.text().strip(),
                "temperature": self.temperature_spin.value(),
                "max_tokens": self.max_tokens_spin.value(),
            }
        )

        new_key = self.api_key_edit.text().strip()
        self.api_key = new_key

        if set_api_key(new_key):
            self.config.pop("api_key", None)
        else:
            # 系统凭据不可用时退回到本地配置
            self.config["api_key"] = new_key

        try:
            save_config(self.config)
            QMessageBox.information(
                self,
                "保存成功",
                "设置已保存。",
            )
        except Exception as exc:
            QMessageBox.critical(
                self,
                "保存失败",
                str(exc),
            )

    def _run_task(self, page: TaskPage):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(
                self,
                "提示",
                "当前还有任务正在执行。",
            )
            return

        user_text = page.source_edit.toPlainText().strip()

        system_prompt = ""
        images: list[str] = []

        if page.mode == "translate":
            if not user_text:
                QMessageBox.warning(
                    self,
                    "提示",
                    "请输入需要翻译的内容。",
                )
                return

            source_language, target_language = (
                self._detect_language(user_text)
            )

            translation_rule = self.rules.get(
                "translate_prompts", {}
            ).get("ZH", {})

            system_prompt = str(
                translation_rule.get("content", "")
            ).replace(
                "{src_lang}",
                source_language,
            ).replace(
                "{dst_lang}",
                target_language,
            )

        elif page.mode == "expand":
            if not user_text:
                QMessageBox.warning(
                    self,
                    "提示",
                    "请输入需要优化的提示词。",
                )
                return

            rule = self.rules.get(
                "expand_prompts", {}
            ).get(page.rule_combo.currentData(), {})

            system_prompt = str(rule.get("content", ""))

        elif page.mode == "caption":
            image_path = page.image_edit.text().strip()
            if not image_path:
                QMessageBox.warning(
                    self,
                    "提示",
                    "图片反推需要选择参考图片。",
                )
                return

            rule = self.rules.get(
                "vision_prompts", {}
            ).get(page.rule_combo.currentData(), {})

            system_prompt = str(rule.get("content", ""))
            images = [image_path]

            if not user_text:
                user_text = (
                    "请根据提供的参考图生成完整、"
                    "可直接用于图像生成的提示词。"
                )

        elif page.mode == "edit":
            image_path = page.image_edit.text().strip()
            if not image_path:
                QMessageBox.warning(
                    self,
                    "提示",
                    "图像编辑指令需要选择参考图片。",
                )
                return

            if not user_text:
                QMessageBox.warning(
                    self,
                    "提示",
                    "请输入图像编辑要求。",
                )
                return

            rule = self.rules.get(
                "expand_prompts", {}
            ).get(page.rule_combo.currentData(), {})

            system_prompt = str(rule.get("content", ""))
            images = [image_path]

        elif page.mode == "kontext":
            image_path = page.image_edit.text().strip()
            if not image_path:
                QMessageBox.warning(
                    self,
                    "提示",
                    "Kontext 指令优化需要选择参考图片。",
                )
                return

            if not user_text:
                QMessageBox.warning(
                    self,
                    "提示",
                    "请输入图像编辑要求。",
                )
                return

            preset = self.kontext.get(
                "kontext_presets", {}
            ).get(page.rule_combo.currentData(), {})

            prefix = str(
                self.kontext.get("kontext_prefix", "")
            )
            suffix = str(
                self.kontext.get("kontext_suffix", "")
            )
            preset_content = str(
                preset.get("content", "")
            )

            system_prompt = "\n\n".join(
                part
                for part in (
                    prefix,
                    preset_content,
                    suffix,
                )
                if part
            )

            images = [image_path]

        if not system_prompt:
            QMessageBox.warning(
                self,
                "提示",
                "没有找到对应的系统规则。",
            )
            return

        self._start_generation(
            system_prompt,
            user_text,
            images,
            page.output_edit,
        )

    def _start_generation(
        self,
        system_prompt: str,
        user_text: str,
        images: list[str],
        output: QPlainTextEdit,
    ):
        if not self.config.get("model"):
            QMessageBox.warning(
                self,
                "提示",
                "请先在设置中填写模型名称。",
            )
            return

        request_config = dict(self.config)
        request_config["api_key"] = self.api_key

        self.active_output = output

        for button in self.generate_buttons:
            button.setEnabled(False)

        self.worker = GenerateWorker(
            request_config,
            system_prompt,
            user_text,
            images,
        )
        self.worker.succeeded.connect(
            self._generation_succeeded
        )
        self.worker.failed.connect(self._generation_failed)
        self.worker.finished.connect(self._generation_finished)
        self.worker.start()

    def _generation_succeeded(self, result: str):
        if self.active_output:
            self.active_output.setPlainText(result)

    def _generation_failed(self, message: str):
        QMessageBox.critical(
            self,
            "生成失败",
            message,
        )

    def _generation_finished(self):
        for button in self.generate_buttons:
            button.setEnabled(True)

        if self.worker:
            self.worker.deleteLater()
            self.worker = None

    @staticmethod
    def _detect_language(text: str) -> tuple[str, str]:
        has_chinese = bool(
            re.search(r"[\u3400-\u9fff]", text)
        )

        if has_chinese:
            return "Chinese", "English"

        return "English", "Chinese"


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("PromptAssistantDesktop")
    app.setOrganizationName("PromptAssistant")

    style = app.style()
    if style:
        app.setStyle("Fusion")

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
