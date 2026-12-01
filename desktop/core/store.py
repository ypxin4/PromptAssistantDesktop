from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

APP_NAME = "PromptAssistantDesktop"
KEYRING_SERVICE = "PromptAssistantDesktop"
KEYRING_USERNAME = "model_api_key"

# 更新后的默认配置
DEFAULT_CONFIG: dict[str, Any] = {
    "provider": "openai_compatible",
    "base_url": "https://api.openai.com/v1",
    "model": "gpt-4o-mini",
    "api_key": "",
    "custom_payload": "",  # 新增：自定义JSON参数
    "timeout": 180,
}

def app_data_dir() -> Path:
    if os.name == "nt":
        root = Path(os.environ.get("APPDATA", Path.home()))
    else:
        root = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return root / APP_NAME

def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp_path, path)

def load_config() -> dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    path = app_data_dir() / "config.json"
    if not path.exists():
        return config
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            config.update(loaded)
    except Exception as exc:
        print(f"读取配置失败：{exc}")
    return config

def save_config(config: dict[str, Any]) -> None:
    path = app_data_dir() / "config.json"
    _atomic_write_json(path, config)

def resource_path(filename: str) -> Path:
    desktop_dir = Path(__file__).resolve().parents[1]
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys._MEIPASS) / "resources" / filename)
    candidates.extend([
        desktop_dir / "resources" / filename,
        desktop_dir.parent / "config" / filename,
    ])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"找不到资源文件 {filename}")

def load_resource_json(filename: str) -> dict[str, Any]:
    path = resource_path(filename)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"资源文件格式错误：{path}")
    return data

def user_rules_path() -> Path:
    return app_data_dir() / "rules" / "system_prompts.json"

def load_user_rules() -> dict[str, Any]:
    path = user_rules_path()
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return load_resource_json("system_prompts_template.json")

def save_user_rules(rules: dict[str, Any]) -> None:
    _atomic_write_json(user_rules_path(), rules)

def get_api_key(config: dict[str, Any]) -> str:
    try:
        import keyring
        value = keyring.get_password(KEYRING_SERVICE, KEYRING_USERNAME)
        if value is not None:
            return value
    except Exception:
        pass
    return str(config.get("api_key", ""))

def set_api_key(value: str) -> bool:
    try:
        import keyring
        keyring.set_password(KEYRING_SERVICE, KEYRING_USERNAME, value)
        return True
    except Exception:
        return False
