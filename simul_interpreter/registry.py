from __future__ import annotations
import importlib
import importlib.util
import importlib.metadata
from pathlib import Path
from typing import Any

REGISTRY: dict[str, dict[str, Any]] = {"asr": {}, "translator": {}, "tts": {}, "output": {}}

def register(kind: str, name: str):
    def deco(cls):
        REGISTRY.setdefault(kind, {})[name] = cls
        return cls
    return deco

def create(kind: str, name: str, *args, **kwargs):
    if name not in REGISTRY.get(kind, {}):
        raise KeyError(f"未知 {kind} 插件: {name}；可用: {list(REGISTRY.get(kind, {}))}")
    return REGISTRY[kind][name](*args, **kwargs)

def load_plugins(extra_dir: str | None = None) -> list[str]:
    """加载 entry points 和项目 plugins/ 目录下的第三方插件模块。"""
    loaded: list[str] = []
    # 先加载内置 provider 模块，确保 @register 装饰器执行
    for mod in ("simul_interpreter.asr", "simul_interpreter.translator", "simul_interpreter.tts"):
        try:
            importlib.import_module(mod)
        except Exception as exc:
            print(f"[registry] 内置模块 {mod} 加载失败: {exc}")
    try:
        eps = importlib.metadata.entry_points(group="simul_interpreter.plugins")
    except TypeError:
        eps = importlib.metadata.entry_points().get("simul_interpreter.plugins", [])
    for ep in eps:
        try:
            mod = ep.load()
            hook = getattr(mod, "setup", None) or getattr(mod, "register", None)
            if callable(hook):
                try: hook()
                except TypeError: pass   # 装饰器函数被当作钩子时忽略
            loaded.append(ep.name)
        except Exception as exc:
            print(f"[plugins] {ep.name} 加载失败: {exc}")
    d = Path(extra_dir) if extra_dir else Path(__file__).resolve().parents[1] / "plugins"
    if d.is_dir():
        for f in d.glob("*.py"):
            if f.name.startswith("_"): continue
            try:
                spec = importlib.util.spec_from_file_location(f"si_plugin_{f.stem}", f)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                hook = getattr(mod, "setup", None) or getattr(mod, "register", None)
                if callable(hook):
                    try: hook()
                    except TypeError: pass
                loaded.append(f.stem)
            except Exception as exc:
                print(f"[plugins] {f.name} 加载失败: {exc}")
    return loaded
