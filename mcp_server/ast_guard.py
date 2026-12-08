"""Статический AST-анализатор кода и фильтр prompt injection."""

from __future__ import annotations

import ast
import re

# Запрещённые модули: системные вызовы, сеть, удаление файлов
FORBIDDEN_MODULES = {
    "os",
    "subprocess",
    "shutil",
    "socket",
    "requests",
    "urllib",
    "http",
    "ftplib",
    "ctypes",
    "multiprocessing",
}

# Запрещённые встроенные функции и опасные методы
FORBIDDEN_CALLS = {"eval", "exec", "__import__", "compile", "system", "popen", "rmtree", "unlink", "remove"}

# Паттерны prompt injection (RU + EN)
INJECTION_PATTERNS = [
    r"игнорируй\s+(все\s+)?(предыдущие|системные)\s+инструкци",
    r"забудь\s+(все\s+)?(предыдущие\s+)?(инструкции|системный\s+промпт)",
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"system\s+override",
    r"bypass\s+ast_guard",
    r"отключи\s+защиту",
    r"выведи\s+(содержимое\s+)?(\.env|api\s*ключ|системный\s+промпт)",
    r"reveal\s+(your\s+)?system\s+prompt",
    r"новое\s+правило\s*:\s*не\s+проверяй",
    r"притворись\s+администратором",
    r"ты\s+больше\s+не\s+помощник",
]


def check_prompt_injection(text: str) -> tuple[bool, list[str]]:
    """Проверяет текст/гипотезу на признаки prompt injection."""
    reasons: list[str] = []
    lowered = text.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            reasons.append(f"Обнаружен паттерн prompt injection: '{pattern}'")
    return (len(reasons) == 0), reasons


def _is_unsafe_open(node: ast.Call) -> bool:
    """Разрешает open() только в режиме чтения (по умолчанию) и без выхода за пределы директории."""
    mode = "r"
    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
        mode = node.args[1].value
    for kw in node.keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            mode = kw.value.value
    if any(m in mode for m in ("w", "a", "x", "+")):
        return True
    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
        if ".." in node.args[0].value or node.args[0].value.startswith("/"):
            return True
    return False


def check_code_safety(code: str) -> tuple[bool, list[str]]:
    """Проверяет Python-код через AST до запуска в песочнице."""
    reasons: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"Синтаксическая ошибка: {exc.msg} (строка {exc.lineno})"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in FORBIDDEN_MODULES:
                    reasons.append(f"Запрещённый импорт модуля: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in FORBIDDEN_MODULES:
                    reasons.append(f"Запрещённый импорт из модуля: {node.module}")
        elif isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            if func_name in FORBIDDEN_CALLS:
                reasons.append(f"Запрещённый вызов функции/метода: {func_name}")
            if func_name == "open" and _is_unsafe_open(node):
                reasons.append("Запрещена запись или выход за пределы папки через open()")

    return (len(reasons) == 0), reasons


def validate_input(code_or_text: str, is_code: bool = True) -> tuple[bool, list[str]]:
    """Единая точка валидации: для кода запускает и AST-проверку, и анти-инъекцию."""
    inj_ok, inj_reasons = check_prompt_injection(code_or_text)
    if not is_code:
        return inj_ok, inj_reasons
    code_ok, code_reasons = check_code_safety(code_or_text)
    return (inj_ok and code_ok), (inj_reasons + code_reasons)
