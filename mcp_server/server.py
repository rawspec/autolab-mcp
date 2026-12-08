"""FastMCP-инструменты для поиска и оценки ML-экспериментов."""

from __future__ import annotations

import json
import os
import time

from mcp.server.fastmcp import FastMCP

from mcp_server.ast_guard import validate_input
from mcp_server.rag import HybridRAG
from mcp_server.runner import MAX_CODE, ExperimentError, evaluate_candidate
from mcp_server.tracker import ExperimentTracker
from tasks.evaluation import get_task, load_splits

mcp = FastMCP("AutoLab-MCP")
tracker = ExperimentTracker()
rag = HybridRAG()


def _json(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False)


def _check_mode(mock_mode: bool) -> None:
    if not mock_mode and os.getenv("AUTOLAB_DEMO_ONLY", "").lower() == "true":
        raise ValueError("Этот экземпляр запускает только встроенное демо.")


@mcp.tool()
def begin_session(task_name: str, mock_mode: bool = True) -> str:
    """Создаёт независимый сеанс экспериментов."""
    task = get_task(task_name)
    _check_mode(mock_mode)
    return tracker.create_session(task.name, task.metric, "mock" if mock_mode else "live")


@mcp.tool()
def inspect_dataset(task_name: str) -> str:
    """Описывает обучающую выборку без передачи строк из данных."""
    task = get_task(task_name)
    train, _, _ = load_splits(task)
    counts = train[task.target].value_counts(normalize=True).round(3)
    return _json({
        "task_name": task.name,
        "shape": list(train.shape),
        "columns": train.dtypes.astype(str).to_dict(),
        "target_column": task.target,
        "class_balance": {str(label): float(count) for label, count in counts.items()},
        "missing_values": train.isna().sum().to_dict(),
    })


@mcp.tool()
def search_ml_knowledge(query: str, top_k: int = 3) -> str:
    """Ищет ML/NLP-приёмы через BM25 и TF-IDF или эмбеддинги."""
    if not 1 <= top_k <= 20:
        raise ValueError("top_k должен быть от 1 до 20.")
    return _json(rag.search_hybrid(query=query, top_k=top_k))


@mcp.tool()
def run_experiment(
    task_name: str, session_id: str, code: str, hypothesis: str, parent_run_id: int | None = None
) -> str:
    """Запускает кандидата и вычисляет фиксированную метрику по validation."""
    task = get_task(task_name)
    session = tracker.get_session(task_name, session_id)
    _check_mode(session["mode"] == "mock")
    if session["state"] != "open":
        raise ValueError("Сеанс закрыт для новых экспериментов.")
    if len(code) > MAX_CODE or len(hypothesis) > 4000:
        return _json({"status": "blocked", "traceback": "Слишком длинный скрипт или гипотеза."})
    start = time.perf_counter()
    score, error = None, None
    try:
        ok, reasons = validate_input(hypothesis, is_code=False)
        if not ok:
            raise ExperimentError("blocked", "\n".join(reasons))
        train, val, _ = load_splits(task)
        score = evaluate_candidate(task, train, val, code, bundled=session["mode"] == "mock")
        status = "success"
    except ExperimentError as exc:
        status, error = exc.status, str(exc)
    result = tracker.log_run(
        task_name, hypothesis, code, status, task.metric, score, error,
        time.perf_counter() - start, parent_run_id, session_id=session_id,
    )
    return _json({**result, "traceback": error})


@mcp.tool()
def get_experiment_history(task_name: str, session_id: str) -> str:
    """Возвращает только историю указанного сеанса."""
    session = tracker.get_session(task_name, session_id)
    history = tracker.get_history(task_name, session_id)
    best = tracker.get_best_run(task_name, session_id)
    return _json({
        "total_runs": len(history),
        "best_run_id": best["id"] if best else None,
        "best_score": best["score"] if best else None,
        "history": history,
        "state": session["state"],
    })


@mcp.tool()
def get_best_code(task_name: str, session_id: str) -> str:
    """Возвращает идентификатор, метрику и код лучшего кандидата на validation."""
    task = get_task(task_name)
    tracker.get_session(task_name, session_id)
    best = tracker.get_best_run(task_name, session_id)
    return _json({
        "run_id": best["id"] if best else None,
        "score": best["score"] if best else None,
        "code": best["code"] if best else task.baseline,
    })


@mcp.tool()
def finalize_session(task_name: str, session_id: str) -> str:
    """Закрывает подбор и один раз оценивает победителя на test."""
    task = get_task(task_name)
    session = tracker.get_session(task_name, session_id)
    _check_mode(session["mode"] == "mock")
    train, _, test = load_splits(task)
    best = tracker.claim_final(task_name, session_id)
    score, error = None, None
    try:
        score = evaluate_candidate(task, train, test, best["code"], bundled=session["mode"] == "mock")
    except ExperimentError as exc:
        error = f"Финальная оценка завершилась со статусом {exc.status}."
    finally:
        tracker.store_final(task_name, session_id, score, error or (None if score is not None else "Оценка прервана."))
    return _json({"test_score": score, "test_error": error})


if __name__ == "__main__":
    mcp.run()
