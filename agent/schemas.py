"""Pydantic v2 схемы для структурированного вывода агента, судьи и отчёта."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Hypothesis(BaseModel):
    """Гипотеза улучшения ML-модели на текущей итерации."""

    title: str = Field(..., description="Краткое название гипотезы")
    rationale: str = Field(..., description="Почему это должно улучшить метрику")
    rag_query: str = Field(..., description="Запрос в базу знаний ML-приёмов")


class PatchProposal(BaseModel):
    """Предложение нового Python-скрипта для эксперимента."""

    hypothesis: Hypothesis
    code: str = Field(..., description="Полный исполняемый Python-скрипт")


class JudgeScore(BaseModel):
    """Оценка итогового отчёта агента (LLM-as-a-Judge)."""

    clarity: int = Field(..., ge=1, le=5, description="Ясность и структура отчёта")
    scientific_rigor: int = Field(..., ge=1, le=5, description="Обоснованность гипотез и метрик")
    actionability: int = Field(..., ge=1, le=5, description="Практическая ценность рекомендаций")
    comment: str = Field(..., description="Краткий комментарий судьи")


class Report(BaseModel):
    """Итоговая сводка прогона агента."""

    session_id: str
    mode: str
    task_name: str
    metric_name: str
    baseline_score: float
    best_score: float
    test_score: float | None = None
    test_error: str | None = None
    pass_at_1: float
    total_tokens: int
    total_time_sec: float
    iterations: int
    report_path: str
    plot_path: str
