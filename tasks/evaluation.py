"""Данные и метрики, которыми управляет стенд."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

TASKS_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Task:
    name: str
    target: str
    metric: str

    @property
    def baseline(self) -> str:
        return (TASKS_DIR / self.name / "baseline.py").read_text(encoding="utf-8").strip()


TASKS = {
    "ru_support_nlp": Task("ru_support_nlp", "label", "f1_macro"),
    "credit_scoring": Task("credit_scoring", "target", "roc_auc"),
}


def get_task(task_name: str) -> Task:
    try:
        return TASKS[task_name]
    except KeyError:
        raise ValueError(f"Неизвестная задача: {task_name}") from None


def load_splits(task: Task) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_dir = Path(os.getenv("AUTOLAB_DATA_DIR", str(TASKS_DIR)))
    data = pd.read_csv(data_dir / task.name / "dataset.csv")
    if task.name == "ru_support_nlp":
        # Каждый исходный шаблон встречается ровно в одной выборке.
        rng = np.random.default_rng(42)
        val_groups, test_groups = [], []
        for _, rows in data.groupby(task.target):
            groups = sorted(rows["template_id"].unique())
            if len(groups) < 3:
                raise ValueError("Для каждого класса нужно хотя бы три NLP-шаблона.")
            val, test = rng.permutation(groups)[:2]
            val_groups.append(val)
            test_groups.append(test)
        is_val = data["template_id"].isin(val_groups)
        is_test = data["template_id"].isin(test_groups)
        features = data[["text", task.target]]
        return features.loc[~(is_val | is_test)], features.loc[is_val], features.loc[is_test]

    train, remainder = train_test_split(
        data, test_size=0.4, random_state=42, stratify=data[task.target]
    )
    val, test = train_test_split(
        remainder, test_size=0.5, random_state=42, stratify=remainder[task.target]
    )
    return train, val, test


def score_predictions(task: Task, labels: pd.Series, predictions: object) -> float:
    if not isinstance(predictions, list) or len(predictions) != len(labels):
        raise ValueError(f"Ожидался массив из {len(labels)} предсказаний.")
    if task.metric == "f1_macro":
        classes = set(labels.unique())
        if any(not isinstance(value, str) or value not in classes for value in predictions):
            raise ValueError("Предсказания должны содержать известные названия классов.")
        return float(f1_score(labels, predictions, average="macro", zero_division=0))
    if any(
        type(value) not in (int, float) or not 0 <= value <= 1 or not math.isfinite(value)
        for value in predictions
    ):
        raise ValueError("Ожидались вероятности класса 1 от 0 до 1.")
    return float(roc_auc_score(labels, predictions))
