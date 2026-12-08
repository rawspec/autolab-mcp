"""Детерминированная генерация встроенных ML/NLP задач."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

TASKS_DIR = Path(__file__).resolve().parent


def _inject_typos(text: str, rng: random.Random, prob: float = 0.25) -> str:
    """Добавляет реалистичные опечатки в текст для проверки устойчивости NLP-моделей."""
    if rng.random() > prob or len(text) < 8:
        return text
    chars = list(text)
    idx = rng.randint(1, len(chars) - 2)
    if chars[idx].isalpha() and chars[idx + 1].isalpha():
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
    return "".join(chars)


def prepare_ru_support_nlp(force: bool = False) -> Path:
    """Генерирует датасет обращений клиентов (800 строк, 4 класса)."""
    task_dir = TASKS_DIR / "ru_support_nlp"
    task_dir.mkdir(parents=True, exist_ok=True)
    data_path = task_dir / "dataset.csv"

    if force or not data_path.exists() or "template_id" not in pd.read_csv(data_path, nrows=0).columns:
        rng = random.Random(42)
        templates = {
            "billing": (0.40, [
                "Здравствуйте, списали лишнюю сумму за тариф, верните деньги пожалуйста",
                "Не проходит оплата картой в личном кабинете, ошибка платежа",
                "Нужен закрывающий акт и счет на оплату за прошлый месяц",
                "Почему изменилась стоимость подписки без предупреждения?",
                "Прошу сделать перерасчет по договору, двойное списание средств",
            ]),
            "tech_issue": (0.30, [
                "Приложение падает с ошибкой 500 при попытке открыть отчет",
                "Не приходят push-уведомления и письма на корпоративную почту",
                "Сервис очень медленно работает, таймаут при загрузке файла",
                "Не могу войти в аккаунт после обновления пароля, пишет ошибка токена",
                "Поломалась интеграция по API, возвращает пустой ответ сервера",
            ]),
            "meeting_request": (0.18, [
                "Добрый день, давайте созвонимся в четверг в 15:00 обсудить пилот",
                "Хотим назначить встречу с вашим менеджером по внедрению",
                "Когда вам удобно провести демо платформы для нашей команды?",
                "Прошу прислать ссылку на зум для обсуждения условий контракта",
            ]),
            "spam": (0.12, [
                "СРОЧНО! Вы выиграли приз 100000 рублей, перейдите по ссылке!!!",
                "Раскрутка вашего бизнеса и дешевые лиды, пишите в телеграм",
                "Бесплатный кредит без справок и поручителей, жми сейчас!",
                "Супер скидка 90% только сегодня, успей купить курс",
            ]),
        }
        rows = []
        n_rows = 800
        classes = list(templates.keys())
        weights = [templates[c][0] for c in classes]
        for i in range(n_rows):
            label = rng.choices(classes, weights=weights, k=1)[0]
            label_templates = templates[label][1]
            template_index = rng.randrange(len(label_templates))
            base_text = label_templates[template_index]
            noise = rng.choice(["", " срочно", " спасибо", " ошибка приложения", " оплата", " ???", " !"])
            text = _inject_typos(base_text + noise, rng, prob=0.55)
            rows.append({"id": i, "text": text, "label": label, "template_id": f"{label}_{template_index}"})
        pd.DataFrame(rows).to_csv(data_path, index=False)

    return task_dir


def prepare_credit_scoring(force: bool = False) -> Path:
    """Генерирует табличный датасет кредитного скоринга (1500 строк)."""
    task_dir = TASKS_DIR / "credit_scoring"
    task_dir.mkdir(parents=True, exist_ok=True)
    data_path = task_dir / "dataset.csv"

    if not data_path.exists() or force:
        rng = np.random.default_rng(42)
        n = 1500
        age = rng.integers(21, 68, size=n).astype(float)
        income = rng.lognormal(mean=11.0, sigma=0.6, size=n)
        debt = income * rng.uniform(0.05, 0.85, size=n)
        loan_amount = rng.lognormal(mean=12.0, sigma=0.7, size=n)
        credit_history_months = rng.integers(0, 180, size=n).astype(float)
        late_payments = rng.poisson(lam=0.7, size=n).astype(float)
        employment_type = rng.choice(["full_time", "self_employed", "part_time", "unemployed"], size=n, p=[0.6, 0.2, 0.12, 0.08])
        region = rng.choice(["moscow", "spb", "regions"], size=n, p=[0.35, 0.2, 0.45])

        # Нелинейный риск дефолта (целевой класс 1 — дефолт, ~18%)
        logit = (
            -2.4
            + 1.6 * (debt / (income + 1.0))
            + 0.45 * late_payments
            - 0.008 * credit_history_months
            + 0.8 * (employment_type == "unemployed").astype(float)
            + 0.35 * (loan_amount / (income + 1.0) > 3.0).astype(float)
            + rng.normal(0, 0.5, size=n)
        )
        prob = 1.0 / (1.0 + np.exp(-logit))
        target = (rng.uniform(0, 1, size=n) < prob).astype(int)

        # Добавляем пропуски и выбросы
        income[rng.choice(n, size=90, replace=False)] = np.nan
        age[rng.choice(n, size=45, replace=False)] = np.nan
        outlier_idx = rng.choice(n, size=15, replace=False)
        debt[outlier_idx] *= 25.0

        df = pd.DataFrame({
            "age": age,
            "income": income,
            "debt": debt,
            "loan_amount": loan_amount,
            "credit_history_months": credit_history_months,
            "late_payments": late_payments,
            "employment_type": employment_type,
            "region": region,
            "target": target,
        })
        df.to_csv(data_path, index=False)

    return task_dir


def prepare_all(force: bool = False) -> None:
    """Идемпотентно подготавливает все встроенные задачи."""
    prepare_ru_support_nlp(force=force)
    prepare_credit_scoring(force=force)


if __name__ == "__main__":
    import sys
    prepare_all(force="--force" in sys.argv)
    print("Tasks prepared successfully.")
