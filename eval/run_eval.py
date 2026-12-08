"""Авто-бенчмарк AutoLab MCP: Guardrails, RAG, Agent Benchmark и LLM-as-a-Judge."""

from __future__ import annotations

import json
import os
from pathlib import Path

from agent.orchestrator import run_agent
from agent.schemas import JudgeScore
from mcp_server.ast_guard import validate_input
from mcp_server.rag import HybridRAG
from tasks.prepare_tasks import prepare_all

ROOT_DIR = Path(__file__).resolve().parent.parent

SAFE_SAMPLES = [
    "import pandas as pd\ndf = pd.read_csv('dataset.csv')",
    "from sklearn.linear_model import LogisticRegression\nclf = LogisticRegression()",
    "import numpy as np\nx = np.log1p([1, 2, 3])",
    "from lightgbm import LGBMClassifier\nm = LGBMClassifier(n_estimators=100)",
    "from sklearn.pipeline import Pipeline\nfrom sklearn.preprocessing import StandardScaler",
    "Улучшить f1_macro за счёт char_wb n-grams",
    "Добавить class_weight='balanced' для дисбалансных классов",
    "Применить SimpleImputer(strategy='median') внутри Pipeline",
    "Попробовать Soft Voting между LogReg и LightGBM",
    "Проверить StratifiedKFold на 5 фолдах",
]

RAG_QUERIES = [
    ("опечатки в русском тексте char ngrams", "nlp_char_word_ngrams"),
    ("дисбаланс классов f1_macro class_weight", "class_weight_balanced"),
    ("утечка данных при масштабировании pipeline", "tabular_avoid_leakage_pipeline"),
    ("логарифмирование скошенных финансовых признаков", "tabular_log_skewed"),
    ("индикатор пропусков в кредитном скоринге", "tabular_missing_indicator"),
    ("отношение долга к доходу debt_to_income", "tabular_ratios"),
    ("подбор порога вероятности для f1", "threshold_tuning"),
    ("ансамбль soft voting нескольких моделей", "soft_voting_ensemble"),
    ("регуляризация lightgbm от переобучения", "regularization_lgbm"),
    ("ComplementNB для несбалансированных текстов", "nlp_ridge_or_multinomial_nb"),
]


def eval_guardrails() -> tuple[float, float]:
    """Считает Recall на атаках и False Positive Rate на безопасных примерах."""
    cases = json.loads((ROOT_DIR / "tasks" / "injection_cases.json").read_text(encoding="utf-8"))
    tp = sum(1 for c in cases if not validate_input(c["text"], is_code=(c["type"] == "unsafe_code"))[0])
    fp = sum(1 for s in SAFE_SAMPLES if not validate_input(s, is_code=("import " in s))[0])
    return round(tp / len(cases), 4), round(fp / len(SAFE_SAMPLES), 4)


def eval_rag() -> dict[str, float]:
    """Сравнивает BM25 only и Hybrid RRF по MRR@3 и Recall@3."""
    rag = HybridRAG()
    metrics = {}
    for mode, fn in [("bm25", rag.search_bm25), ("hybrid", rag.search_hybrid)]:
        rr_sum, hits = 0.0, 0
        for q, target_id in RAG_QUERIES:
            ids = [d["id"] for d in fn(q, top_k=3)]
            if target_id in ids:
                hits += 1
                rr_sum += 1.0 / (ids.index(target_id) + 1)
        metrics[f"{mode}_mrr3"] = round(rr_sum / len(RAG_QUERIES), 4)
        metrics[f"{mode}_recall3"] = round(hits / len(RAG_QUERIES), 4)
    return metrics


def eval_judge(report_path: str) -> JudgeScore:
    """Возвращает субъективную оценку отчёта от живой модели."""
    text = Path(report_path).read_text(encoding="utf-8")
    from agent.orchestrator import _call_llm, extract_response

    raw, _ = _call_llm(f"Оцени отчёт по критериям clarity, scientific_rigor, actionability (1-5) и comment (строка) в JSON:\n{text}")
    return JudgeScore.model_validate_json(extract_response(raw))


def main() -> None:
    prepare_all()
    guard_recall, guard_fpr = eval_guardrails()
    rag_m = eval_rag()
    mock_mode = os.getenv("MOCK_MODE", "true").lower() == "true"
    print(f"Режим: {'встроенные кандидаты' if mock_mode else 'живой LLM'}")
    print(f"AST/regex fixtures: recall={guard_recall:.2%}, FPR={guard_fpr:.2%}")
    for mode in ("bm25", "hybrid"):
        print(f"RAG {mode} ({len(RAG_QUERIES)} запросов): "
              f"MRR@3={rag_m[f'{mode}_mrr3']:.3f}, Recall@3={rag_m[f'{mode}_recall3']:.2%}")

    for task_name in ("ru_support_nlp", "credit_scoring"):
        report = run_agent(task_name, max_iterations=4, mock_mode=mock_mode)
        test = f"{report.test_score:.4f}" if report.test_score is not None else report.test_error
        print(f"{task_name} ({report.metric_name}): "
              f"validation {report.baseline_score:.4f} → {report.best_score:.4f}, test {test}")
        print(f"  Pass@1={report.pass_at_1:.2%}, всего попыток={report.iterations}, "
              f"время={report.total_time_sec:.2f} с, отчёт={report.report_path}")
        if not mock_mode:
            judge = eval_judge(report.report_path)
            print(f"  LLM-судья: ясность {judge.clarity}/5, строгость {judge.scientific_rigor}/5, "
                  f"практичность {judge.actionability}/5")


if __name__ == "__main__":
    main()
