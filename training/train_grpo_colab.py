"""LoRA SFT и опциональный GRPO с validation-наградой на Docker-воркере."""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import subprocess
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from agent.orchestrator import candidate_contract, extract_response
from mcp_server.runner import ExperimentError, evaluate_candidate
from mcp_server.tracker import DEFAULT_DB_PATH, ExperimentTracker
from tasks.evaluation import get_task, load_splits


def load_sft_and_grpo_datasets(db_path: str | Path = DEFAULT_DB_PATH) -> tuple[list[dict], list[dict]]:
    if not Path(db_path).exists():
        raise FileNotFoundError(f"База {db_path} не найдена. Сначала запустите агента.")
    ExperimentTracker(db_path)  # Применяет миграцию к старым базам.
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""
            SELECT e.*, b.score AS baseline_score
            FROM experiments e JOIN sessions s ON s.id = e.session_id
            JOIN experiments b ON b.id = (
                SELECT MIN(x.id) FROM experiments x
                WHERE x.session_id = s.id AND x.hypothesis = 'Baseline' AND x.status = 'success'
            )
            WHERE s.state = 'complete' AND e.status = 'success'
            ORDER BY e.id
        """).fetchall()

    sft, grpo, seen_sft, seen_grpo = [], [], set(), set()
    for row in rows:
        task = get_task(row["task_name"])
        prompt = (
            f"Задача: {task.name}. {candidate_contract(task.target, task.metric)}\n"
            f"Гипотеза: {row['hypothesis']}\nВерни только Python.\n"
        )
        key = (prompt, row["code"])
        if row["score"] >= row["baseline_score"] and key not in seen_sft:
            sft.append({"prompt": prompt, "completion": row["code"]})
            seen_sft.add(key)
        if prompt not in seen_grpo:
            grpo.append({"prompt": prompt, "task_name": task.name, "baseline_score": row["baseline_score"]})
            seen_grpo.add(prompt)
    return sft, grpo


@lru_cache(maxsize=2)
def _training_data(task_name: str):
    task = get_task(task_name)
    train, val, _ = load_splits(task)
    return task, train, val


def verifiable_reward_fn(completions: list[str], task_name: list[str], baseline_score: list[float], **kwargs) -> list[float]:
    """Реальный прирост на validation. Ошибки инфраструктуры прерывают обучение."""
    rewards = []
    for completion, name, baseline in zip(completions, task_name, baseline_score, strict=True):
        task, train, val = _training_data(name)
        try:
            score = evaluate_candidate(task, train, val, extract_response(completion))
            rewards.append(score - baseline)
        except ExperimentError as exc:
            if exc.status == "unavailable":
                raise
            rewards.append(-1.0)
    return rewards


def train_pipeline(
    db_path: str | Path = DEFAULT_DB_PATH,
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    *,
    sft_only: bool = False,
) -> None:
    if not sft_only and (
        shutil.which("docker") is None
        or subprocess.run(["docker", "info"], capture_output=True, timeout=15).returncode
    ):
        raise RuntimeError("Для GRPO нужен доступный Docker. В Colab без Docker запустите --sft-only.")
    from datasets import Dataset
    from peft import AutoPeftModelForCausalLM, LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    sft_rows, grpo_rows = load_sft_and_grpo_datasets(db_path)
    if not sft_rows:
        raise ValueError("Нет успешных экспериментов в завершённых сеансах.")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    lora = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    sft_path = "checkpoints/sft"
    sft_trainer = SFTTrainer(
        model=model_name,
        train_dataset=Dataset.from_list(sft_rows),
        processing_class=tokenizer,
        peft_config=lora,
        args=SFTConfig(
            output_dir=sft_path, max_steps=50, per_device_train_batch_size=1,
            gradient_accumulation_steps=4, max_length=2048, report_to="none",
            bf16=False, fp16=False,
        ),
    )
    sft_trainer.train()
    sft_trainer.save_model(sft_path)
    if sft_only:
        return

    del sft_trainer
    tokenizer.padding_side = "left"
    grpo_trainer = GRPOTrainer(
        model=AutoPeftModelForCausalLM.from_pretrained(sft_path, is_trainable=True),
        processing_class=tokenizer,
        reward_funcs=verifiable_reward_fn,
        train_dataset=Dataset.from_list(grpo_rows),
        args=GRPOConfig(
            output_dir="checkpoints/grpo", max_steps=50, num_generations=4,
            max_completion_length=1536, per_device_train_batch_size=1, generation_batch_size=4,
            remove_unused_columns=False, report_to="none", bf16=False, fp16=False,
        ),
    )
    grpo_trainer.train()
    grpo_trainer.save_model("checkpoints/grpo")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--db", default=str(DEFAULT_DB_PATH))
    cli.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    cli.add_argument("--sft-only", action="store_true")
    args = cli.parse_args()
    train_pipeline(args.db, args.model, sft_only=args.sft_only)
