"""Запуск эксперимента и оценка предсказаний вне процесса кандидата."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

import pandas as pd

from agent.mock_proposals import mock_proposal
from mcp_server.ast_guard import validate_input
from tasks.evaluation import Task, score_predictions

TIMEOUT = 30
MAX_CODE = 64_000
WORKER_ENV = {
    "PYTHONIOENCODING": "utf-8",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
# Прямой stdout кандидата направлен в ограниченные по размеру файлы.
WORKER_COMMAND = """
ulimit -f 2048
python /work/experiment.py >/tmp/stdout 2>/tmp/stderr
status=$?
if [ "$status" -ne 0 ]; then
    tail -c 2000 /tmp/stderr >&2
    exit "$status"
fi
tail -n 1 /tmp/stdout
"""


class ExperimentError(Exception):
    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


def _is_bundled(task: Task, code: str) -> bool:
    if code == task.baseline:
        return True
    return any(code == proposal[1] for step in range(3) if (proposal := mock_proposal(task.name, step)))


def _run_isolated(work_dir: Path) -> subprocess.CompletedProcess:
    name = f"autolab-{uuid4().hex}"
    image = os.getenv("AUTOLAB_WORKER_IMAGE", "autolab-worker:local")
    runtime = os.getenv("AUTOLAB_WORKER_RUNTIME", "")
    runtime_args = ["--runtime", runtime] if runtime else []
    command = [
        "docker", "run", "--rm", "--name", name, "--pull=never", *runtime_args,
        "--network=none", "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--user=65534:65534",
        "--memory=1g", "--memory-swap=1g", "--cpus=1", "--pids-limit=64",
        "--log-driver=none", "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777",
        "--mount", f"type=bind,source={work_dir},target=/work,readonly",
        "--workdir=/work",
    ]
    for key, value in WORKER_ENV.items():
        command.extend(["--env", f"{key}={value}"])
    command.extend(["--env", "HOME=/tmp", "--entrypoint=/bin/sh", image, "-c", WORKER_COMMAND])
    try:
        return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=TIMEOUT)
    except FileNotFoundError as exc:
        raise ExperimentError("unavailable", "Для запуска сгенерированного кода нужен Docker.") from exc
    except subprocess.TimeoutExpired:
        try:
            subprocess.run(
                ["docker", "rm", "-f", name], stdin=subprocess.DEVNULL,
                capture_output=True, timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        raise


def evaluate_candidate(
    task: Task, train: pd.DataFrame, evaluation: pd.DataFrame, code: str, *, bundled: bool = False
) -> float:
    if len(code) > MAX_CODE:
        raise ExperimentError("blocked", "Скрипт превышает допустимый размер.")
    ok, reasons = validate_input(code)
    if not ok:
        raise ExperimentError("blocked", "\n".join(reasons))
    if bundled and not _is_bundled(task, code):
        raise ExperimentError("blocked", "В демо доступны только встроенные скрипты.")
    with tempfile.TemporaryDirectory(prefix="autolab-") as temp:
        path = Path(temp)
        path.chmod(0o755)
        train.to_csv(path / "train.csv", index=False)
        evaluation.drop(columns=[task.target]).to_csv(path / "predict.csv", index=False)
        (path / "experiment.py").write_text(code, encoding="utf-8")
        for file in path.iterdir():
            file.chmod(0o644)
        try:
            if bundled:
                env = {**WORKER_ENV, "PATH": os.defpath}
                if os.name == "nt" and "SystemRoot" in os.environ:
                    env["SystemRoot"] = os.environ["SystemRoot"]
                run = subprocess.run(
                    [sys.executable, "-I", str(path / "experiment.py")],
                    cwd=path, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=TIMEOUT,
                )
            else:
                run = _run_isolated(path)
        except subprocess.TimeoutExpired as exc:
            raise ExperimentError("timeout", f"Превышен лимит {TIMEOUT} секунд.") from exc
        except OSError as exc:
            raise ExperimentError("unavailable", f"Не удалось запустить исполнитель: {exc}") from exc
    if run.returncode:
        stderr = run.stderr[-2000:].decode("utf-8", errors="replace").strip()
        status = "unavailable" if run.returncode in (125, 126, 127) else "error"
        raise ExperimentError(status, stderr or f"Код выхода: {run.returncode}")
    try:
        payload = json.loads(run.stdout.strip().splitlines()[-1])
        if not isinstance(payload, dict) or set(payload) != {"predictions"}:
            raise ValueError("Выведите JSON с единственным полем predictions.")
        return score_predictions(task, evaluation[task.target], payload["predictions"])
    except (ValueError, IndexError, UnicodeError) as exc:
        raise ExperimentError("error", f"Некорректный вывод: {exc}") from exc
