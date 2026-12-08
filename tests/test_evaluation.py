import json
import sqlite3
import subprocess

import pandas as pd
import pytest

from mcp_server import runner
from mcp_server.tracker import ExperimentTracker
from tasks.evaluation import get_task, load_splits, score_predictions
from training import train_grpo_colab as training


def test_nlp_splits_are_disjoint_by_template():
    task = get_task("ru_support_nlp")
    source = pd.read_csv("tasks/ru_support_nlp/dataset.csv")
    train, validation, test = load_splits(task)
    groups = [set(source.loc[frame.index, "template_id"]) for frame in (train, validation, test)]
    assert sum(map(len, groups)) == len(set.union(*groups)) == source["template_id"].nunique()
    assert all(list(frame.columns) == ["text", "label"] for frame in (train, validation, test))
    assert all(set(frame["label"]) == set(source["label"]) for frame in (train, validation, test))


@pytest.mark.parametrize("predictions", [[0.5], [0.2, float("nan")], [0.2, True], [0.2, 1.5], 0.99])
def test_invalid_predictions_rejected(predictions):
    with pytest.raises(ValueError):
        score_predictions(get_task("credit_scoring"), pd.Series([0, 1]), predictions)


def test_worker_gets_features_only_and_metric_is_computed_outside(monkeypatch):
    task = get_task("credit_scoring")
    train = pd.DataFrame({"value": [1, 2], "target": [0, 1]})
    validation = pd.DataFrame({"value": [3, 5], "target": [0, 1]})

    def fake_worker(path):
        assert {file.name for file in path.iterdir()} == {"train.csv", "predict.csv", "experiment.py"}
        assert list(pd.read_csv(path / "train.csv").columns) == ["value", "target"]
        assert list(pd.read_csv(path / "predict.csv").columns) == ["value"]
        return subprocess.CompletedProcess([], 0, json.dumps({"predictions": [0.9, 0.1]}).encode(), b"")

    monkeypatch.setattr(runner, "_run_isolated", fake_worker)
    assert runner.evaluate_candidate(task, train, validation, "print('candidate')") == 0.0
    with pytest.raises(runner.ExperimentError, match="только встроенные"):
        runner.evaluate_candidate(task, train, validation, "print('candidate')", bundled=True)


def test_isolated_worker_configuration(monkeypatch, tmp_path):
    captured = []

    def fake_run(command, **kwargs):
        captured.extend(command)
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    monkeypatch.setenv("LLM_API_KEY", "do-not-inherit")
    runner._run_isolated(tmp_path)
    for flag in (
        "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--user=65534:65534", "--pids-limit=64", "--memory=1g", "--cpus=1", "--pull=never",
    ):
        assert flag in captured
    assert not any("LLM_API_KEY" in item or "do-not-inherit" in item for item in captured)


def test_finalize_freezes_winner(tmp_path):
    tracker = ExperimentTracker(tmp_path / "experiments.db")
    session = tracker.create_session("demo", "f1_macro", "mock")
    run = tracker.log_run("demo", "Baseline", "code", "success", "f1_macro", 0.0, session_id=session)
    assert tracker.claim_final("demo", session)["id"] == run["run_id"]
    with pytest.raises(ValueError):
        tracker.log_run("demo", "new", "code", "success", "f1_macro", 0.5, session_id=session)
    with pytest.raises(ValueError):
        tracker.claim_final("demo", session)
    tracker.store_final("demo", session, 0.0, None)
    assert tracker.get_session("demo", session)["test_score"] == 0.0


def test_tracker_migrates_existing_database(tmp_path):
    db = tmp_path / "legacy.db"
    with sqlite3.connect(db) as conn:
        conn.executescript("""
            CREATE TABLE experiments (
                id INTEGER PRIMARY KEY, task_name TEXT, parent_run_id INTEGER, hypothesis TEXT,
                code TEXT, status TEXT, metric_name TEXT, score REAL, delta REAL, error_text TEXT,
                duration_sec REAL, created_at TEXT
            );
            INSERT INTO experiments (task_name, hypothesis, status, metric_name, score)
            VALUES ('credit_scoring', 'old', 'success', 'roc_auc', 0.5);
        """)
    tracker = ExperimentTracker(db)
    session = tracker.create_session("credit_scoring", "roc_auc", "mock")
    assert tracker.get_best_run("credit_scoring")["score"] == 0.5
    assert tracker.get_history("credit_scoring", session) == []


def test_training_reward_is_validation_delta(monkeypatch):
    monkeypatch.setattr(training, "_training_data", lambda name: (name, "train", "val"))

    def fake_evaluation(task, train, evaluation, code):
        assert (task, train, evaluation, code) == ("credit_scoring", "train", "val", "pass")
        return 0.625

    monkeypatch.setattr(training, "evaluate_candidate", fake_evaluation)
    assert training.verifiable_reward_fn(["pass"], ["credit_scoring"], [0.5]) == [0.125]
