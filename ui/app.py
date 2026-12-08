"""Streamlit-интерфейс для запуска и просмотра сохранённых сеансов."""

import os

import pandas as pd
import streamlit as st

from agent.orchestrator import run_agent
from mcp_server.tracker import ExperimentTracker
from tasks.evaluation import TASKS
from tasks.prepare_tasks import prepare_all

st.set_page_config(page_title="AutoLab MCP", layout="wide")
st.title("AutoLab MCP")
prepare_all()
tracker = ExperimentTracker()

with st.sidebar:
    task_name = st.selectbox("Задача", list(TASKS), key="task_choice")
    demo_only = os.getenv("AUTOLAB_DEMO_ONLY", "").lower() == "true"
    mock_mode = True if demo_only else st.toggle(
        "Демо без API-ключа", value=os.getenv("MOCK_MODE", "true").lower() == "true"
    )
    max_iters = st.slider("Число итераций с baseline", 2, 4 if mock_mode else 6, 4)
    start = st.button("Запустить", type="primary")

view_key = f"session_{task_name}"
if start:
    try:
        with st.spinner("Выполняются эксперименты…"):
            report = run_agent(task_name, max_iterations=max_iters, mock_mode=mock_mode)
        st.session_state[view_key] = report.session_id
    except Exception as exc:
        st.error(str(exc))

sessions = tracker.list_sessions(task_name)
by_id = {session["id"]: session for session in sessions}
if tracker.get_history(task_name):
    by_id["legacy"] = None


def session_label(session_id):
    session = by_id[session_id]
    if session is None:
        return "Архив до перехода на сеансы"
    return f"{session['created_at'][:19].replace('T', ' ')} UTC · {session['mode']} · {session_id[:8]}"


if not by_id:
    st.info("У этой задачи пока нет запусков.")
    st.stop()

session_id = st.selectbox("Сеанс", list(by_id), key=view_key, format_func=session_label)
session = by_id[session_id]
history = tracker.get_history(task_name, session_id)
best = tracker.get_best_run(task_name, session_id)

if session is not None:
    if session["test_score"] is not None:
        st.metric(f"Test · {session['metric_name']}", f"{session['test_score']:.4f}")
    elif session["test_error"]:
        st.warning(session["test_error"])
    elif session["state"] != "complete":
        st.caption("Финальная оценка пока недоступна.")

if history:
    table = pd.DataFrame(history)
    st.dataframe(
        table[["id", "hypothesis", "status", "score", "delta", "duration_sec", "error_text"]],
        hide_index=True,
    )
    scored = table.loc[table["status"] == "success", ["id", "score"]].set_index("id")
    if not scored.empty:
        st.line_chart(scored.rename(columns={"score": "Validation" if session is not None else "Архивная метрика"}))

if best:
    st.subheader(f"Лучший запуск #{best['id']} · {best['score']:.4f}")
    st.code(best["code"], language="python")
