"""Проверенные варианты для воспроизводимого демонстрационного прогона."""

from agent.schemas import Hypothesis


def mock_proposal(task_name: str, step: int) -> tuple[Hypothesis, str] | None:
    """Детерминированные, но реалистичные шаги улучшения для MOCK_MODE=true."""
    if task_name == "ru_support_nlp":
        steps = [
            (
                Hypothesis(title="Class weight balanced + C=2.0", rationale="Балансировка классов для f1_macro", rag_query="class_weight balanced f1_macro"),
                '''import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("train.csv")
evaluation = pd.read_csv("predict.csv")
X_tr, X_te, y_tr = df["text"], evaluation["text"], df["label"]
vec = TfidfVectorizer(max_features=3000, sublinear_tf=True)
clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=42)
clf.fit(vec.fit_transform(X_tr), y_tr)
print(json.dumps({"predictions": clf.predict(vec.transform(X_te)).tolist()}))''',
            ),
            (
                Hypothesis(title="Char + Word N-grams FeatureUnion", rationale="Устойчивость к опечаткам через char_wb (3,5)", rag_query="char word ngrams typos"),
                '''import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

df = pd.read_csv("train.csv")
evaluation = pd.read_csv("predict.csv")
X_tr, X_te, y_tr = df["text"], evaluation["text"], df["label"]
union = FeatureUnion([
    ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
])
clf = LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=42)
clf.fit(union.fit_transform(X_tr), y_tr)
print(json.dumps({"predictions": clf.predict(union.transform(X_te)).tolist()}))''',
            ),
            (
                Hypothesis(title="Soft Voting: LogReg + ComplementNB", rationale="Ансамбль линейной модели и ComplementNB", rag_query="ComplementNB soft voting ensemble"),
                '''import json
import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline

df = pd.read_csv("train.csv")
evaluation = pd.read_csv("predict.csv")
df["text"] = df["text"].str.lower().str.replace("ё", "е", regex=False)
evaluation["text"] = evaluation["text"].str.lower().str.replace("ё", "е", regex=False)
X_tr, X_te, y_tr = df["text"], evaluation["text"], df["label"]
feats = FeatureUnion([
    ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
])
ens = VotingClassifier([
    ("lr", LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=42)),
    ("nb", ComplementNB(alpha=0.3)),
], voting="soft")
pipe = Pipeline([("feats", feats), ("clf", ens)])
pipe.fit(X_tr, y_tr)
print(json.dumps({"predictions": pipe.predict(X_te).tolist()}))''',
            ),
        ]
        return steps[step] if step < len(steps) else None

    # credit_scoring
    steps = [
        (
            Hypothesis(title="Pipeline + Median Imputer + LogReg", rationale="Импутация и масштабирование внутри Pipeline", rag_query="pipeline data leakage imputation"),
            '''import json
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("train.csv")
evaluation = pd.read_csv("predict.csv")
X, y = df.drop(columns=["target"]), df["target"]
X_tr, X_te, y_tr = X, evaluation, y
num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
])
pipe = Pipeline([("prep", prep), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000))])
pipe.fit(X_tr, y_tr)
print(json.dumps({"predictions": pipe.predict_proba(X_te)[:, 1].tolist()}))''',
        ),
        (
            Hypothesis(title="Financial Ratios + LightGBM", rationale="Добавление debt_to_income и LGBMClassifier", rag_query="financial ratio features lightgbm"),
            '''import json
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("train.csv")
evaluation = pd.read_csv("predict.csv")
inc_med = df["income"].median()
for frame in (df, evaluation):
    income = frame["income"].fillna(inc_med).clip(lower=0) + 1.0
    frame["debt_to_income"] = frame["debt"] / income
    frame["loan_to_income"] = frame["loan_amount"] / income
X, y = df.drop(columns=["target"]), df["target"]
X_tr, X_te, y_tr = X, evaluation, y
num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()
prep = ColumnTransformer([
    ("num", SimpleImputer(strategy="median", add_indicator=True), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
])
pipe = Pipeline([("prep", prep), ("clf", LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=30, random_state=42, n_jobs=1, verbose=-1))])
pipe.fit(X_tr, y_tr)
print(json.dumps({"predictions": pipe.predict_proba(X_te)[:, 1].tolist()}))''',
        ),
        (
            Hypothesis(title="Log1p + Soft Voting (LogReg + LGBM)", rationale="Ансамбль линейной и бустинговой моделей", rag_query="soft voting ensemble log1p"),
            '''import json
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("train.csv")
evaluation = pd.read_csv("predict.csv")
inc_med = df["income"].median()
for frame in (df, evaluation):
    frame["debt_to_income"] = frame["debt"] / (frame["income"].fillna(inc_med).clip(lower=0) + 1.0)
    for c in ["income", "debt", "loan_amount"]:
        frame[f"log_{c}"] = np.log1p(frame[c].clip(lower=0))
X, y = df.drop(columns=["target"]), df["target"]
X_tr, X_te, y_tr = X, evaluation, y
num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
])
ens = VotingClassifier([
    ("lr", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000)),
    ("lgbm", LGBMClassifier(n_estimators=180, learning_rate=0.04, num_leaves=15, min_child_samples=35, random_state=42, n_jobs=1, verbose=-1)),
], voting="soft")
pipe = Pipeline([("prep", prep), ("clf", ens)])
pipe.fit(X_tr, y_tr)
print(json.dumps({"predictions": pipe.predict_proba(X_te)[:, 1].tolist()}))''',
        ),
    ]
    return steps[step] if step < len(steps) else None
