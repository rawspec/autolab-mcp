import json

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

train = pd.read_csv("train.csv")
evaluation = pd.read_csv("predict.csv")
preprocessing = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median"), make_column_selector(dtype_include="number")),
    ("categorical", OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
])
model = make_pipeline(preprocessing, DecisionTreeClassifier(max_depth=3, random_state=42))
model.fit(train.drop(columns=["target"]), train["target"])
print(json.dumps({"predictions": model.predict_proba(evaluation)[:, 1].tolist()}))
