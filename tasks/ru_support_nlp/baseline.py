import json

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

train = pd.read_csv("train.csv")
evaluation = pd.read_csv("predict.csv")
model = make_pipeline(
    TfidfVectorizer(max_features=100),
    LogisticRegression(max_iter=1000, random_state=42),
)
model.fit(train["text"], train["label"])
print(json.dumps({"predictions": model.predict(evaluation["text"]).tolist()}))
