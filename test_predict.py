"""Tests for the data, the saved model, predict.py and the FastAPI app.

Run with:  pytest -v
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from app import app
from predict import predict_sms

HERE = Path(__file__).resolve().parent


# ---------- data and split ----------

@pytest.fixture(scope="module")
def data():
    df = pd.read_csv(HERE / "SMSSpamCollection", sep="\t", header=None, names=["label", "message"],
                     quoting=csv.QUOTE_NONE, encoding="utf-8")
    return df


@pytest.fixture(scope="module")
def split(data):
    df = data.drop_duplicates(subset="message", keep="first")
    y = df["label"].map({"ham": 0, "spam": 1})
    return train_test_split(df["message"], y, test_size=0.2, stratify=y, random_state=42)


def test_dataset_loads_all_rows(data):
    assert data.shape == (5574, 2)
    assert set(data["label"]) == {"ham", "spam"}
    assert (data["label"] == "spam").sum() == 747


def test_no_empty_messages(data):
    assert data["message"].isna().sum() == 0
    assert (data["message"].str.strip() == "").sum() == 0


def test_no_message_in_both_train_and_test(split):
    X_train, X_test, y_train, y_test = split
    assert len(X_train) == 4136 and len(X_test) == 1035
    assert len(set(X_train) & set(X_test)) == 0


def test_split_is_stratified(split):
    X_train, X_test, y_train, y_test = split
    assert abs(y_train.mean() - y_test.mean()) < 0.01


# ---------- saved model ----------

@pytest.fixture(scope="module")
def model():
    return joblib.load(HERE / "model.joblib")


def test_model_is_full_pipeline(model):
    # v2: word TF-IDF + character TF-IDF joined, then Naive Bayes
    assert isinstance(model, Pipeline)
    features = model.named_steps["features"]
    assert isinstance(features, FeatureUnion)
    parts = dict(features.transformer_list)
    assert isinstance(parts["word"], TfidfVectorizer) and parts["word"].analyzer == "word"
    assert isinstance(parts["char"], TfidfVectorizer) and parts["char"].analyzer == "char_wb"
    assert list(model.classes_) == [0, 1]


def test_tfidf_learned_from_training_data_only(model, split):
    # if the vectorizers had seen test messages their vocabularies would be different
    X_train, X_test, y_train, y_test = split
    train_only = dict(clone(model.named_steps["features"]).fit(X_train).transformer_list)
    saved = dict(model.named_steps["features"].transformer_list)
    assert train_only["word"].vocabulary_ == saved["word"].vocabulary_
    assert train_only["char"].vocabulary_ == saved["char"].vocabulary_


def test_saved_metrics_are_reproducible(model, split):
    X_train, X_test, y_train, y_test = split
    pred = model.predict(X_test)
    saved = json.loads((HERE / "test_metrics.json").read_text())
    assert round(precision_score(y_test, pred), 4) == saved["spam_precision"]
    assert round(recall_score(y_test, pred), 4) == saved["spam_recall"]
    assert round(f1_score(y_test, pred), 4) == saved["spam_f1"]


# ---------- predict_sms ----------

def test_obvious_spam():
    result = predict_sms("WINNER!! You have won a 1000 cash prize. Call now to claim your reward.")
    assert result["label"] == "spam"


def test_obvious_ham():
    result = predict_sms("Hey, are we still meeting for lunch at 1pm today?")
    assert result["label"] == "ham"


@pytest.mark.parametrize("text", [
    "WINN3R!! You have w0n a guaranteed ca$h prize. Call n0w to claim",
    "You have w0n a gu@ranteed c@sh pr1ze! Call now to cl@im your reward",
    "URG3NT! Your mobile number has won a 2000 pr1ze. C@ll now to claim",
])
def test_disguised_spam_detected(text):
    # robustness: character n-grams still recognise words like "pr1ze" and "c@sh"
    assert predict_sms(text)["label"] == "spam"


@pytest.mark.parametrize("text", ["gr8 c u l8r at the canteen", "ok gr8, see u 2moro at 10"])
def test_normal_slang_not_blocked(text):
    assert predict_sms(text)["label"] == "ham"


def test_probabilities_are_valid():
    result = predict_sms("Free entry to win tickets, text WIN now")
    assert 0 <= result["spam_probability"] <= 1
    assert 0 <= result["ham_probability"] <= 1
    assert abs(result["spam_probability"] + result["ham_probability"] - 1) < 0.001
    assert set(result) == {"label", "spam_probability", "ham_probability"}


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_input_raises(text):
    with pytest.raises(ValueError):
        predict_sms(text)


@pytest.mark.parametrize("bad", [None, 123, 4.5, ["hello"], b"hello", {"message": "hi"}])
def test_wrong_type_raises(bad):
    with pytest.raises(TypeError):
        predict_sms(bad)


# ---------- command line ----------

def run_cli(*args):
    return subprocess.run([sys.executable, str(HERE / "predict.py"), *args],
                          capture_output=True, text=True, cwd=HERE)


def test_cli_with_example_file():
    out = run_cli("--file", "example_input.txt")
    assert out.returncode == 0
    assert json.loads(out.stdout)["label"] == "spam"


def test_cli_with_text():
    out = run_cli("See you at home tonight, bring the charger")
    assert out.returncode == 0
    assert json.loads(out.stdout)["label"] == "ham"


def test_cli_empty_text_fails_cleanly():
    out = run_cli("")
    assert out.returncode == 1
    assert "empty" in out.stderr


def test_cli_missing_file_fails_cleanly():
    out = run_cli("--file", "does_not_exist.txt")
    assert out.returncode == 1
    assert "Error" in out.stderr


# ---------- FastAPI ----------

client = TestClient(app)


def test_api_predict():
    r = client.post("/predict", json={"message": "Congratulations, you won a free prize! Call now"})
    assert r.status_code == 200
    assert r.json()["label"] == "spam"


def test_api_empty_message():
    r = client.post("/predict", json={"message": "  "})
    assert r.status_code == 400


@pytest.mark.parametrize("payload", [{"message": 123}, {"message": None}, {"text": "hi"}, {}])
def test_api_wrong_input(payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 422


# ---------- web page ----------

def test_web_page_loads():
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "<form" in r.text and 'name="message"' in r.text


def test_web_page_shows_spam():
    r = client.get("/", params={"message": "WINNER!! You have won a 1000 cash prize. Call now to claim"})
    assert r.status_code == 200
    assert ">SPAM<" in r.text
    assert "prize" in r.text  # listed as a spam word


def test_web_page_shows_ham():
    r = client.get("/", params={"message": "Are we still meeting for lunch today?"})
    assert r.status_code == 200
    assert ">HAM<" in r.text


def test_web_page_empty_message():
    r = client.get("/", params={"message": "   "})
    assert r.status_code == 200
    assert "Please type a message" in r.text


def test_web_page_escapes_html():
    r = client.get("/", params={"message": "<script>alert(1)</script> free prize"})
    assert r.status_code == 200
    assert "<script>" not in r.text
    assert "&lt;script&gt;" in r.text
