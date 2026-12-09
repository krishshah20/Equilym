# SMS Spam Detection

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.166-green)
![Tests](https://img.shields.io/badge/tests-34%20passed-brightgreen)

A machine learning model that reads an SMS message and tells you whether it is **spam** or **ham** (a normal message).
It uses TF-IDF text features with a Multinomial Naive Bayes classifier, trained on the UCI SMS Spam Collection.

You can use it in three ways: a **web page**, the **command line**, or a **REST API**.

---

## Results at a glance

Measured on a held-out test set of 1,035 messages that the model never saw during training.

| Accuracy | Spam precision | Spam recall | Spam F1 |
|:---:|:---:|:---:|:---:|
| **98.45%** | **98.32%** | **89.31%** | **0.936** |

Only **2** of 904 normal messages were wrongly blocked, and **117** of 131 spam messages were caught.

---

## Quick start

Requires **Python 3.10 or later**. No GPU needed. The commands below are for Windows PowerShell.

**1. Download the project**
```
git clone https://github.com/krishshah20/Equilym.git
cd Equilym
```

**2. Create and activate a virtual environment**
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**3. Install the dependencies**
```
pip install -r requirements.txt
```

**4. Check that everything works**
```
pytest -v
```

**5. Check a message**
```
python predict.py "Congratulations! You have won a free prize. Call now"
```

**6. Open the web page**
```
uvicorn app:app --reload
```
Then open **http://127.0.0.1:8000** in your browser. Press `Ctrl+C` in the terminal to stop.

**7. Retrain the model (optional)**
```
jupyter nbconvert --to notebook --execute --inplace training.ipynb
```

> **Linux / macOS:** use `python3` instead of `python`, and activate with `source .venv/bin/activate`.
>
> **Windows error "running scripts is disabled":** run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` once in that terminal, then activate again.

---

## Usage

### Web page

Run `uvicorn app:app --reload` and open http://127.0.0.1:8000.
Type or paste a message and click **Check message**. The page shows:

- a large **SPAM** (red) or **HAM** (green) result
- the spam probability, with a bar
- the words in the message that pushed it towards spam

### Command line

```
python predict.py "Are we still meeting for lunch today?"
python predict.py --file example_input.txt
```

Output:
```
{
  "label": "ham",
  "spam_probability": 0.0006,
  "ham_probability": 0.9994
}
```

An empty message, a missing file or no input prints a clear error and exits with code 1.

### REST API

With the server running, send a POST request to `/predict`:

```
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body '{"message": "You have won a free prize. Call now"}'
```

| Request | Response |
|---|---|
| `{"message": "some text"}` | `200` with label and probabilities |
| `{"message": "   "}` (empty) | `400` Input message is empty |
| `{"message": 123}` (wrong type) | `422` validation error |

Interactive API docs: **http://127.0.0.1:8000/docs**

---

## Project structure

```
Equilym/
├── training.ipynb        Full workflow: data exploration, training, evaluation, saves the model
├── predict.py            Command-line prediction for one SMS
├── app.py                Web page (/) and REST API (/predict)
├── test_predict.py       34 automated tests (pytest)
├── model.joblib          Trained pipeline (TF-IDF + Naive Bayes)
├── SMSSpamCollection     Dataset (UCI SMS Spam Collection)
├── example_input.txt     Example SMS for predict.py
├── requirements.txt      Python dependencies with exact versions
├── cv_results.csv        Cross-validation results for all models
├── test_metrics.json     Final test-set metrics
└── *.png                 Figures (class balance, message length, CV comparison, confusion matrix)
```

---

## How it works

```
SMS text  ->  TF-IDF (words and word pairs)  ->  Naive Bayes  ->  spam probability  ->  SPAM if >= 0.5, else HAM
```

The TF-IDF step and the classifier are saved together as one scikit-learn `Pipeline` in `model.joblib`, so raw text goes in and a prediction comes out.

---

## Methodology

| Step | Decision |
|---|---|
| **Data** | 5,574 labelled messages (4,827 ham, 747 spam). Labels checked to be exactly `ham` / `spam`; spam = 1. |
| **Empty messages** | None found. Empty input is rejected at prediction time. |
| **Duplicates** | 403 exact duplicate texts, none with conflicting labels. The first copy is kept and the rest are removed **before** splitting, so the same message cannot be in both train and test. 5,171 messages remain. |
| **Split** | 80% train / 20% test, stratified, `random_state=42` (4,136 / 1,035). The test set is used once, at the end. |
| **Features** | `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` inside a `Pipeline`, so the vocabulary and IDF are learned from training data only. |
| **Validation** | 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on the training set. The whole pipeline is refit in each fold. |
| **Model selection** | Highest mean spam F1. If models are within 0.01 F1, the one with higher spam precision wins, because blocking a real message is worse than missing one spam. |
| **Threshold** | 0.5, checked with out-of-fold probabilities on the training set. |

---

## Model comparison (5-fold cross-validation)

| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|:---:|:---:|:---:|:---:|
| Dummy (always "ham") | 0.874 | 0.000 | 0.000 | 0.000 |
| Naive Bayes (alpha=1.0) | 0.931 | 1.000 | 0.452 | 0.622 |
| **Naive Bayes (alpha=0.1)** - selected | **0.984** | **0.994** | **0.879** | **0.933** |
| Logistic Regression | 0.951 | 0.997 | 0.617 | 0.762 |
| Logistic Regression (balanced) | 0.984 | 0.930 | 0.941 | 0.935 |

![Cross-validation comparison](cv_comparison.png)

- The dummy model reaches 87% accuracy while catching zero spam, which is why accuracy alone is not used.
- Naive Bayes (alpha=0.1) and balanced Logistic Regression have almost the same F1. Naive Bayes is chosen because it blocks far fewer real messages (precision 0.994 vs 0.930).

---

## Test results

| | Predicted ham | Predicted spam |
|---|:---:|:---:|
| **Actual ham** | 902 | 2 |
| **Actual spam** | 14 | 117 |

![Confusion matrix](confusion_matrix.png)

The test scores are close to the cross-validation scores, so the model is not overfitting.

### Error analysis

- **Real messages blocked (2):** "Nokia phone is lovly.." contains *nokia*, one of the strongest spam words in this dataset because many spam messages advertise Nokia phones. "Dont you have message offer" scored 0.502, right on the threshold, because of *offer* and *message*.
- **Spam that got through (14):** mostly spam written like normal chat (dating messages, a joke, a quiz, an event notice) without typical spam words such as *claim*, *prize* or *won*.

The web page shows which words pushed each message towards spam, which makes these cases easy to explain.

---

## Limitations

- Bag-of-words features do not understand meaning, so spam written in a casual, personal style can get through.
- The dataset is from around 2011 (UK and Singapore English). Modern spam, such as fake delivery links, other languages or emoji, is not represented.
- Only exact duplicates are removed. Near-duplicates (the same template with a different number) can still make scores slightly optimistic.
- Words never seen during training are ignored.
- The test set has only 131 spam messages, so each missed spam changes recall by about 0.8 percentage points.

---

## Why TF-IDF must be fitted after the train/test split

TF-IDF learns a vocabulary and an IDF weight for every word from the data it is fitted on. If it is fitted on all messages before splitting, words that only appear in test messages enter the vocabulary, and the IDF weights are calculated using the test messages too. The test set is then represented by a transformer that has already seen it, so the evaluation no longer simulates genuinely new messages. No labels leak, but information about the test inputs does, which gives an optimistic score that will not hold in real use. Keeping `TfidfVectorizer` inside the `Pipeline` and fitting it only on training data prevents this, and a test (`test_tfidf_learned_from_training_data_only`) checks it.

---

## Dataset

**SMS Spam Collection**, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

Tiago A. Almeida and José María Gómez Hidalgo. Licensed under CC BY 4.0.
*Contributions to the Study of SMS Spam Filtering: New Collection and Results.* ACM DocEng 2011.

## Author

**Krish Shah** ([krishshah20](https://github.com/krishshah20))
