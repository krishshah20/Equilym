# SMS Spam Detection (Set D)

A text classifier that labels an SMS message as **spam** or **ham** (normal message).
Raw text is turned into TF-IDF features and classified with Multinomial Naive Bayes. The full pipeline is saved with joblib and used by `predict.py` and an optional FastAPI endpoint.

## Files

| File | What it is |
|---|---|
| `training.ipynb` | Full workflow: data exploration, duplicate policy, split, cross-validation, test evaluation, error analysis, saving the model |
| `predict.py` | Command-line prediction for one SMS message |
| `app.py` | Optional FastAPI `/predict` endpoint (bonus task) |
| `test_predict.py` | pytest tests for the data, split, saved model, `predict.py` and the API |
| `model.joblib` | Saved pipeline (TF-IDF + Naive Bayes) |
| `SMSSpamCollection` | Dataset (UCI SMS Spam Collection) |
| `example_input.txt` | Example SMS to try with `predict.py` |
| `cv_results.csv` | Cross-validation results for all models |
| `test_metrics.json` | Final test-set metrics |
| `class_balance.png`, `message_length.png`, `cv_comparison.png`, `confusion_matrix.png` | Figures |

## System requirements

- Python 3.10 or later (developed and tested on Python 3.11.4, Windows 11)
- No GPU needed; training takes under a minute on a normal laptop CPU

## Setup

```
git clone https://github.com/krishshah20/Equilym.git
cd Equilym
python -m venv .venv
```

Activate the environment:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- Linux / macOS: `source .venv/bin/activate`

Install the dependencies:

```
pip install -r requirements.txt
```

## Run training

Runs the whole notebook top to bottom and regenerates `model.joblib`, the figures and the metrics files:

```
jupyter nbconvert --to notebook --execute --inplace training.ipynb
```

Or open it interactively with `jupyter notebook training.ipynb` and run all cells.

## Make a prediction

```
python predict.py "Congratulations! You have won a free prize. Call now to claim"
python predict.py --file example_input.txt
```

Example output:

```
{
  "label": "spam",
  "spam_probability": 1.0,
  "ham_probability": 0.0
}
```

An empty message, a missing file or no input prints an error and exits with code 1. When `predict_sms()` is called from Python, a non-string input raises `TypeError` and an empty string raises `ValueError`.

## Optional API (bonus)

```
uvicorn app:app --reload
```

Then send `POST http://127.0.0.1:8000/predict` with body `{"message": "your sms text"}`. Interactive docs are at `http://127.0.0.1:8000/docs`. An empty message returns 400; a wrong type (number, null, missing field) returns 422.

## Run tests

```
pytest -v
```

29 tests check: the dataset loads all 5,574 rows; no message is in both train and test; the split is stratified; the saved TF-IDF vocabulary matches one fitted on training data only (no leakage); the saved metrics reproduce; spam/ham predictions; empty and wrong-type input handling; the command line; and the API.

## Dataset

- **SMS Spam Collection**, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- 5,574 English SMS messages, tab-separated `label<TAB>message`, labels `ham` / `spam`
- Authors: Tiago A. Almeida and José María Gómez Hidalgo. Licensed CC BY 4.0. Reference: Almeida, T.A., Gómez Hidalgo, J.M., Yamakami, A. *Contributions to the Study of SMS Spam Filtering: New Collection and Results.* ACM DocEng 2011.

## Decisions

1. **Loading.** The file is read with `quoting=csv.QUOTE_NONE` so that quote characters inside messages do not merge lines; all 5,574 rows load. Labels are checked to be exactly `ham` / `spam` and mapped to 0 / 1 (spam = positive class).
2. **Empty messages.** None found. Empty input is rejected at prediction time.
3. **Duplicates.** 403 exact duplicate texts (309 ham, 94 spam), none with conflicting labels. Only the first copy is kept, **before** splitting, so no identical message can be in both train and test. 5,171 messages remain (4,518 ham, 653 spam).
4. **Split.** 80/20 stratified, `random_state=42`: 4,136 train, 1,035 test. The test set is used once, for the final evaluation only.
5. **Features.** `TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)` inside a `Pipeline`, so the vocabulary and IDF are learned only from the data passed to `fit` (training folds during CV, the training set for the final model).
6. **Validation.** 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on the training set; the whole pipeline is refit in every fold.
7. **Model selection rule.** Best mean CV spam F1; if models are within 0.01 F1, choose the higher spam precision, because blocking a real message is worse than letting one spam through.
8. **Threshold.** 0.5, checked with out-of-fold probabilities on the training set (see notebook).

## Cross-validation results (training set, 5 folds, mean)

| Model | Accuracy | Spam precision | Spam recall | Spam F1 (± std) | ROC AUC |
|---|---|---|---|---|---|
| Dummy (most frequent) | 0.874 | 0.000 | 0.000 | 0.000 | 0.500 |
| Naive Bayes (alpha=1.0) | 0.931 | 1.000 | 0.452 | 0.622 ± 0.039 | 0.971 |
| **Naive Bayes (alpha=0.1)** | **0.984** | **0.994** | **0.879** | **0.933 ± 0.017** | **0.988** |
| Logistic Regression | 0.951 | 0.997 | 0.617 | 0.762 ± 0.019 | 0.991 |
| Logistic Regression (balanced) | 0.984 | 0.930 | 0.941 | 0.935 ± 0.016 | 0.991 |

- The dummy model shows that 87% accuracy is possible with zero spam caught, so accuracy is not used for selection.
- Default Naive Bayes and plain Logistic Regression are very precise but miss most of the minority spam class.
- Naive Bayes (alpha=0.1) and balanced Logistic Regression have almost the same F1. Naive Bayes is selected because its spam precision is much higher (0.994 vs 0.930): it blocks far fewer real messages.

## Final test results (held-out 1,035 messages)

| Metric | Value |
|---|---|
| Accuracy | 0.9845 |
| Spam precision | 0.9832 |
| Spam recall | 0.8931 |
| Spam F1 | 0.9360 |

Confusion matrix (rows = actual, columns = predicted):

| | Predicted ham | Predicted spam |
|---|---|---|
| **Actual ham** | 902 | 2 (false positives) |
| **Actual spam** | 14 (false negatives) | 117 |

Test results are close to the CV estimate, so there is no sign of overfitting.

**Error analysis (details in the notebook):**

- **False positives (real messages blocked, 2):** "Nokia phone is lovly.." contains "nokia", one of the strongest spam words in this data (many spam messages advertise Nokia phones). "Dont you have message offer" contains "offer" and "message" and scored 0.502, right on the threshold.
- **False negatives (spam allowed, 14):** mostly spam written like normal chat (dating / adult messages, a joke "news" message, a quiz, an event ticket notice) without typical spam words such as "claim", "prize", "won", "150p".

## Known limitations

- Bag-of-words features: the model does not understand meaning or word order beyond word pairs, so spam written in a casual, personal style gets through.
- The dataset is from around 2011, mostly UK and Singapore English. Modern spam (links to fake delivery or bank sites, other languages, emoji) is not represented, so real-world performance will be lower.
- Only exact duplicates are removed. Near-duplicates (the same template with a different number) can still appear in both train and test and make the scores a little optimistic.
- Words never seen in training are ignored at prediction time.
- With only 131 spam messages in the test set, each missed spam changes recall by about 0.8 percentage points, so small differences between models are not meaningful.
- The 0.5 threshold is a business choice; a different cost of false positives vs false negatives would need a different threshold.

## Special reasoning question

**Why can fitting TF-IDF before the train/test split inflate test performance even if the model never sees test labels?**

TF-IDF is itself fitted on data: it learns the vocabulary and the IDF weight of every term from the document frequencies it sees. If it is fitted on all messages before splitting, test-only words (new phone numbers, short codes, brand names) enter the vocabulary, and the IDF of shared words is calculated using the test documents too. Any count-based cut-off (`min_df`, `max_df`, `max_features`) would also be chosen with test data. The test messages are then represented by a transformer that has already seen them, so the evaluation no longer simulates genuinely new SMS messages, where unseen words are simply dropped. No labels leak, but information about the test inputs does (unsupervised leakage), which gives an optimistic score that will not hold in production. Keeping `TfidfVectorizer` inside the `Pipeline` and fitting it only on training data prevents this; `test_tfidf_learned_from_training_data_only` checks it.

## AI assistance disclosure

This solution was built with the help of an AI coding assistant (Claude Code by Anthropic), used to write and review code, tests and documentation. All design decisions (duplicate policy, model selection rule, threshold) were reviewed, and the results were produced by running the code in this repository.
