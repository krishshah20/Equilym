# SMS Spam Detection

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.166-green)
![Tests](https://img.shields.io/badge/tests-39%20passed-brightgreen)

A machine learning model that reads an SMS message and tells you whether it is **spam** or **ham** (a normal message).
It combines word and character TF-IDF features with a Multinomial Naive Bayes classifier, trained on the UCI SMS Spam Collection.

You can use it in three ways: a **web page**, the **command line**, or a **REST API**.

**What makes this project different:** besides the standard evaluation, the model is **stress-tested** against disguised spam ("pr1ze", "c@ll n0w") and modern Indian scam messages (KYC, UPI, parcel, job offers). The test found a real weakness, an improved model (v2) fixed it, and the remaining limits are measured honestly. See [Robustness stress test](#robustness-stress-test).

---

## Results at a glance

Measured on a held-out test set of 1,035 messages that the model never saw during training.

| Accuracy | Spam precision | Spam recall | Spam F1 | Disguised spam caught |
|:---:|:---:|:---:|:---:|:---:|
| **99.03%** | **98.40%** | **93.89%** | **0.961** | **93%** (baseline: 80%) |

Only **2** of 904 normal messages were wrongly blocked, and **123** of 131 spam messages were caught.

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
  "spam_probability": 0.0,
  "ham_probability": 1.0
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
├── test_predict.py       39 automated tests (pytest)
├── model.joblib          Trained pipeline (word + char TF-IDF + Naive Bayes)
├── SMSSpamCollection     Dataset (UCI SMS Spam Collection)
├── example_input.txt     Example SMS for predict.py
├── requirements.txt      Python dependencies with exact versions
├── cv_results.csv        Cross-validation results for all models
├── test_metrics.json     Final test-set metrics and stress-test results
└── *.png                 Figures (class balance, message length, CV comparison, confusion matrix, stress test)
```

---

## How it works

```
                 +-> word TF-IDF (words and word pairs)       -+
SMS text  -------+                                              +->  Naive Bayes  ->  spam probability  ->  SPAM if >= 0.5, else HAM
                 +-> character TF-IDF (2-5 letter pieces)     -+
```

Word features capture phrases like "call now" or "claim your". Character pieces still match when a spammer writes "pr1ze" instead of "prize".
Both vectorizers and the classifier are saved together as one scikit-learn `Pipeline` in `model.joblib`, so raw text goes in and a prediction comes out.

---

## Methodology

| Step | Decision |
|---|---|
| **Data** | 5,574 labelled messages (4,827 ham, 747 spam). Labels checked to be exactly `ham` / `spam`; spam = 1. |
| **Empty messages** | None found. Empty input is rejected at prediction time. |
| **Duplicates** | 403 exact duplicate texts, none with conflicting labels. The first copy is kept and the rest are removed **before** splitting, so the same message cannot be in both train and test. 5,171 messages remain. |
| **Split** | 80% train / 20% test, stratified, `random_state=42` (4,136 / 1,035). The test set is used once, at the end. |
| **Features** | Baseline (v1): word `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)`. Final (v2): the same word TF-IDF plus a character `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))`, joined with `FeatureUnion`. Everything is inside a `Pipeline`, so vocabularies and IDF are learned from training data only. |
| **Validation** | 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on the training set. The whole pipeline is refit in each fold. |
| **Model selection** | Highest mean spam F1. If models are within 0.01 F1, the one with higher spam precision wins, because blocking a real message is worse than missing one spam. v2 replaced v1 only because cross-validation on training data showed it was better on both normal and disguised messages. |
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
- Naive Bayes (alpha=0.1) and balanced Logistic Regression have almost the same F1. Naive Bayes is chosen because it blocks far fewer real messages (precision 0.994 vs 0.930). This is the **v1 baseline**, improved below.

---

## Robustness stress test

A 98% test score only shows how the model does on messages like its 2011 training data. Real spammers **disguise words** to get past filters, and **scams change over time**. Both were tested.

**1. Disguised spam.** A reproducible `obfuscate()` function rewrites random words the way spammers do:

```
Original:  URGENT! Your Mobile number has been awarded with a £2000 prize GUARANTEED. Call [NUMBER] from land line. Claim 3030.
Disguised: URGENT! Y0ur Mobile numb3r ha$ be en awarde d w17h a £2000 prize GUA.RANTEED. Call [NUMBER] from lan*d line . Claim 3030.
```

**2. Modern scam messages.** 10 synthetic scam SMS written in the style common in India today (KYC expiry, electricity disconnection, parcel on hold, part-time job, pre-approved loan, UPI cashback, PAN–Aadhaar, crypto, payment failed, "Hi mom, new number"), plus 8 normal modern messages (OTP, bank alert, college chat). They use placeholder numbers and links and were used **only for reporting, never for choosing the model**.

**The fix (v2):** add character n-gram features, so "pr1ze" still shares pieces with "prize". Only the features changed; the classifier is the same. v2 was chosen by 5-fold cross-validation on **training data only**: normal F1 0.933 → 0.951 and disguised-spam recall 0.81 → 0.91.

**Results on the held-out test set:**

| | v1: word TF-IDF | **v2: word + char TF-IDF** |
|---|:---:|:---:|
| Spam F1 (normal messages) | 0.936 | **0.961** |
| Spam missed | 14 | **8** |
| Real messages blocked | 2 | **2** |
| Disguised spam caught | 80% | **93%** |
| Disguised real messages blocked | 0.6% | **0.3%** |
| Modern scams caught | 2 / 10 | **3 / 10** |
| Modern real messages blocked | 0 / 8 | **0 / 8** |

![Stress test](stress_test.png)

**What this shows**

- **The weakness was real and is now fixed.** One changed letter used to hide a spam word. v2 catches 93% of disguised spam and is also better on normal messages, with no extra real messages blocked. Slang like "gr8 c u l8r" stays ham.
- **Heavy disguise still beats it.** When every word is changed ("WINN3R!! Y0u h@ve w0n a gu@r@n733d c@sh pr1ze") v2 gives only about 33% spam. The next step would be mapping leetspeak back to letters, or training on disguised examples.
- **The biggest risk is data drift.** Both models miss most modern scams, because words like KYC, UPI, Aadhaar or part-time job barely exist in 2011 SMS data. No feature trick fixes this; the model needs fresh labelled data before real use today.

---

## Test results (final model v2)

| | Predicted ham | Predicted spam |
|---|:---:|:---:|
| **Actual ham** | 902 | 2 |
| **Actual spam** | 8 | 123 |

![Confusion matrix](confusion_matrix.png)

### Error analysis

- **Real messages blocked (2):** "Nokia phone is lovly.." and "Unlimited texts. Limited minutes." Both read like the phone and phone-plan adverts that fill the spam class: *nokia* is one of the strongest spam words in this dataset.
- **Spam that got through (8):** spam written like normal chat or an ordinary notice (dating messages, a joke "news" message, a quiz, a ticket notice, a missed-call alert) without typical spam words such as *claim*, *prize* or *won*.

The web page shows which words pushed each message towards spam, which makes these cases easy to explain.

---

## Limitations

- **Data drift:** the dataset is from around 2011 (UK and Singapore English). The stress test shows that modern scams (KYC, UPI, delivery links) are mostly missed. Fresh labelled data is needed before real-world use.
- **Heavy disguise:** messages where every word is disguised can still get through.
- Bag-of-words features do not understand meaning, so spam written in a casual, personal style can get through.
- Only exact duplicates are removed. Near-duplicates (the same template with a different number) can still make scores slightly optimistic.
- The test set has only 131 spam messages, so each missed spam changes recall by about 0.8 percentage points. The modern scam set has only 18 messages and is a sanity check, not a benchmark.

---

## Why TF-IDF must be fitted after the train/test split

TF-IDF learns a vocabulary and an IDF weight for every word from the data it is fitted on. If it is fitted on all messages before splitting, words that only appear in test messages enter the vocabulary, and the IDF weights are calculated using the test messages too. The test set is then represented by a transformer that has already seen it, so the evaluation no longer simulates genuinely new messages. No labels leak, but information about the test inputs does, which gives an optimistic score that will not hold in real use. Keeping both `TfidfVectorizer`s inside the `Pipeline` and fitting them only on training data prevents this, and a test (`test_tfidf_learned_from_training_data_only`) checks it.

---

## Dataset

**SMS Spam Collection**, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

Tiago A. Almeida and José María Gómez Hidalgo. Licensed under CC BY 4.0.
*Contributions to the Study of SMS Spam Filtering: New Collection and Results.* ACM DocEng 2011.

## Author

**Krish Shah** ([krishshah20](https://github.com/krishshah20))

## AI Assistance

This solution was written with help from an AI assistant. All code was run, checked and understood by me.
