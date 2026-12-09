"""FastAPI app for the spam classifier.

Run:
    uvicorn app:app --reload

Then open:
    http://127.0.0.1:8000        simple web page (type a message, click Check)
    http://127.0.0.1:8000/docs   API docs for POST /predict (JSON)
"""

import html

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, StrictStr

from predict import load_model, predict_sms

app = FastAPI(title="SMS Spam Detector")


# ---------- JSON API ----------

class SMSRequest(BaseModel):
    message: StrictStr  # numbers, lists, null etc. are rejected with 422


@app.post("/predict")
def predict(request: SMSRequest):
    try:
        return predict_sms(request.message)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ---------- web page ----------

def spam_words(text, n=5):
    """Words/phrases in the message that push it most towards spam."""
    model = load_model()
    vectorizer = model.steps[0][1]  # word TF-IDF, or word + char FeatureUnion
    clf = model.named_steps["clf"]
    weights = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    features = vectorizer.get_feature_names_out()

    # with word + char features, only show the word features (easier to read)
    has_word_prefix = any(f.startswith("word__") for f in features)

    present = vectorizer.transform([text]).nonzero()[1]
    spammy = [i for i in present if weights[i] > 0]
    if has_word_prefix:
        spammy = [i for i in spammy if features[i].startswith("word__")]
    spammy.sort(key=lambda i: weights[i], reverse=True)
    return [features[i].replace("word__", "") for i in spammy[:n]]


PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>SMS Spam Detector</title>
<style>
  body {{ font-family: Arial, sans-serif; background: #f4f6f8; margin: 0; }}
  .box {{ max-width: 640px; margin: 40px auto; background: white; padding: 28px;
          border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
  h1 {{ margin-top: 0; font-size: 26px; }}
  p.sub {{ color: #666; margin-top: -8px; }}
  textarea {{ width: 100%; height: 110px; font-size: 16px; padding: 10px;
              box-sizing: border-box; border: 1px solid #ccc; border-radius: 6px; }}
  button {{ margin-top: 12px; padding: 10px 22px; font-size: 16px; border: none;
            border-radius: 6px; background: #1f6feb; color: white; cursor: pointer; }}
  .result {{ margin-top: 24px; padding: 18px; border-radius: 8px; }}
  .spam {{ background: #fdecea; border: 1px solid #e5534b; }}
  .ham {{ background: #e9f7ef; border: 1px solid #2da44e; }}
  .label {{ font-size: 34px; font-weight: bold; }}
  .spam .label {{ color: #c62828; }}
  .ham .label {{ color: #1b7f3b; }}
  .bar {{ height: 14px; background: #ddd; border-radius: 7px; margin: 10px 0; overflow: hidden; }}
  .fill {{ height: 100%; background: #e5534b; }}
  .note {{ margin-top: 20px; color: #b26b00; }}
  .footer {{ margin-top: 24px; font-size: 13px; color: #888; }}
</style>
</head>
<body>
<div class="box">
  <h1>SMS Spam Detector</h1>
  <p class="sub">Type or paste an SMS message and click Check.</p>
  <form method="get" action="/">
    <textarea name="message" placeholder="e.g. Congratulations! You have won a free prize. Call now">{message}</textarea>
    <button type="submit">Check message</button>
  </form>
  {result}
  <div class="footer">Word + character TF-IDF with Naive Bayes. JSON API docs: <a href="/docs">/docs</a></div>
</div>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home(message: str = None):
    result = ""
    if message is not None:
        if message.strip() == "":
            result = '<div class="note">Please type a message first.</div>'
        else:
            pred = predict_sms(message)
            spam_pct = pred["spam_probability"] * 100
            words = spam_words(message)
            words_text = ", ".join(html.escape(w) for w in words) if words else "none"
            result = (
                f'<div class="result {pred["label"]}">'
                f'<div class="label">{pred["label"].upper()}</div>'
                f'<div>Spam probability: <b>{spam_pct:.1f}%</b></div>'
                f'<div class="bar"><div class="fill" style="width: {spam_pct:.1f}%"></div></div>'
                f'<div>Words that pushed it towards spam: {words_text}</div>'
                f'</div>'
            )
    return PAGE.format(message=html.escape(message or ""), result=result)
