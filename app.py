"""Optional FastAPI endpoint for the spam classifier.

Run:
    uvicorn app:app --reload
Then POST to http://127.0.0.1:8000/predict with JSON {"message": "your sms text"}
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StrictStr

from predict import predict_sms

app = FastAPI(title="SMS Spam Detector")


class SMSRequest(BaseModel):
    message: StrictStr  # numbers, lists, null etc. are rejected with 422


@app.get("/")
def home():
    return {"status": "ok", "usage": "POST /predict with {\"message\": \"...\"}"}


@app.post("/predict")
def predict(request: SMSRequest):
    try:
        return predict_sms(request.message)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
