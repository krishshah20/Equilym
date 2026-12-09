"""Predict whether one SMS message is spam or ham.

Usage:
    python predict.py "Congratulations! You have won a free prize. Call now"
    python predict.py --file example_input.txt
"""

import argparse
import json
import sys
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
THRESHOLD = 0.5  # same threshold used in training.ipynb

_model = None


def load_model(path=MODEL_PATH):
    global _model
    if _model is None:
        if not Path(path).exists():
            raise FileNotFoundError(f"Model file not found: {path}. Run training.ipynb first.")
        _model = joblib.load(path)
    return _model


def predict_sms(text):
    """Return a dict with the label and the class probabilities for one SMS."""
    if not isinstance(text, str):
        raise TypeError(f"Input must be a string, got {type(text).__name__}")
    if text.strip() == "":
        raise ValueError("Input message is empty")

    model = load_model()
    proba = model.predict_proba([text])[0]
    classes = list(model.classes_)  # [0, 1] -> 0 = ham, 1 = spam
    spam_prob = float(proba[classes.index(1)])
    ham_prob = float(proba[classes.index(0)])

    return {
        "label": "spam" if spam_prob >= THRESHOLD else "ham",
        "spam_probability": round(spam_prob, 4),
        "ham_probability": round(ham_prob, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Classify one SMS message as spam or ham.")
    parser.add_argument("message", nargs="?", help="SMS text (put it in quotes)")
    parser.add_argument("--file", help="path to a text file containing one SMS message")
    args = parser.parse_args()

    if args.file and args.message:
        print("Error: give either a message or --file, not both", file=sys.stderr)
        return 1

    if args.file:
        try:
            text = Path(args.file).read_text(encoding="utf-8").strip()
        except OSError as e:
            print(f"Error: could not read file: {e}", file=sys.stderr)
            return 1
    elif args.message is not None:
        text = args.message
    else:
        parser.print_help()
        return 1

    try:
        result = predict_sms(text)
    except (TypeError, ValueError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
