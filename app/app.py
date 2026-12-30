"""Flask web form: the user types a message, the language is detected, the model predicts spam/ham.

Usage:  python app/app.py   ->  http://127.0.0.1:5000
"""
import sys
from pathlib import Path

from flask import Flask, render_template, request

# Needed to import the modules in the src/ folder
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from predict import predict  # noqa: E402

app = Flask(__name__)
MAX_LEN = 1000
LANG_OPTIONS = {"auto": "Auto-detect", "en": "English", "tr": "Türkçe"}
LANG_NAMES = {"en": "English", "tr": "Türkçe"}


@app.route("/", methods=["GET", "POST"])
def index():
    result, error, text, lang = None, None, "", "auto"
    if request.method == "POST":
        text = request.form.get("message", "")
        lang = request.form.get("lang", "auto")
        if lang not in LANG_OPTIONS:
            lang = "auto"
        if not text.strip():
            error = "Please enter a message."
        elif len(text) > MAX_LEN:
            error = f"The message can be at most {MAX_LEN} characters long."
        else:
            result = predict(text, lang)
    return render_template(
        "index.html", result=result, error=error, text=text, lang=lang,
        lang_options=LANG_OPTIONS, lang_names=LANG_NAMES,
    )


if __name__ == "__main__":
    app.run(debug=True)
