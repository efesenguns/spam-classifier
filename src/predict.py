"""Kaydedilmiş modelleri yükleyip tek bir mesaj için tahmin yapar.

Kullanım:
    python src/predict.py "WINNER! Claim your free prize now"
    python src/predict.py "Tebrikler! 1000 TL hediye kazandınız"
"""
import sys
from functools import lru_cache
from pathlib import Path

import joblib

from language import detect_language

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
LANGS = ("en", "tr")


@lru_cache(maxsize=None)
def load_model(lang: str):
    """Her dilin modelini bir kez yükler, sonraki çağrılarda aynısını kullanır."""
    path = MODEL_DIR / f"spam_model_{lang}.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} bulunamadı. Önce 'python src/train.py' çalıştırın."
        )
    return joblib.load(path)


def predict(text: str, lang: str = "auto") -> dict:
    """Tahmin sonucunu döndürür:
    {'label': 'spam'|'ham', 'spam_probability': 0..1, 'lang': 'en'|'tr', 'lang_auto': bool}
    """
    if not text or not text.strip():
        raise ValueError("Mesaj boş olamaz.")
    lang_auto = lang == "auto"
    if lang_auto:
        lang = detect_language(text)
    if lang not in LANGS:
        raise ValueError(f"Geçersiz dil: {lang}")

    model = load_model(lang)
    proba = model.predict_proba([text])[0]
    spam_p = float(proba[list(model.classes_).index("spam")])
    return {
        "label": "spam" if spam_p >= 0.5 else "ham",
        "spam_probability": spam_p,
        "lang": lang,
        "lang_auto": lang_auto,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Kullanım: python src/predict.py "mesaj metni"')
        sys.exit(1)
    r = predict(" ".join(sys.argv[1:]))
    print(f"[{r['lang'].upper()}] {r['label'].upper()}  (spam olasılığı: {r['spam_probability']:.1%})")
