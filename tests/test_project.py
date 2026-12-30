"""Tests. Run with: python -m pytest

Note: The test messages are made up and do not belong to real people.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from language import detect_language  # noqa: E402
from preprocess import clean_text, turkish_lower  # noqa: E402
from train import build_pipeline  # noqa: E402

# ---- preprocess ----

def test_clean_text_lowercase_and_punctuation():
    assert clean_text("Hello, WORLD!!!") == "hello world"


def test_clean_text_replaces_url_and_numbers():
    out = clean_text("Call 08001234567 or visit www.example.com")
    assert "<num>" in out and "<url>" in out


def test_clean_text_non_string():
    assert clean_text(None) == ""


def test_turkish_lower_dotted_and_dotless_i():
    # Python's normal lower() gives the wrong result here
    assert turkish_lower("IŞIK İSTANBUL") == "ışık istanbul"


def test_turkish_folding_matches_ascii_spelling():
    # "toplantısı" and "toplantisi" must become the same word
    assert clean_text("Toplantısı ÇOK güzel", "tr") == clean_text("toplantisi cok guzel", "tr")


# ---- language detection ----

@pytest.mark.parametrize("text, expected", [
    ("Akşam toplantıya geliyor musun?", "tr"),
    ("aksam toplantiya geliyor musun", "tr"),          # without Turkish characters
    ("Tebrikler! 500 TL hediye çeki kazandınız", "tr"),
    ("Are you coming to the meeting tonight?", "en"),
    ("Congratulations, you won a free prize, call now", "en"),
])
def test_detect_language(text, expected):
    assert detect_language(text) == expected


# ---- model (with small made-up data) ----

FAKE_EN = [
    "WINNER! You won a free prize, call now", "Free entry to win cash, text WIN",
    "Claim your free reward now", "URGENT! Your prize is waiting, call now",
    "Are we meeting for lunch today?", "I'll call you after class",
    "Can you send me the notes?", "See you at home tonight",
] * 3
FAKE_TR = [
    "Tebrikler! 1000 TL hediye kazandınız, hemen arayın", "Size özel indirim fırsatı, hemen tıklayın",
    "Ücretsiz internet paketi kazandınız", "Kampanya! Yılbaşına kadar yüzde 50 indirim",
    "Akşam yemeğe geliyor musun?", "Dersten sonra seni ararım",
    "Notları bana atar mısın?", "Eve geç kalacağım, bekleme",
] * 3
FAKE_LABELS = (["spam"] * 4 + ["ham"] * 4) * 3


@pytest.mark.parametrize("name", ["nb", "lr"])
def test_english_pipeline_learns_simple_pattern(name):
    model = build_pipeline(name, "en")
    model.fit(FAKE_EN, FAKE_LABELS)
    assert model.predict(["You won a free prize, call now"])[0] == "spam"
    assert model.predict(["See you after class"])[0] == "ham"


@pytest.mark.parametrize("name", ["nb", "lr"])
def test_turkish_pipeline_learns_simple_pattern(name):
    model = build_pipeline(name, "tr")
    model.fit(FAKE_TR, FAKE_LABELS)
    assert model.predict(["Hediye kazandiniz hemen arayin"])[0] == "spam"   # without Turkish characters
    assert model.predict(["Akşam eve geliyor musun"])[0] == "ham"


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_pipeline("xyz")
