"""Text cleaning functions (English and Turkish)."""
import re

URL_RE = re.compile(r"https?://\S+|www\.\S+|\b\S+\.(?:com|net|org|co|tr)\S*")
NUM_RE = re.compile(r"\d+")
NON_WORD_RE = re.compile(r"[^a-z\s<>]")
SPACE_RE = re.compile(r"\s+")

# Table that converts Turkish letters to their ASCII equivalents.
# Why? Some messages in the dataset are written with Turkish characters ("toplantısı")
# and some without ("toplantisi"). We simplify them so that both count as the same word.
TR_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")


def turkish_lower(text: str) -> str:
    """Convert text to lowercase using Turkish rules.

    Python's str.lower() turns 'I' into 'i' (in Turkish it should be 'ı')
    and 'İ' into two characters (i + a combining dot).
    That is why we convert I and İ ourselves first.
    """
    return text.replace("I", "ı").replace("İ", "i").lower()


def clean_text(text: str, lang: str = "en") -> str:
    """Prepare a message for the model.

    - converts it to lowercase (turkish_lower for Turkish)
    - simplifies the letters ç/ğ/ı/ö/ş/ü for Turkish
    - replaces links with <url> and numbers with <num>
      (links and phone numbers are very common in spam, so we turn
       them into a special word instead of deleting them)
    - removes punctuation
    """
    if not isinstance(text, str):
        return ""
    if lang == "tr":
        text = turkish_lower(text).translate(TR_FOLD)
    else:
        text = text.lower()
    text = URL_RE.sub(" <url> ", text)
    text = NUM_RE.sub(" <num> ", text)
    text = NON_WORD_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


# Functions passed to TfidfVectorizer. We use normal functions instead of lambdas,
# because lambdas cannot be saved with joblib (they cause a pickle error).
def clean_en(text: str) -> str:
    return clean_text(text, "en")


def clean_tr(text: str) -> str:
    return clean_text(text, "tr")
