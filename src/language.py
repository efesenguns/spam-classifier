"""Simple rule-based language detector: Turkish (tr) or English (en)?

No ready-made library is used, because there are only two languages and
the logic should be easy to explain. The score comes from four sources:
  1. Letters specific to Turkish (ç, ğ, ı, ö, ş, ü, İ)               -> Turkish
  2. Common Turkish / English words                                 -> both
  3. Turkish word endings (-yor, -lar, -mis, -sin ...)              -> Turkish
  4. Letters/letter groups not used in Turkish (q, w, x, th, ee, oo) -> English
Rules 2 and 3 matter because many messages in the dataset are written without
Turkish characters, for example "Baskanin aksam toplantisi".
"""
import re

from preprocess import TR_FOLD, URL_RE, turkish_lower

TR_CHARS = set("çğıöşüÇĞİÖŞÜ")

# The words are simplified to ASCII (ş -> s etc.), because we compare them in that form.
TR_WORDS = {
    "ve", "bir", "bu", "su", "o", "da", "de", "ne", "icin", "ile", "ben", "sen", "biz", "siz",
    "mi", "mu", "var", "yok", "cok", "daha", "gibi", "ama", "simdi", "nasil", "neden", "evet",
    "hayir", "tamam", "tmm", "abi", "abla", "kanka", "kardesim", "hocam", "canim", "tesekkurler",
    "sagol", "saol", "saolasin", "eyvallah", "merhaba", "selam", "slm", "aynen", "olur", "oldu",
    "gun", "bugun", "yarin", "dun", "aksam", "sabah", "hafta", "saat", "zaman", "hemen", "sonra",
    "once", "artik", "hala", "bile", "hadi", "ya", "iyi", "kotu", "guzel", "degil", "deil",
    "geldi", "gel", "git", "bak", "tl", "lira", "kampanya", "firsat", "ucretsiz", "hediye",
    "indirim", "size", "sizin", "ozel", "musteri", "yeni", "afiyet", "rica", "ederim", "tebrikler",
    "tane", "falan", "bide", "bi", "bişey", "sey", "kadar", "icinde", "veya", "ara", "tikla",
}
EN_WORDS = {
    "the", "and", "you", "to", "is", "are", "was", "for", "your", "me", "my", "i", "it", "of",
    "in", "on", "at", "this", "that", "have", "has", "will", "can", "be", "do", "what", "how",
    "now", "call", "free", "win", "won", "text", "reply", "ok", "just", "not", "with", "from",
    "get", "got", "see", "come", "home", "today", "tonight", "love", "u", "ur", "we", "he",
    "she", "they", "but", "so", "if", "go", "going", "know", "need", "want", "please", "pls",
    "thanks", "yes", "no", "hi", "hey", "good", "day", "time", "later", "when", "where", "send",
    "prize", "claim", "cash", "mobile", "txt", "stop", "lol", "da", "wat", "im", "dont", "its",
}
# Turkish suffixes (simplified). We look for them at the end of a word and skip short words.
TR_SUFFIX_RE = re.compile(
    r"\w{2,}(?:iyor|uyor|yor|yom|iyom|lar|ler|lari|leri|imiz|iniz|unuz|miz|niz|mis|mus|"
    r"misin|musun|sin|sun|dir|dur|tir|tur|dim|dum|tim|tum|dik|duk|dan|den|tan|ten|nin|nun|"
    r"ndan|nden|ini|ina|ine|una|cak|cek|acagim|ecegim|ebilir|abilir|mak|mek|siniz|sunuz|mi)$"
)
EN_MARKERS_RE = re.compile(r"[qwx]|th|ee|oo|ck|ght|sh(?=\b|[aeiou])")

WORD_RE = re.compile(r"[a-z]+")


def language_scores(text: str) -> dict:
    """Return a score for each language (a separate function, useful for debugging)."""
    text = URL_RE.sub(" ", text)  # links say nothing about the language (do not count www as 'w')
    tr_char_hits = sum(1 for ch in text if ch in TR_CHARS)
    folded = turkish_lower(text).translate(TR_FOLD)
    words = WORD_RE.findall(folded)

    tr = 2 * tr_char_hits  # a Turkish letter is a very strong sign
    en = 0
    for w in words:
        if w in TR_WORDS:
            tr += 1
        elif w in EN_WORDS:
            en += 1
        elif TR_SUFFIX_RE.fullmatch(w):
            tr += 1
        if EN_MARKERS_RE.search(w):
            en += 1
    return {"tr": tr, "en": en}


def detect_language(text: str) -> str:
    """Return 'tr' or 'en'.

    If the scores are equal, Turkish is assumed, because the target users of
    the application are in Turkey. The user can also choose the language
    manually in the form.
    """
    scores = language_scores(text)
    return "en" if scores["en"] > scores["tr"] else "tr"
