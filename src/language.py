"""Basit kural tabanlı dil algılayıcı: Türkçe (tr) mi İngilizce (en) mi?

Hazır bir kütüphane yerine kendimiz yazdık, çünkü sadece iki dil var ve
mantığı açıklanabilir olsun istedik. Puan dört kaynaktan gelir:
  1. Türkçeye özgü harfler (ç, ğ, ı, ö, ş, ü, İ)                  -> Türkçe
  2. Sık kullanılan Türkçe / İngilizce kelimeler                    -> ikisi de
  3. Türkçe kelime ekleri (-yor, -lar, -mis, -sin ...)              -> Türkçe
  4. Türkçede olmayan harfler/harf grupları (q, w, x, th, ee, oo)   -> İngilizce
Veri setinde "Baskanin aksam toplantisi" gibi Türkçe karakter kullanılmadan
yazılmış çok mesaj olduğu için 2. ve 3. madde önemli.
"""
import re

from preprocess import TR_FOLD, URL_RE, turkish_lower

TR_CHARS = set("çğıöşüÇĞİÖŞÜ")

# Kelimeler ASCII'ye sadeleştirilmiş halde (ş -> s vb.), çünkü karşılaştırmayı öyle yapıyoruz.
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
# Türkçe ekler (sadeleştirilmiş). Kelimenin sonunda arıyoruz; kısa kelimeleri saymıyoruz.
TR_SUFFIX_RE = re.compile(
    r"\w{2,}(?:iyor|uyor|yor|yom|iyom|lar|ler|lari|leri|imiz|iniz|unuz|miz|niz|mis|mus|"
    r"misin|musun|sin|sun|dir|dur|tir|tur|dim|dum|tim|tum|dik|duk|dan|den|tan|ten|nin|nun|"
    r"ndan|nden|ini|ina|ine|una|cak|cek|acagim|ecegim|ebilir|abilir|mak|mek|siniz|sunuz|mi)$"
)
EN_MARKERS_RE = re.compile(r"[qwx]|th|ee|oo|ck|ght|sh(?=\b|[aeiou])")

WORD_RE = re.compile(r"[a-z]+")


def language_scores(text: str) -> dict:
    """Her dil için bir puan döndürür (hata ayıklama ve rapor için ayrı fonksiyon)."""
    text = URL_RE.sub(" ", text)  # linkler dil bilgisi taşımaz (www -> 'w' sayılmasın)
    tr_char_hits = sum(1 for ch in text if ch in TR_CHARS)
    folded = turkish_lower(text).translate(TR_FOLD)
    words = WORD_RE.findall(folded)

    tr = 2 * tr_char_hits  # Türkçe harf çok güçlü bir işaret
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
    """'tr' veya 'en' döndürür.

    Eşitlik durumunda (ör. "Uyar", "125 lira") Türkçe varsayılır; uygulamanın
    hedef kullanıcısı Türkiye'de olduğu için bu daha olası. Kullanıcı formdan
    dili elle de seçebilir.
    """
    scores = language_scores(text)
    return "en" if scores["en"] > scores["tr"] else "tr"
