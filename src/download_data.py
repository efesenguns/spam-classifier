"""Download the English and Turkish SMS datasets and convert them to one format.

Outputs (columns: label, text; label = "spam" | "ham"):
    data/sms_spam_en.csv  <- UCI SMS Spam Collection
    data/sms_spam_tr.csv  <- Kaggle TurkishSMSCollection

Sources:
    https://archive.ics.uci.edu/dataset/228/sms+spam+collection
    https://www.kaggle.com/datasets/onurkarasoy/turkish-sms-collection
    (Karasoy, O., Ballı, S. 2021, Arabian Journal for Science and Engineering)

Usage:  python src/download_data.py
"""
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

EN_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
EN_OUT = DATA_DIR / "sms_spam_en.csv"

TR_KAGGLE_ID = "onurkarasoy/turkish-sms-collection"
TR_RAW = DATA_DIR / "TurkishSMSCollection.csv"   # put the file here if downloaded manually
TR_OUT = DATA_DIR / "sms_spam_tr.csv"


def download_english() -> None:
    if EN_OUT.exists():
        print(f"[EN] Already exists: {EN_OUT}")
        return
    print(f"[EN] Downloading: {EN_URL}")
    with urllib.request.urlopen(EN_URL) as resp:
        zip_bytes = resp.read()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        raw = zf.read("SMSSpamCollection").decode("utf-8")
    # Format: "label<TAB>message"
    rows = [line.split("\t", 1) for line in raw.splitlines() if "\t" in line]
    df = pd.DataFrame(rows, columns=["label", "text"])
    df.to_csv(EN_OUT, index=False)
    print(f"[EN] Saved: {EN_OUT} ({len(df)} messages)")


def fetch_turkish_raw() -> Path:
    """Return the path of the raw Turkish CSV. Download it with kagglehub if it is missing."""
    if TR_RAW.exists():
        return TR_RAW
    try:
        import kagglehub
    except ImportError:
        raise SystemExit(
            "[TR] kagglehub is not installed. Run 'pip install kagglehub' "
            f"or download the CSV from Kaggle and save it as {TR_RAW}."
        )
    print(f"[TR] Downloading from Kaggle: {TR_KAGGLE_ID}")
    folder = Path(kagglehub.dataset_download(TR_KAGGLE_ID))
    csv_files = list(folder.glob("*.csv"))
    if not csv_files:
        raise SystemExit(f"[TR] No CSV file found in {folder}.")
    shutil.copy(csv_files[0], TR_RAW)
    return TR_RAW


def prepare_turkish() -> None:
    if TR_OUT.exists():
        print(f"[TR] Already exists: {TR_OUT}")
        return
    raw_path = fetch_turkish_raw()
    # Format: Message;Group;GroupText   (Group: 1 = Spam, 2 = Normal)
    df = pd.read_csv(raw_path, sep=";", encoding="utf-8")
    df = df.dropna(subset=["Message", "Group"])
    out = pd.DataFrame({
        "label": df["Group"].map({1: "spam", 2: "ham"}),
        "text": df["Message"].astype(str).str.strip(),
    }).dropna()
    out = out[out["text"] != ""]
    out.to_csv(TR_OUT, index=False)
    print(f"[TR] Saved: {TR_OUT} ({len(out)} messages)")


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    download_english()
    prepare_turkish()
