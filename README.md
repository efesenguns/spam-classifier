# Spam Classifier with a Web Form

**Topic code:** SE307-21

## Members

| Name | Student No | GitHub |
|------|-----------|--------|
| Efe Şengün | 220206040 | [efesenguns](https://github.com/efesenguns) |
| Baransel Yılmaz | 220206007 | [Baransell1](https://github.com/Baransell1) |

## What it does

A Python application that classifies **English and Turkish** SMS messages as **spam** or **ham** (not spam).

- A rule-based language detector (written from scratch) decides whether a message is English or Turkish.
- A separate machine-learning model is trained for each language (TF-IDF + Naive Bayes / Logistic Regression,
  scikit-learn); the better model per language is selected by spam F1 score.
- Turkish-specific preprocessing: correct lowercasing of I/İ and folding of ç, ğ, ı, ö, ş, ü so that
  messages written with and without Turkish characters are treated the same.
- A Flask web form lets the user type a message, optionally choose the language, and see the prediction
  with its spam probability and the detected language.

## Installation (Windows)

Requires Python 3.10+.

```bat
git clone https://github.com/efesenguns/spam-classifier.git
cd spam-classifier
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

```bat
python src\download_data.py      :: 1. download both datasets into data\
python src\train.py              :: 2. train, evaluate and save one model per language into models\
python src\predict.py "Free prize, call now"   :: (optional) predict from the terminal
python app\app.py                :: 3. start the web form -> http://127.0.0.1:5000
python -m pytest                 :: run the tests
```

## Results

Each dataset is split 80% training / 20% test (stratified). Repeated messages are removed first, so the
same message cannot appear in both parts. The model with the higher spam F1 is saved.

| Language | Messages | Model | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---|---|---|---|---|---|
| English | 5,171 | **Naive Bayes (selected)** | 0.987 | 0.976 | 0.924 | 0.949 |
| English | 5,171 | Logistic Regression | 0.981 | 0.905 | 0.947 | 0.925 |
| Turkish | 4,737 | Naive Bayes | 0.964 | 0.942 | 0.994 | 0.967 |
| Turkish | 4,737 | **Logistic Regression (selected)** | 0.976 | 0.984 | 0.970 | 0.977 |

The language detector is right for 98.5% of the English and 99.5% of the Turkish messages.

**Limitation:** the model is chosen with the same test set that is reported here, so the scores of the
selected models can be slightly optimistic.

## Data sources

- **English:** [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
  (UCI Machine Learning Repository), 5,574 labelled SMS messages. Downloaded automatically.
- **Turkish:** [TurkishSMSCollection](https://www.kaggle.com/datasets/onurkarasoy/turkish-sms-collection)
  (Kaggle), 4,751 labelled SMS messages (2,536 spam, 2,215 normal). Karasoy, O., Ballı, S. (2021).
  *Spam SMS Detection for Turkish Language with Deep Text Analysis and Deep Learning Methods.*
  Arabian Journal for Science and Engineering. Downloaded automatically with `kagglehub`; if that fails,
  download the CSV manually from Kaggle and save it as `data\TurkishSMSCollection.csv`.

The datasets are public research datasets and are **not committed** to this repository (see `.gitignore`).
The program does not store any messages typed into the form; all test messages are made up.

## Folder structure

```
spam-classifier/
├── app/
│   ├── app.py              # Flask web form
│   └── templates/index.html
├── data/                   # dataset (downloaded, not committed)
├── models/                 # trained model (generated, not committed)
├── src/
│   ├── download_data.py    # downloads and normalises both datasets
│   ├── preprocess.py       # text cleaning (English + Turkish)
│   ├── language.py         # rule-based English/Turkish language detector
│   ├── train.py            # training + evaluation + model selection per language
│   └── predict.py          # language detection + prediction for a single message
├── tests/test_project.py   # pytest tests
└── requirements.txt
```

## Who did what

| Member | Part | Files |
|---|---|---|
| Efe Şengün | Language detection, prediction, web form, tests | `src/language.py`, `src/predict.py`, `app/`, `tests/`, `.gitignore` |
| Baransel Yılmaz | Data download, text cleaning, model training and evaluation | `src/download_data.py`, `src/preprocess.py`, `src/train.py`, `requirements.txt` |
| Both | README, video | `README.md` |

## Video

[Project video (Google Drive)](https://drive.google.com/file/d/1zLR9-Hh4ohA1trT7z1iqSf-GiHN1n9k-/view?usp=sharing)

## External code, libraries and AI tools

- **Libraries:** scikit-learn, pandas, Flask, joblib, pytest, kagglehub (dataset download)
- **AI tools:** Claude (Anthropic) was used to help write and debug the code and to prepare this README.
