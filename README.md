# Verity AI — Fake News Detection System

A full-stack educational project that classifies news text as **FAKE** or **REAL** using TF-IDF and Logistic Regression.

## Features

- Responsive web interface
- Article analysis with FAKE / REAL prediction
- Model confidence indicator
- SQLite prediction history and dashboard statistics
- Training/evaluation script with accuracy, precision, recall, F1-score, and confusion matrix

## Technology stack

- Frontend: HTML, CSS, JavaScript
- Backend: Python, Flask
- Machine learning: Scikit-learn, TF-IDF, Logistic Regression
- Database: SQLite

## Dataset

This project uses **RealFakeNews** from Hugging Face:

- Dataset page: https://huggingface.co/datasets/adithya7943/RealFakeNews
- Direct CSV: https://huggingface.co/datasets/adithya7943/RealFakeNews/resolve/main/RealFakeNews.csv
- Approximate size: 118 MB
- 108,032 English-language samples
- Columns: `text`, `label`
- Labels: `FAKE` and `REAL`
- License: CC BY-NC-SA 4.0

The dataset is provided for non-commercial research and educational use. Review the license and dataset card before redistribution or commercial use. The dataset contains historical and potentially biased labels; it is not an authoritative fact-checking source.

**The CSV is downloaded by the included script rather than bundled in this ZIP**, keeping the project archive manageable. Run `python download_dataset.py` to fetch it into `data/RealFakeNews.csv`.

## Setup

Use Python 3.10 or newer.

### 1. Create and activate a virtual environment

```bash
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1

# macOS / Linux:
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

```bash
python download_dataset.py
```

The CSV is approximately 118 MB, so download time depends on your internet connection.

### 4. Train and evaluate the model

```bash
python train_model.py
```

The model is saved to `model/fake_news_model.joblib`. The training script creates a stratified 80/20 train/test split and prints evaluation metrics.

### 5. Run the website

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## API endpoints

### `POST /api/analyze`

Request:

```json
{"text": "Paste a news article with at least 30 characters here."}
```

Other endpoints:
- `GET /api/history` — latest predictions
- `GET /api/stats` — total, fake, and real counts

## Important limitations

This is a text-pattern classifier, not a fact-checking service. It learns associations in a historical dataset and may fail on current events, satire, unfamiliar topics, short headlines, or different regions and languages. The displayed confidence is the model's probability estimate, not a guarantee of truth. Always verify important claims with multiple reputable sources.

## Suggested future improvements

- Add source reputation and independent fact-check links
- Add user accounts and role-based access
- Add visual charts and downloadable reports
- Evaluate on a newer, independently collected dataset
- Add multilingual support
- Deploy with a production WSGI server and secure configuration
