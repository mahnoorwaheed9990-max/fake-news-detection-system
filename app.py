import os
import sqlite3
from datetime import datetime
from flask import Flask, render_template, request, jsonify
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "fake_news_model.joblib")
DB_PATH = os.path.join(BASE_DIR, "history.db")

app = Flask(__name__)

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                article TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)

def get_history(limit=10):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, article, prediction, confidence, created_at "
            "FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]

@app.route("/")
def index():
    return render_template("index.html", model_ready=load_model() is not None)

@app.post("/api/analyze")
def analyze():
    data = request.get_json(silent=True) or {}
    article = (data.get("text") or "").strip()
    if len(article) < 30:
        return jsonify(error="Please enter at least 30 characters of news text."), 400
    if len(article) > 20000:
        return jsonify(error="Please keep the article under 20,000 characters."), 400

    model = load_model()
    if model is None:
        return jsonify(error=(
            "The machine-learning model has not been trained yet. "
            "Add the dataset files and run: python train_model.py"
        )), 503

    prediction = model.predict([article])[0]
    probabilities = model.predict_proba([article])[0]
    classes = list(model.classes_)
    confidence = float(max(probabilities)) * 100
    label = str(prediction).upper()
    if label not in ("FAKE", "REAL"):
        label = "REAL" if str(prediction).lower() in ("1", "true", "real") else "FAKE"

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO predictions(article, prediction, confidence, created_at) VALUES (?, ?, ?, ?)",
            (article, label, confidence, datetime.now().isoformat(timespec="seconds"))
        )

    return jsonify(
        prediction=label,
        confidence=round(confidence, 1),
        note="This is a model prediction, not independent verification of the story."
    )

@app.get("/api/history")
def history():
    return jsonify(items=get_history())

@app.get("/api/stats")
def stats():
    with sqlite3.connect(DB_PATH) as conn:
        total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        fake = conn.execute("SELECT COUNT(*) FROM predictions WHERE prediction='FAKE'").fetchone()[0]
        real = conn.execute("SELECT COUNT(*) FROM predictions WHERE prediction='REAL'").fetchone()[0]
    return jsonify(total=total, fake=fake, real=real)

if __name__ == "__main__":
    init_db()
    app.run(debug=True)
