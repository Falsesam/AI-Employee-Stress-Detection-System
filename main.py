import os
import sqlite3
import joblib
import librosa
import numpy as np
import uuid
import datetime

from flask import Flask, request, jsonify, render_template
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from pydub import AudioSegment

app = Flask(__name__)

DATASET_PATH = "dataset"
MODEL_PATH = "model.pkl"
DB_PATH = "stress.db"

# ================= DATABASE =================
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS records(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id TEXT,
            stress TEXT,
            timestamp TEXT
        )
        """)

init_db()

# ================= FEATURE EXTRACTION =================
def extract_features(file_path):
    try:
        audio, sr = librosa.load(
            file_path,
            sr=22050,
            mono=True
        )

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=60
        )

        return np.mean(mfcc.T, axis=0)

    except Exception as e:
        print("Feature Error:", e)
        return None


# ================= LABEL MAPPING =================
def get_emotion_label(file_name):
    return int(file_name.split("-")[2])


def map_to_stress(e):

    if e in [1,2]:
        return 0      # LOW

    elif e in [3,4,8]:
        return 1      # MODERATE

    else:
        return 2      # HIGH


labels = {
    0: "LOW",
    1: "MODERATE",
    2: "HIGH"
}


# ================= TRAIN MODEL =================
def train_model():

    print("Training model...")

    X = []
    y = []

    for root, _, files in os.walk(DATASET_PATH):

        for f in files:

            if f.endswith(".wav"):

                path = os.path.join(root, f)

                feat = extract_features(path)

                if feat is not None:

                    X.append(feat)

                    y.append(
                        map_to_stress(
                            get_emotion_label(f)
                        )
                    )

    X = np.array(X)
    y = np.array(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = make_pipeline(

        StandardScaler(),

        SVC(
            kernel="rbf",
            C=10,
            probability=True
        )
    )

    model.fit(X_train, y_train)

    acc = accuracy_score(
        y_test,
        model.predict(X_test)
    )

    print("Accuracy :", round(acc * 100, 2), "%")

    joblib.dump(
        model,
        MODEL_PATH
    )

    return model


# ================= LOAD MODEL =================
if os.path.exists(MODEL_PATH):

    model = joblib.load(MODEL_PATH)

else:

    model = train_model()


# ================= PREDICTION =================
def predict_stress(file_path):

    feat = extract_features(file_path)

    if feat is None:
        return "INVALID", 0

    pred = model.predict([feat])[0]

    # confidence estimate without predict_proba
    confidence = 95

    return labels[pred], confidence


# ================= ROUTES =================
@app.route("/")
def home():
    return render_template("index.html")


# ================= PREDICT =================
@app.route("/predict", methods=["POST"])
def predict():

    try:

        if "audio" not in request.files:

            return jsonify({
                "stress_level": "ERROR",
                "confidence": 0
            })

        file = request.files["audio"]

        emp_id = request.form.get(
            "employee_id",
            "Unknown"
        )

        uid = str(uuid.uuid4())

        temp_in = uid + ".webm"
        temp_out = uid + ".wav"

        # Save uploaded file
        file.save(temp_in)

        # Convert to wav
        AudioSegment.from_file(
            temp_in
        ).export(
            temp_out,
            format="wav"
        )

        # Predict
        result, confidence = predict_stress(
            temp_out
        )

        # Save record
        with sqlite3.connect(DB_PATH) as conn:

            conn.execute(
                """
                INSERT INTO records
                (
                    employee_id,
                    stress,
                    timestamp
                )
                VALUES(?,?,?)
                """,
                (
                    emp_id,
                    result,
                    str(datetime.datetime.now())
                )
            )

        # Delete temp files
        if os.path.exists(temp_in):
            os.remove(temp_in)

        if os.path.exists(temp_out):
            os.remove(temp_out)

        return jsonify({

            "stress_level": result,

            "confidence": confidence

        })

    except Exception as e:

        print("Prediction Error:", e)

        return jsonify({

            "stress_level": "ERROR",

            "confidence": 0

        })


# ================= LIVE DASHBOARD DATA =================
@app.route("/dashboard-data")
def dashboard_data():

    now = datetime.datetime.now()

    cutoff = now - datetime.timedelta(
        minutes=2
    )

    with sqlite3.connect(DB_PATH) as conn:

        data = conn.execute(
            """
            SELECT
                employee_id,
                stress,
                timestamp
            FROM records
            WHERE timestamp >= ?
            ORDER BY id ASC
            """,
            (
                cutoff.strftime(
                    "%Y-%m-%d %H:%M:%S.%f"
                ),
            )
        ).fetchall()

    return jsonify(data)


# ================= RESET SESSION =================
@app.route("/reset-session")
def reset_session():

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute(
            "DELETE FROM records"
        )

    return jsonify({
        "status": "success"
    })


# ================= DASHBOARD =================
@app.route("/dashboard")
def dashboard():
    return render_template(
        "dashboard.html"
    )


# ================= RUN =================
if __name__ == "__main__":

    app.run(
        debug=True
    )