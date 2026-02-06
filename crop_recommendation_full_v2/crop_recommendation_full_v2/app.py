from flask import Flask, render_template, request, redirect, url_for, session, flash
import os
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
import joblib
from datetime import datetime

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, "app.db")
DATA_PATH = os.path.join(BASE_DIR, "data", "crop_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "crop_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "model", "label_encoder.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "model", "metrics.json")

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

app = Flask(__name__)
app.secret_key = "change_this_secret_key_for_production"


def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db_connection()
    cur = conn.cursor()

    # base users table (with is_active)
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            is_admin INTEGER DEFAULT 0,
            is_active INTEGER DEFAULT 0
        );
        """
    )

    # make sure is_active column exists for older DBs
    try:
        cur.execute("ALTER TABLE users ADD COLUMN is_active INTEGER DEFAULT 0;")
    except sqlite3.OperationalError:
        # column may already exist
        pass

    # predictions table
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            season TEXT,
            soil_type TEXT,
            N REAL,
            P REAL,
            K REAL,
            temperature REAL,
            humidity REAL,
            ph REAL,
            rainfall REAL,
            predicted_crop TEXT,
            created_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
        """
    )

    # default admin (active)
    cur.execute("SELECT id FROM users WHERE is_admin = 1 LIMIT 1;")
    admin = cur.fetchone()
    if not admin:
        password_hash = generate_password_hash("admin123")
        cur.execute(
            "INSERT INTO users (username, email, password_hash, is_admin, is_active) VALUES (?, ?, ?, 1, 1);",
            ("Admin", "admin@example.com", password_hash),
        )
        print("Default admin created: admin@example.com / admin123")

    conn.commit()
    conn.close()


def ensure_sample_data():
    if not os.path.exists(DATA_PATH):
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        data = [
            [90, 42, 43, 20.87, 82.0, 6.5, 202.9, "rice"],
            [85, 58, 41, 21.77, 80.3, 6.7, 226.7, "rice"],
            [40, 60, 40, 18.00, 60.0, 6.8, 120.0, "wheat"],
            [35, 55, 38, 16.50, 58.0, 6.7, 110.0, "wheat"],
            [90, 40, 40, 23.50, 65.0, 6.0, 300.0, "maize"],
            [85, 38, 44, 24.00, 62.0, 6.2, 280.0, "maize"],
            [10, 30, 20, 27.50, 80.0, 6.5, 200.0, "mungbean"],
            [15, 35, 25, 28.00, 82.0, 6.6, 210.0, "mungbean"],
            [20, 15, 20, 29.5, 70.0, 5.8, 50.0, "cotton"],
            [22, 18, 25, 30.0, 68.0, 5.9, 60.0, "cotton"],
            [23,13,34,50.0,67.0,7.8,60.0,"sugarcane"],
        ]
        df = pd.DataFrame(
            data,
            columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"],
        )
        df.to_csv(DATA_PATH, index=False)


def train_model():
    ensure_sample_data()
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURE_COLUMNS]
    y = df["label"].astype(str)

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # slightly larger test_size to avoid small-class issues
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=le.classes_)

    # per-class accuracy for graphs
    per_class_accuracy = {}
    for i, cls in enumerate(le.classes_):
        total = cm[i].sum()
        correct = cm[i][i]
        per_class_accuracy[cls] = float(correct) / float(total) if total > 0 else 0.0

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(le, ENCODER_PATH)

    metrics = {
        "accuracy": float(acc),
        "classes": le.classes_.tolist(),
        "confusion_matrix": cm.tolist(),
        "report": report,
        "per_class_accuracy": per_class_accuracy,
    }
    with open(METRICS_PATH, "w") as f:
        import json
        json.dump(metrics, f, indent=2)

    return metrics


def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return None
    import json
    with open(METRICS_PATH, "r") as f:
        return json.load(f)


def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        _ = train_model()
    model = joblib.load(MODEL_PATH)
    le = joblib.load(ENCODER_PATH)
    metrics = load_metrics()
    return model, le, metrics


def make_prediction(input_dict):
    model, le, _ = load_model()

    row = [[
        float(input_dict.get("N", 0) or 0),
        float(input_dict.get("P", 0) or 0),
        float(input_dict.get("K", 0) or 0),
        float(input_dict.get("temperature", 0) or 0),
        float(input_dict.get("humidity", 0) or 0),
        float(input_dict.get("ph", 0) or 0),
        float(input_dict.get("rainfall", 0) or 0),
    ]]

    import numpy as np
    X = np.array(row)
    y_pred = model.predict(X)[0]
    crop_name = le.inverse_transform([y_pred])[0]
    return crop_name


def login_required(view_func):
    from functools import wraps
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please login to access this page.", "warning")
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)
    return wrapped


def admin_required(view_func):
    from functools import wraps
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "user_id" not in session or not session.get("is_admin"):
            flash("Admin access required.", "danger")
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)
    return wrapped


@app.route("/", methods=["GET", "POST"])
@login_required
def index():
    prediction = None
    metrics = load_metrics()
    input_data = {
        "season": "",
        "soil_type": "",
        "N": "",
        "P": "",
        "K": "",
        "temperature": "",
        "humidity": "",
        "ph": "",
        "rainfall": "",
    }

    if request.method == "POST":
        for key in input_data.keys():
            input_data[key] = request.form.get(key, "").strip()

        prediction = make_prediction(input_data)

        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO predictions (
                user_id, season, soil_type, N, P, K, temperature, humidity, ph, rainfall, predicted_crop, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """
            ,
            (
                session["user_id"],
                input_data["season"],
                input_data["soil_type"],
                float(input_data["N"] or 0),
                float(input_data["P"] or 0),
                float(input_data["K"] or 0),
                float(input_data["temperature"] or 0),
                float(input_data["humidity"] or 0),
                float(input_data["ph"] or 0),
                float(input_data["rainfall"] or 0),
                prediction,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        conn.commit()
        conn.close()

    is_admin = bool(session.get("is_admin"))
    return render_template(
        "index.html",
        input_data=input_data,
        prediction=prediction,
        metrics=metrics,
        is_admin=is_admin,
    )


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "").strip()
        confirm = request.form.get("confirm", "").strip()

        if not username or not email or not password:
            flash("All fields are required.", "warning")
            return redirect(url_for("register"))

        if password != confirm:
            flash("Passwords do not match.", "warning")
            return redirect(url_for("register"))

        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT id FROM users WHERE email = ?;", (email,))
        existing = cur.fetchone()
        if existing:
            flash("Email already registered. Please login.", "info")
            conn.close()
            return redirect(url_for("login"))

        password_hash = generate_password_hash(password)
        # New users are NOT active until admin approves
        cur.execute(
            "INSERT INTO users (username, email, password_hash, is_admin, is_active) VALUES (?, ?, ?, 0, 0);",
            (username, email, password_hash),
        )
        conn.commit()
        conn.close()
        flash("Registration successful. Wait for admin approval before login.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "").strip()

        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE email = ?;", (email,))
        user = cur.fetchone()
        conn.close()

        if user and check_password_hash(user["password_hash"], password):
            if not user["is_active"]:
                flash("Your account is not yet approved by admin.", "warning")
                return redirect(url_for("login"))
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["is_admin"] = bool(user["is_admin"])
            flash("Logged in successfully.", "success")
            return redirect(url_for("index"))
        else:
            flash("Invalid email or password.", "danger")
            return redirect(url_for("login"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out.", "info")
    return redirect(url_for("login"))


@app.route("/history")
@login_required
def history():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT season, soil_type, N, P, K, temperature, humidity, ph, rainfall,
               predicted_crop, created_at
        FROM predictions
        WHERE user_id = ?
        ORDER BY datetime(created_at) DESC;
        """
        ,
        (session["user_id"],),
    )
    rows = cur.fetchall()
    conn.close()
    return render_template("history.html", rows=rows)


@app.route("/admin/dashboard")
@admin_required
def admin_dashboard():
    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*) AS c FROM users;")
    users_count = cur.fetchone()["c"]

    cur.execute("SELECT COUNT(*) AS c FROM predictions;")
    pred_count = cur.fetchone()["c"]

    cur.execute("SELECT COUNT(*) AS c FROM users WHERE is_active = 0 AND is_admin = 0;")
    pending_count = cur.fetchone()["c"]

    conn.close()

    metrics = load_metrics()
    return render_template(
        "admin_dashboard.html",
        users_count=users_count,
        pred_count=pred_count,
        pending_count=pending_count,
        metrics=metrics,
    )


@app.route("/admin/users")
@admin_required
def admin_users():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, username, email, is_admin, is_active FROM users ORDER BY id;")
    users = cur.fetchall()
    conn.close()
    return render_template("admin_users.html", users=users)


@app.route("/admin/users/<int:user_id>/toggle", methods=["POST"])
@admin_required
def admin_toggle_user(user_id):
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, is_admin, is_active FROM users WHERE id = ?;", (user_id,))
    user = cur.fetchone()
    if not user:
        conn.close()
        flash("User not found.", "danger")
        return redirect(url_for("admin_users"))

    if user["is_admin"]:
        flash("Cannot change admin activation status.", "warning")
        conn.close()
        return redirect(url_for("admin_users"))

    new_status = 0 if user["is_active"] else 1
    cur.execute("UPDATE users SET is_active = ? WHERE id = ?;", (new_status, user_id))
    conn.commit()
    conn.close()
    flash("User status updated.", "success")
    return redirect(url_for("admin_users"))


@app.route("/admin/train", methods=["GET", "POST"])
@admin_required
def admin_train():
    metrics = load_metrics()
    if request.method == "POST":
        metrics = train_model()
        flash("Model trained successfully.", "success")

    return render_template("train.html", metrics=metrics)


@app.route("/admin/performance")
@admin_required
def admin_performance():
    metrics = load_metrics()
    return render_template("performance.html", metrics=metrics)


if __name__ == "__main__":
    init_db()
    load_model()
    app.run(debug=True)
