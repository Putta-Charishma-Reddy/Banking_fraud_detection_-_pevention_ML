# model_training.py
import time
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

MODEL_PATH = "saved_model.pkl"
SCALER_PATH = "saved_scaler.pkl"


def train_model(X, y, model_name="Random Forest"):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    start_time = time.time()

    if model_name == "Logistic Regression":
        model = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)

    elif model_name == "Decision Tree":
        model = DecisionTreeClassifier(random_state=42)

    elif model_name == "Random Forest":
        model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)

    elif model_name == "XGBoost":
        model = XGBClassifier(
            n_estimators=200, learning_rate=0.1,
            random_state=42, n_jobs=-1, eval_metric="logloss"
        )

    elif model_name == "KNN":
        model = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)

    elif model_name == "SVM":
        # probability=True is required for predict_proba and soft voting
        model = SVC(probability=True, random_state=42)

    elif model_name == "Naive Bayes":
        model = GaussianNB()

    elif model_name == "Voting Classifier":
        # All sub-estimators need probability=True for soft voting
        # Removed SVC as probability=True makes it extremely slow on larger datasets
        estimators = [
            ("rf",  RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
            ("xgb", XGBClassifier(n_estimators=100, random_state=42, eval_metric="logloss", n_jobs=-1)),
            ("lr",  LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1))
        ]
        model = VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1)

    else:
        raise ValueError(f"Model '{model_name}' is not supported.")

    model.fit(X_train_scaled, y_train)
    training_time = time.time() - start_time

    y_pred = model.predict(X_test_scaled)
    y_prob = (
        model.predict_proba(X_test_scaled)[:, 1]
        if hasattr(model, "predict_proba")
        else None
    )

    metrics = {
        "Accuracy":         round(accuracy_score(y_test, y_pred), 4),
        "Precision":        round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall":           round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1-Score":         round(f1_score(y_test, y_pred, zero_division=0), 4),
        "AUC":              round(roc_auc_score(y_test, y_prob), 4) if y_prob is not None else 0,
        "Training Time (s)": round(training_time, 2),
    }

    # Persist model + scaler to disk so they survive app restarts
    joblib.dump(model,  MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    return model, metrics, scaler


def load_saved_model():
    """Load a previously trained model and scaler from disk, if available."""
    try:
        model  = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler
    except FileNotFoundError:
        return None, None
