import streamlit as st
import pandas as pd
import mysql.connector
from datetime import datetime

from merge_data import merge_data, preprocess_data
from model_training import train_model, load_saved_model

st.set_page_config(page_title="Banking Fraud Detection", layout="wide")
st.title("🔍 Banking Fraud Detection System")
st.markdown("### Merge → Train → Predict & Save to MySQL")

TARGET_COL = "Target"   # fixed fraud label column

# ===================== SIDEBAR =====================
st.sidebar.header("Configuration")

model_list = [
    "Logistic Regression", "Decision Tree", "Random Forest", "XGBoost",
    "KNN", "SVM", "Naive Bayes", "Voting Classifier",
]
selected_model = st.sidebar.selectbox("Select Model to Train", model_list, index=2)
train_button   = st.sidebar.button("🚀 Train Model", type="primary")

# Restore saved model on startup
if "model" not in st.session_state:
    model, scaler = load_saved_model()
    if model is not None:
        st.session_state.model  = model
        st.session_state.scaler = scaler
        st.sidebar.success("✅ Restored saved model from disk.")

# ===================== TABS =====================
tab1, tab2, tab3 = st.tabs(["📂 Data", "🏋️ Train Model", "🔮 Predict & Save"])

# ── Tab 1: Data ───────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Loading & Merging Data (train.csv + lookup tables)")
   
    try:
        df = merge_data(data_folder="data")
        st.session_state.df = df
        st.success(f"✅ Merged Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

# ── Tab 2: Train ──────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Model Training")

    df = st.session_state.get("df")
    if df is None:
        st.warning("Load data in the 📂 Data tab first.")
        st.stop()

    if train_button:
        with st.spinner(f"Training {selected_model}… this may take a moment."):
            df_processed = preprocess_data(df, target_column=TARGET_COL)

            if TARGET_COL not in df_processed.columns:
                st.error(
                    f"Column '{TARGET_COL}' not found after preprocessing. "
                    "Make sure train.csv contains a 'Target' column."
                )
                st.stop()

            X = df_processed.drop(columns=[TARGET_COL])
            y = df_processed[TARGET_COL]

            model, metrics, scaler = train_model(X, y, selected_model)

            st.session_state.model           = model
            st.session_state.scaler          = scaler
            st.session_state.feature_columns = X.columns.tolist()

        st.success(f"✅ {selected_model} trained and saved to disk!")
        st.dataframe(pd.DataFrame([metrics]))

        # Save model training history to MySQL
        try:
            conn = mysql.connector.connect(
                host="localhost", user="root", password="Charishma@15",
                database="banking_fraud_db"
            )
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO model_history (model_name, accuracy, roc_auc) VALUES (%s, %s, %s)",
                (selected_model, metrics["Accuracy"], metrics["AUC"])
            )
            conn.commit()
            cursor.close()
            conn.close()
            st.success("✅ Training result saved to model_history table.")
        except mysql.connector.Error as e:
            st.warning(f"Could not save to model_history: {e}")

# ── Tab 3: Predict & Save ─────────────────────────────────────────────────────
with tab3:
    st.subheader("Enter Transaction Details")

    if "model" not in st.session_state:
        st.warning("Please train a model first (or a saved model will be restored automatically).")
    else:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Identity**")
            transaction_id = st.text_input("Transaction ID", "")
            group_name     = st.text_input("Group Name", "Grp001")
            st.markdown("**Per features**")
            per1 = st.number_input("Per1", value=0.0)
            per2 = st.number_input("Per2", value=0.0)
            per3 = st.number_input("Per3", value=0.0)
            per4 = st.number_input("Per4", value=0.0)
            per5 = st.number_input("Per5", value=0.0)
            per6 = st.number_input("Per6", value=0.0)
            per7 = st.number_input("Per7", value=0.0)
            per8 = st.number_input("Per8", value=0.0)
            per9 = st.number_input("Per9", value=0.0)

        with col2:
            st.markdown("**Dem features**")
            dem1 = st.number_input("Dem1", value=0.0)
            dem2 = st.number_input("Dem2", value=0.0)
            dem3 = st.number_input("Dem3", value=0.0)
            dem4 = st.number_input("Dem4", value=0.0)
            dem5 = st.number_input("Dem5", value=0.0)
            dem6 = st.number_input("Dem6", value=0.0)
            dem7 = st.number_input("Dem7", value=0.0)
            dem8 = st.number_input("Dem8", value=0.0)
            dem9 = st.number_input("Dem9", value=0.0)

        with col3:
            st.markdown("**Cred & Score features**")
            cred1               = st.number_input("Cred1", value=0.0)
            cred2               = st.number_input("Cred2", value=0.0)
            cred3               = st.number_input("Cred3", value=0.0)
            cred4               = st.number_input("Cred4", value=0.0)
            cred5               = st.number_input("Cred5", value=0.0)
            cred6               = st.number_input("Cred6", value=0.0)
            normalised_fnt      = st.number_input("Normalised_FNT",      value=0.0)
            geo_score           = st.number_input("geo_score",            value=0.0)
            qsets_normalized_tat = st.number_input("qsets_normalized_tat", value=0.0)
            instance_scores     = st.number_input("instance_scores",      value=0.0)
            lambda_wt           = st.number_input("lambda_wt",            value=0.0)

        if st.button("🔍 Predict & Save to MySQL", type="primary"):

            # Build input matching training feature names exactly
            input_data = pd.DataFrame([{
                "Group":                 group_name,
                "Per1":                  per1,  "Per2": per2, "Per3": per3,
                "Per4":                  per4,  "Per5": per5, "Per6": per6,
                "Per7":                  per7,  "Per8": per8, "Per9": per9,
                "Dem1":                  dem1,  "Dem2": dem2, "Dem3": dem3,
                "Dem4":                  dem4,  "Dem5": dem5, "Dem6": dem6,
                "Dem7":                  dem7,  "Dem8": dem8, "Dem9": dem9,
                "Cred1":                 cred1, "Cred2": cred2, "Cred3": cred3,
                "Cred4":                 cred4, "Cred5": cred5, "Cred6": cred6,
                "Normalised_FNT":        normalised_fnt,
                "geo_score":             geo_score,
                "qsets_normalized_tat":  qsets_normalized_tat,
                "instance_scores":       instance_scores,
                "lambda_wt":             lambda_wt,
            }])

            # Encode Group the same way training data was encoded
            input_data["Group"] = input_data["Group"].astype("category").cat.codes

            # Preprocess (no target column on prediction rows)
            input_proc = preprocess_data(input_data, target_column=None)
            input_proc = input_proc.reindex(
                columns=st.session_state.feature_columns, fill_value=0
            )

            scaled_input = st.session_state.scaler.transform(input_proc)
            pred = st.session_state.model.predict(scaled_input)[0]
            prob = st.session_state.model.predict_proba(scaled_input)[0][1]

            if pred == 1:
                st.error(f"🚨 Output: 1 (Fraud Detected) | Probability: {prob:.2%}")
            else:
                st.success(f"✅ Output: 0 (Not Fraud / Normal) | Probability: {prob:.2%}")

            # ── Save prediction input + result to MySQL ────────────────────
            try:
                conn = mysql.connector.connect(
                    host="localhost", user="root", password="Charishma@15",
                    database="banking_fraud_db"
                )
                cursor = conn.cursor()

                sql = """
                    INSERT INTO transactions (
                        transaction_id, Group_name,
                        Per1, Per2, Per3, Per4, Per5, Per6, Per7, Per8, Per9,
                        Dem1, Dem2, Dem3, Dem4, Dem5, Dem6, Dem7, Dem8, Dem9,
                        Cred1, Cred2, Cred3, Cred4, Cred5, Cred6,
                        Normalised_FNT, geo_score, qsets_normalized_tat,
                        instance_scores, lambda_wt,
                        prediction, fraud_probability
                    ) VALUES (
                        %s, %s,
                        %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s
                    )
                """
                values = (
                    transaction_id or None, group_name,
                    per1, per2, per3, per4, per5, per6, per7, per8, per9,
                    dem1, dem2, dem3, dem4, dem5, dem6, dem7, dem8, dem9,
                    cred1, cred2, cred3, cred4, cred5, cred6,
                    normalised_fnt, geo_score, qsets_normalized_tat,
                    instance_scores, lambda_wt,
                    int(pred), float(prob)
                )

                cursor.execute(sql, values)
                conn.commit()
                cursor.close()
                conn.close()

                st.success("✅ Transaction saved to MySQL 'transactions' table!")

            except mysql.connector.Error as e:
                st.error(f"Database Error: {e}")