from flask import Flask, render_template, request, jsonify

import pandas as pd
import re
import joblib

from scipy.sparse import hstack, csr_matrix


# =========================================
# CREATE FLASK APPLICATION
# =========================================

app = Flask(__name__)


# =========================================
# LOAD TRAINED MACHINE LEARNING MODEL
# =========================================

print("=========================================")
print("  PHISHING EMAIL DETECTION WEB APP")
print("=========================================")

print("\nLoading Machine Learning Files...")

model = joblib.load("phishing_model.pkl")

vectorizer = joblib.load("tfidf_vectorizer.pkl")

scaler = joblib.load("feature_scaler.pkl")

print("Model Loaded Successfully!")

print("Vectorizer Loaded Successfully!")

print("Scaler Loaded Successfully!")

print("Total Model Features:", model.n_features_in_)


# =========================================
# SUSPICIOUS KEYWORDS
# =========================================

suspicious_keywords = [
    "urgent",
    "verify",
    "password",
    "account",
    "click",
    "bank",
    "suspended",
    "immediately",
    "winner",
    "prize",
    "free",
    "offer",
    "confirm",
    "security",
    "login",
    "limited",
    "congratulations",
    "claim",
    "update",
    "payment"
]


# =========================================
# EXTRACT URLS
# =========================================

def extract_urls(text):

    return re.findall(
        r"http[s]?://\S+",
        text
    )


# =========================================
# COUNT SUSPICIOUS KEYWORDS
# =========================================

def count_keywords(text):

    text = text.lower()

    return sum(
        1 for word in suspicious_keywords
        if word in text
    )


# =========================================
# EXTRACT MANUAL FEATURES
# =========================================

def extract_features(data):

    data = data.copy()

    data["URL_Count"] = data["Email Text"].apply(
        lambda text: len(extract_urls(text))
    )

    data["Keyword_Count"] = data["Email Text"].apply(
        count_keywords
    )

    data["Email_Length"] = data["Email Text"].apply(
        len
    )

    return data


# =========================================
# FEATURE NAMES
# =========================================

feature_names = [
    "URL_Count",
    "Keyword_Count",
    "Email_Length"
]


# =========================================
# HOME PAGE ROUTE
# =========================================

@app.route("/")

def home():

    return render_template("index.html")


# =========================================
# EMAIL PREDICTION ROUTE
# =========================================

@app.route("/predict", methods=["POST"])

def predict():

    try:

        data = request.get_json(silent=True)

        if not isinstance(data, dict):

            return jsonify({
                "error": "Invalid request."
            }), 400

        email_text = data.get("email", "")

        if not isinstance(email_text, str):

            return jsonify({
                "error": "Email must be text."
            }), 400

        if not email_text.strip():

            return jsonify({
                "error": "Please enter email content."
            }), 400

        # CREATE EMAIL DATAFRAME

        email_data = pd.DataFrame({
            "Email Text": [email_text]
        })


        # TF-IDF TEXT FEATURES

        email_tfidf = vectorizer.transform(
            email_data["Email Text"]
        )


        # MANUAL FEATURES

        email_manual = extract_features(
            email_data
        )[feature_names]


        # SCALE MANUAL FEATURES

        email_scaled = scaler.transform(
            email_manual
        )


        # COMBINE ALL FEATURES

        email_combined = hstack(
            [
                email_tfidf,
                csr_matrix(email_scaled)
            ],
            format="csr"
        )


        # MACHINE LEARNING PREDICTION

        prediction = model.predict(
            email_combined
        )[0]


        # PROBABILITY SCORES

        probabilities = model.predict_proba(
            email_combined
        )[0]

        scores = dict(
            zip(
                model.classes_,
                probabilities
            )
        )

        phishing_probability = float(
            scores["Phishing Email"] * 100
        )

        safe_probability = float(
            scores["Safe Email"] * 100
        )


        # SECURITY MESSAGE

        if prediction == "Phishing Email":

            message = (
                "WARNING: Potential phishing email! "
                "Do not click suspicious links or "
                "share passwords or personal details."
            )

        else:

            message = (
                "The model classified this email as safe. "
                "Always verify the sender before trusting it."
            )


        # SEND RESULT TO WEBSITE

        return jsonify({

            "prediction": prediction,

            "phishing_probability": round(
                phishing_probability,
                2
            ),

            "safe_probability": round(
                safe_probability,
                2
            ),

            "url_count": int(
                email_manual["URL_Count"].iloc[0]
            ),

            "keyword_count": int(
                email_manual["Keyword_Count"].iloc[0]
            ),

            "email_length": int(
                email_manual["Email_Length"].iloc[0]
            ),

            "message": message

        })


    except Exception:

        app.logger.exception("Prediction error")

        return jsonify({
            "error": "Unable to analyze email."
        }), 500


# =========================================
# RUN FLASK SERVER
# =========================================

if __name__ == "__main__":

    print("\n=========================================")

    print("Starting Flask Web Server...")

    print("Open: http://127.0.0.1:5000")

    print("=========================================\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )