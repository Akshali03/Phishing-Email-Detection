import pandas as pd
import re
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.sparse import hstack, csr_matrix

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


print("=============================================")
print("    PHISHING EMAIL DETECTION MODEL")
print("=============================================")


# STEP 1: LOAD DATASET

df = pd.read_csv("Phishing_Email.csv")

print("\n--- Dataset Information ---")
print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

print("\n--- Column Names ---")
print(df.columns.tolist())

print("\n--- Missing Values ---")
print(df.isnull().sum())


# STEP 2: DATA CLEANING

df = df.dropna(subset=["Email Text"]).copy()

df["Email Text"] = df["Email Text"].astype(str)

df = df.drop_duplicates(subset=["Email Text"])

df = df.reset_index(drop=True)

print("\n--- After Cleaning ---")
print("Total Emails:", len(df))

print("\n--- Email Categories ---")
print(df["Email Type"].value_counts())


# STEP 3: FEATURE EXTRACTION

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


def extract_urls(text):
    return re.findall(r"http[s]?://\S+", text)


def count_keywords(text):

    text = text.lower()

    return sum(
        1 for word in suspicious_keywords
        if word in text
    )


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


df = extract_features(df)

feature_names = [
    "URL_Count",
    "Keyword_Count",
    "Email_Length"
]

print("\n--- Feature Extraction ---")

print(df[feature_names].head(10))

print("\n--- Average Features by Category ---")

print(
    df.groupby("Email Type")[feature_names].mean()
)


# STEP 4: TRAIN TEST SPLIT

X = df["Email Text"]
y = df["Email Type"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n--- Train Test Split ---")

print("Total Emails:", len(X))
print("Training Emails:", len(X_train))
print("Testing Emails:", len(X_test))

print("\n--- Training Categories ---")
print(y_train.value_counts())

print("\n--- Testing Categories ---")
print(y_test.value_counts())


# STEP 5: TF-IDF VECTORIZATION

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)

X_test_tfidf = vectorizer.transform(X_test)

print("\n--- TF-IDF Feature Extraction ---")

print("Training Matrix Shape:", X_train_tfidf.shape)

print("Testing Matrix Shape:", X_test_tfidf.shape)

print(
    "Vocabulary Size:",
    len(vectorizer.get_feature_names_out())
)


# STEP 6: MANUAL FEATURES

train_features = extract_features(
    X_train.to_frame()
)[feature_names]

test_features = extract_features(
    X_test.to_frame()
)[feature_names]

scaler = StandardScaler()

X_train_manual = scaler.fit_transform(
    train_features
)

X_test_manual = scaler.transform(
    test_features
)

print("\n--- Manual Features ---")

print("Feature Names:", feature_names)

print(
    "Training Manual Features:",
    X_train_manual.shape
)

print(
    "Testing Manual Features:",
    X_test_manual.shape
)


# STEP 7: COMBINE ALL FEATURES

X_train_combined = hstack(
    [
        X_train_tfidf,
        csr_matrix(X_train_manual)
    ],
    format="csr"
)

X_test_combined = hstack(
    [
        X_test_tfidf,
        csr_matrix(X_test_manual)
    ],
    format="csr"
)

print("\n--- Combined Features ---")

print(
    "Final Training Shape:",
    X_train_combined.shape
)

print(
    "Final Testing Shape:",
    X_test_combined.shape
)

print(
    "Total Features:",
    X_train_combined.shape[1]
)


# STEP 8: MODEL TRAINING

print("\n--- Machine Learning Model ---")

print("Algorithm: Logistic Regression")

print("Training Started...")

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(
    X_train_combined,
    y_train
)

print("\n=============================================")
print("MODEL TRAINING SUCCESSFULLY COMPLETED!")
print("=============================================")

print("\n--- Model Information ---")

print("Algorithm:", type(model).__name__)

print("Trained Features:", model.n_features_in_)

print("Model Classes:", model.classes_)

print("Training Samples:", X_train_combined.shape[0])

print("Testing Samples:", X_test_combined.shape[0])


# STEP 9: MODEL EVALUATION

print("\n--- Model Evaluation ---")

print("Testing Started...")

y_pred = model.predict(X_test_combined)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label="Phishing Email"
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label="Phishing Email"
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label="Phishing Email"
)

correct_predictions = (y_test == y_pred).sum()

wrong_predictions = (y_test != y_pred).sum()

print("\n--- Prediction Results ---")

print("Total Test Emails:", len(y_test))

print("Correct Predictions:", correct_predictions)

print("Wrong Predictions:", wrong_predictions)

print("\n--- Performance Metrics ---")

print(f"Accuracy  : {accuracy * 100:.2f}%")

print(f"Precision : {precision * 100:.2f}%")

print(f"Recall    : {recall * 100:.2f}%")

print(f"F1 Score  : {f1 * 100:.2f}%")

print("\n--- Classification Report ---")

print(
    classification_report(
        y_test,
        y_pred,
        digits=4
    )
)


# STEP 10: CONFUSION MATRIX

print("\n--- Confusion Matrix ---")

labels = [
    "Safe Email",
    "Phishing Email"
]

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print(cm)

print("\n--- Detailed Confusion Matrix ---")

print("Safe correctly detected:", cm[0][0])

print(
    "Safe incorrectly detected as Phishing:",
    cm[0][1]
)

print(
    "Phishing incorrectly detected as Safe:",
    cm[1][0]
)

print("Phishing correctly detected:", cm[1][1])


# CONFUSION MATRIX GRAPH

print("\nGenerating Confusion Matrix Graph...")

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels,
    annot_kws={"size": 18}
)

plt.title(
    "Phishing Email Detection - Confusion Matrix",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Predicted Label", fontsize=12)

plt.ylabel("Actual Label", fontsize=12)

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Graph Saved: confusion_matrix.png")


# STEP 11: CUSTOM EMAIL PREDICTION

def predict_email(email_text):

    email_data = pd.DataFrame({
        "Email Text": [email_text]
    })

    email_tfidf = vectorizer.transform(
        email_data["Email Text"]
    )

    email_manual = extract_features(
        email_data
    )[feature_names]

    email_scaled = scaler.transform(
        email_manual
    )

    email_combined = hstack(
        [
            email_tfidf,
            csr_matrix(email_scaled)
        ],
        format="csr"
    )

    prediction = model.predict(
        email_combined
    )[0]

    probabilities = model.predict_proba(
        email_combined
    )[0]

    print("\n=============================================")
    print("         EMAIL PREDICTION RESULT")
    print("=============================================")

    print("\nEmail Text:")
    print(email_text)

    print("\n--- Extracted Features ---")

    print(
        "URL Count:",
        email_manual["URL_Count"].iloc[0]
    )

    print(
        "Keyword Count:",
        email_manual["Keyword_Count"].iloc[0]
    )

    print(
        "Email Length:",
        email_manual["Email_Length"].iloc[0]
    )

    print("\n--- Model Prediction ---")

    print("Prediction:", prediction)

    print("\n--- Probability Scores ---")

    for label, probability in zip(
        model.classes_,
        probabilities
    ):

        print(
            f"{label}: {probability * 100:.2f}%"
        )

    print("\n--- Final Decision ---")

    if prediction == "Phishing Email":

        print("WARNING: POTENTIAL PHISHING EMAIL!")

        print("Do not click suspicious links.")

        print("Do not share passwords or personal details.")

    else:

        print("Model Prediction: SAFE EMAIL")

        print("Always verify the sender before trusting it.")

    print("\n=============================================")

    return prediction, probabilities


# SAMPLE EMAIL 1

email1 = (
    "URGENT! Your bank account is suspended. "
    "Click here to verify your password immediately. "
    "https://example.com"
)

predict_email(email1)


# SAMPLE EMAIL 2

email2 = (
    "Hello, please find attached the meeting notes "
    "from today's project discussion. "
    "Our next meeting is scheduled for Monday. "
    "Thank you."
)

predict_email(email2)


# SAMPLE EMAIL 3

email3 = (
    "Congratulations! You have won a free prize. "
    "Claim your reward immediately by clicking "
    "the link below and confirm your account. "
    "https://example.com"
)

predict_email(email3)


# =============================================
# STEP 12: SAVE TRAINED MODEL
# =============================================

print("\n--- Saving Machine Learning Model ---")

joblib.dump(
    model,
    "phishing_model.pkl"
)

print("Model Saved: phishing_model.pkl")

joblib.dump(
    vectorizer,
    "tfidf_vectorizer.pkl"
)

print("Vectorizer Saved: tfidf_vectorizer.pkl")

joblib.dump(
    scaler,
    "feature_scaler.pkl"
)

print("Scaler Saved: feature_scaler.pkl")


# VERIFY SAVED MODEL

print("\n--- Loading Saved Model ---")

loaded_model = joblib.load(
    "phishing_model.pkl"
)

loaded_vectorizer = joblib.load(
    "tfidf_vectorizer.pkl"
)

loaded_scaler = joblib.load(
    "feature_scaler.pkl"
)

print("Model Loaded Successfully!")

print("Vectorizer Loaded Successfully!")

print("Scaler Loaded Successfully!")

print(
    "Loaded Model Features:",
    loaded_model.n_features_in_
)


# VERIFY PREDICTION USING SAVED FILES

print("\n--- Saved Model Prediction Test ---")

test_email = (
    "URGENT! Verify your bank account "
    "and password immediately."
)

test_data = pd.DataFrame({
    "Email Text": [test_email]
})

test_tfidf = loaded_vectorizer.transform(
    test_data["Email Text"]
)

test_manual = extract_features(
    test_data
)[feature_names]

test_scaled = loaded_scaler.transform(
    test_manual
)

test_combined = hstack(
    [
        test_tfidf,
        csr_matrix(test_scaled)
    ],
    format="csr"
)

test_prediction = loaded_model.predict(
    test_combined
)[0]

print("Test Email:", test_email)

print("Prediction:", test_prediction)

print("\n=============================================")
print("MODEL SAVING SUCCESSFULLY COMPLETED!")
print("=============================================")


# FINAL RESULT

print("\n=============================================")
print("FINAL PROJECT MODEL SUMMARY")
print("=============================================")

print("Algorithm: Logistic Regression")

print("Dataset Size:", len(df))

print("Training Emails:", len(X_train))

print("Testing Emails:", len(X_test))

print("Total Features:", model.n_features_in_)

print(f"Accuracy: {accuracy * 100:.2f}%")

print(f"Precision: {precision * 100:.2f}%")

print(f"Recall: {recall * 100:.2f}%")

print(f"F1 Score: {f1 * 100:.2f}%")

print("\nSaved Files:")

print("1. phishing_model.pkl")

print("2. tfidf_vectorizer.pkl")

print("3. feature_scaler.pkl")

print("4. confusion_matrix.png")

print("\nReady for Flask Website Development!")

print("=============================================")