
# ==========================================
# AMAZON PRODUCT REVIEW SENTIMENT ANALYSIS
# Week 3 Internship Project
# ==========================================

# STEP 1: Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

print("\n===================================")
print(" AMAZON REVIEW SENTIMENT ANALYSIS ")
print("===================================\n")


# STEP 2: Load Dataset

print("Loading Dataset...")

if os.path.exists("amazon_reviews.csv"):

    df = pd.read_csv("amazon_reviews.csv")

else:

    print("Dataset not found. Creating sample dataset.")

    data = {
        "review": [
            "This product is amazing",
            "Excellent quality",
            "I love this product",
            "Very useful product",
            "Amazing product",
            "Great quality",
            "Best product ever",
            "Very happy with purchase",
            "Fantastic product",
            "Good quality",
            "Very poor quality",
            "Waste of money",
            "I hate this product",
            "Very disappointed",
            "Bad quality",
            "Not worth the money",
            "Product stopped working",
            "Very bad experience",
            "Useless product",
            "I do not recommend this"
        ],

        "sentiment": [
            "positive", "positive", "positive", "positive",
            "positive", "positive", "positive", "positive",
            "positive", "positive",
            "negative", "negative", "negative", "negative",
            "negative", "negative", "negative", "negative",
            "negative", "negative"
        ]
    }

    df = pd.DataFrame(data)


# STEP 3: Check Dataset

print("\nDataset Preview:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())


# STEP 4: Prepare Dataset

text_column = next(
    (c for c in ["review", "reviewText", "text", "content"]
     if c in df.columns),
    None
)

if text_column is None:
    raise ValueError("Review text column not found!")

df = df.rename(columns={text_column: "review"})

df = df.dropna(subset=["review"]).copy()

df["review"] = df["review"].astype(str)

if "sentiment" not in df.columns:

    rating_column = next(
        (c for c in ["overall", "rating", "score", "stars"]
         if c in df.columns),
        None
    )

    if rating_column is None:
        raise ValueError("Dataset needs sentiment or rating column!")

    df[rating_column] = pd.to_numeric(
        df[rating_column], errors="coerce"
    )

    df = df.dropna(subset=[rating_column])

    df = df[df[rating_column] != 3].copy()

    df["sentiment"] = np.where(
        df[rating_column] >= 4,
        "positive",
        "negative"
    )

df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()

df = df[df["sentiment"].isin(["positive", "negative"])]

if df["sentiment"].nunique() != 2:
    raise ValueError("Dataset must contain both positive and negative reviews.")

print("\nSentiment Distribution:")
print(df["sentiment"].value_counts())


# STEP 5: Clean Review Text

def clean_text(text):

    text = text.lower()

    text = re.sub(r"<.*?>", " ", text)

    text = re.sub(r"http\S+|www\S+", " ", text)

    text = re.sub(r"[^a-z\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


df["cleaned_review"] = df["review"].apply(clean_text)

df = df[df["cleaned_review"] != ""]

print("\nText Cleaning Completed!")


# STEP 6: Visualize Sentiment Distribution

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="sentiment",
    hue="sentiment",
    palette="Set2",
    legend=False
)

plt.title("Amazon Review Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")

plt.tight_layout()
plt.savefig("sentiment_distribution.png")
plt.show()


# STEP 7: Separate Input and Output

X = df["cleaned_review"]

y = df["sentiment"]


# STEP 8: Split Training and Testing Data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# STEP 9: Convert Text into TF-IDF Features

tfidf = TfidfVectorizer(
    max_features=10000,
    stop_words="english",
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)

print("\nTF-IDF Feature Extraction Completed!")


# STEP 10: Train Machine Learning Model

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model.fit(X_train_tfidf, y_train)

print("\nModel Training Completed Successfully!")


# STEP 11: Predict Sentiment

y_pred = model.predict(X_test_tfidf)

print("\nPredicted Sentiments:")
print(y_pred)


# STEP 12: Evaluate Model

accuracy = accuracy_score(y_test, y_pred)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label="positive"
)

print("\n===================================")
print(" MODEL EVALUATION RESULTS ")
print("===================================")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("F1 Score:", round(f1, 4))

print("\nClassification Report:")

print(classification_report(y_test, y_pred))


# STEP 13: Confusion Matrix

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["negative", "positive"]
)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()


# STEP 14: Test New Reviews

def predict_sentiment(review):

    cleaned = clean_text(review)

    review_tfidf = tfidf.transform([cleaned])

    prediction = model.predict(review_tfidf)[0]

    probabilities = model.predict_proba(review_tfidf)[0]

    confidence = max(probabilities) * 100

    print("\nReview:", review)

    print("Predicted Sentiment:", prediction.upper())

    print("Confidence:", round(confidence, 2), "%")


print("\n===================================")
print(" TESTING NEW REVIEWS ")
print("===================================")

predict_sentiment(
    "This product is amazing and excellent"
)

predict_sentiment(
    "Very bad product and poor quality"
)


# STEP 15: Save Trained Models

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/amazon_sentiment_model.pkl"
)

joblib.dump(
    tfidf,
    "models/tfidf_vectorizer.pkl"
)

print("\nModels Saved Successfully!")


# STEP 16: Save Cleaned Dataset

df.to_csv(
    "cleaned_amazon_reviews.csv",
    index=False
)

print("\nCleaned Dataset Saved Successfully!")


# PROJECT COMPLETED

print("\n===================================")
print(" PROJECT COMPLETED SUCCESSFULLY! ")
print("===================================")
