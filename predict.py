
# ==========================================
# AMAZON REVIEW SENTIMENT PREDICTION
# ==========================================

import joblib
import re

# Load trained model
model = joblib.load("models/amazon_sentiment_model.pkl")

# Load TF-IDF vectorizer
tfidf = joblib.load("models/tfidf_vectorizer.pkl")


# Text cleaning function
def clean_text(text):

    text = text.lower()

    text = re.sub(r"[^a-z\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# Sentiment prediction function
def predict_sentiment(review):

    cleaned_review = clean_text(review)

    review_vector = tfidf.transform([cleaned_review])

    prediction = model.predict(review_vector)[0]

    probability = model.predict_proba(review_vector)[0]

    confidence = max(probability) * 100

    print("\nReview:", review)

    print("Predicted Sentiment:", prediction.upper())

    print("Confidence:", round(confidence, 2), "%")


# Main program
print("================================")
print(" AMAZON REVIEW SENTIMENT SYSTEM")
print("================================")

while True:

    review = input("\nEnter your product review (or type exit): ")

    if review.lower() == "exit":
        print("Thank you for using the system!")
        break

    if not review.strip():
        print("Please enter a valid review.")
        continue

    predict_sentiment(review)
