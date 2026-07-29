import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ----------------------------
# Load Dataset
# ----------------------------

print("Loading Dataset...")

data = pd.read_csv("dataset/IMDB Dataset.csv")

print("Dataset Loaded Successfully!")
print(data.head())

# ----------------------------
# Input and Output
# ----------------------------

X = data["review"]
y = data["sentiment"]

# Convert labels into numbers

y = y.map({
    "positive": 1,
    "negative": 0
})

# ----------------------------
# Train Test Split
# ----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ----------------------------
# TF-IDF Vectorizer
# ----------------------------

print("Creating TF-IDF Features...")

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)

X_train_vector = vectorizer.fit_transform(X_train)
X_test_vector = vectorizer.transform(X_test)

# ----------------------------
# Train Model
# ----------------------------

print("Training Logistic Regression Model...")

model = LogisticRegression(
    max_iter=1000
)

model.fit(
    X_train_vector,
    y_train
)

# ----------------------------
# Prediction
# ----------------------------

predictions = model.predict(
    X_test_vector
)

# ----------------------------
# Evaluation
# ----------------------------

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\nAccuracy : ", accuracy)

print("\nClassification Report\n")

print(
    classification_report(
        y_test,
        predictions
    )
)

print("\nConfusion Matrix\n")

print(
    confusion_matrix(
        y_test,
        predictions
    )
)

# ----------------------------
# Save Model
# ----------------------------

with open(
    "sentiment_model.pkl",
    "wb"
) as file:

    pickle.dump(model, file)

with open(
    "tfidf_vectorizer.pkl",
    "wb"
) as file:

    pickle.dump(vectorizer, file)

print("\nModel Saved Successfully!")