# 🎬 Movie Sentiment Analysis using Machine Learning

A Machine Learning web application that predicts whether a movie review is **Positive 😊** or **Negative 😞** using **Natural Language Processing (NLP)** and **Logistic Regression**.

The application is built using the **IMDb 50K Movie Reviews Dataset** and deployed with **Streamlit**.

---

# 📌 Project Overview

Movie reviews contain valuable opinions about films. Manually analysing thousands of reviews is time-consuming and inefficient.

This project uses **Natural Language Processing (NLP)** techniques to automatically classify movie reviews into **Positive** or **Negative** sentiments.

The model is trained on the **IMDb Large Movie Review Dataset**, containing **50,000 labelled movie reviews**.

---

# 🚀 Features

- 🎬 Movie Review Sentiment Prediction
- 😊 Positive & Negative Classification
- 📊 Prediction Confidence Score
- 📈 Probability Visualization
- 📝 Word Count
- 🔤 Character Count
- 📋 Example Reviews
- 📥 Download Prediction Report
- 🎨 Interactive Streamlit User Interface
- ⚡ Fast Predictions

---

# 📂 Project Structure

Movie-Sentiment-Analysis/

├── dataset/

│ └── IMDB Dataset.csv

├── app.py

├── train_model.py

├── sentiment_model.pkl

├── tfidf_vectorizer.pkl

├── requirements.txt

├── README.md

└── screenshots/

---

# 🛠 Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-Learn
- Logistic Regression
- TF-IDF Vectorizer
- Pickle

---

# 📊 Dataset

Dataset Name:

IMDb Large Movie Review Dataset

Total Reviews:

50,000

Training Reviews:

40,000

Testing Reviews:

10,000

Classes:

- Positive
- Negative

---

# ⚙️ Machine Learning Workflow

IMDb Dataset

↓

Load Dataset

↓

Data Preprocessing

↓

TF-IDF Vectorization

↓

Train-Test Split

↓

Logistic Regression Model

↓

Model Evaluation

↓

Save Model (.pkl)

↓

Deploy using Streamlit

---

# 🧠 Machine Learning Algorithm

## Logistic Regression

Logistic Regression is a supervised machine learning algorithm used for binary classification problems.

In this project, it predicts whether a movie review is:

- Positive
- Negative

---

# 📖 Natural Language Processing Techniques

The project uses the following NLP techniques:

- Text Cleaning
- Tokenization
- TF-IDF Vectorization
- Feature Extraction

---

# 📈 Model Performance

Algorithm:

Logistic Regression

Feature Extraction:

TF-IDF Vectorizer

Expected Accuracy:

88% – 91%

---

# ▶️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Movie-Sentiment-Analysis.git
```

Move into the project directory

```bash
cd Movie-Sentiment-Analysis
```

Install the required libraries

```bash
pip install -r requirements.txt
```

---

# ▶️ Train the Model

```bash
python train_model.py
```

This generates:

- sentiment_model.pkl
- tfidf_vectorizer.pkl

---

# ▶️ Run the Application

```bash
streamlit run app.py
```

---

# 💻 User Interface

The application provides:

- Upload-free text input
- Instant sentiment prediction
- Confidence score
- Prediction probability
- Statistics
- Downloadable prediction report

---

# 📷 Screenshots

Add screenshots of:

- Home Page
- Prediction Page
- Positive Prediction
- Negative Prediction

inside the **screenshots** folder.

---

# 📌 Future Improvements

- ⭐ Multi-class Sentiment Analysis
- 🌍 Multi-language Support
- 🤖 BERT Model
- 🧠 LSTM Model
- 🎤 Voice Review Analysis
- 📂 CSV File Prediction
- 📊 Dashboard Analytics
- ☁️ Cloud Deployment

---

# 👨‍💻 Author

**Manish Kumar**

Artificial Intelligence & Machine Learning Student

---

# 📜 License

This project is developed for educational and learning purposes.