import streamlit as st
import pickle
import numpy as np

# -------------------------------------
# Page Configuration
# -------------------------------------

st.set_page_config(
    page_title="Movie Sentiment Analysis",
    page_icon="🎬",
    layout="wide"
)

# -------------------------------------
# Custom CSS
# -------------------------------------

st.markdown("""
<style>

.main{
    padding:20px;
}

.title{
    text-align:center;
    color:#1E88E5;
}

.result{
    padding:15px;
    border-radius:10px;
    background-color:#f0f2f6;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------------
# Load Model
# -------------------------------------

@st.cache_resource
def load_files():

    with open("sentiment_model.pkl","rb") as file:
        model = pickle.load(file)

    with open("tfidf_vectorizer.pkl","rb") as file:
        vectorizer = pickle.load(file)

    return model, vectorizer


model, vectorizer = load_files()

# -------------------------------------
# Sidebar
# -------------------------------------

st.sidebar.title("🎬 About Project")

st.sidebar.write("""
Movie Sentiment Analysis using

• IMDb 50K Dataset

• TF-IDF Vectorizer

• Logistic Regression

The application predicts whether a movie review is Positive or Negative.
""")

st.sidebar.markdown("---")

st.sidebar.write("Developed using")

st.sidebar.write("✅ Python")

st.sidebar.write("✅ Streamlit")

st.sidebar.write("✅ Scikit-Learn")

st.sidebar.write("✅ Machine Learning")

# -------------------------------------
# Title
# -------------------------------------

st.markdown(
"<h1 class='title'>🎬 Movie Sentiment Analysis</h1>",
unsafe_allow_html=True
)

st.write(
"Enter a movie review below and click **Predict Sentiment**."
)

st.divider()

# -------------------------------------
# Example Reviews
# -------------------------------------

with st.expander("📌 Example Reviews"):

    st.write("😊 Positive")

    st.code(
        "This movie was absolutely amazing. "
        "The acting, music and story were fantastic."
    )

    st.write("😞 Negative")

    st.code(
        "Worst movie I have ever watched. "
        "The plot was boring and the acting was terrible."
    )

# -------------------------------------
# User Input
# -------------------------------------

review = st.text_area(
    "✍ Enter Movie Review",
    height=220,
    placeholder="Type your movie review here..."
)

# -------------------------------------
# Predict
# -------------------------------------

if st.button("🔍 Predict Sentiment"):

    if review.strip() == "":

        st.warning("Please enter a movie review.")

    else:

        with st.spinner("Analyzing Review..."):

            review_vector = vectorizer.transform([review])

            prediction = model.predict(review_vector)[0]

            probability = model.predict_proba(review_vector)

            confidence = np.max(probability) * 100

        st.divider()

        # -------------------------------
        # Result
        # -------------------------------

        if prediction == 1:

            st.success("😊 Positive Review")

        else:

            st.error("😞 Negative Review")

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

        st.progress(float(confidence/100))

        st.divider()

        # -------------------------------
        # Statistics
        # -------------------------------

        col1,col2,col3 = st.columns(3)

        with col1:

            st.metric(
                "Words",
                len(review.split())
            )

        with col2:

            st.metric(
                "Characters",
                len(review)
            )

        with col3:

            st.metric(
                "Lines",
                len(review.splitlines())
            )

        st.divider()

        # -------------------------------
        # Probability
        # -------------------------------

        st.subheader("Prediction Probability")

        st.write(
            f"Positive : {probability[0][1]*100:.2f}%"
        )

        st.progress(float(probability[0][1]))

        st.write(
            f"Negative : {probability[0][0]*100:.2f}%"
        )

        st.progress(float(probability[0][0]))

        st.divider()

        # -------------------------------
        # Download Report
        # -------------------------------

        result = "Positive" if prediction==1 else "Negative"

        report = f"""
Movie Sentiment Analysis Report

Prediction : {result}

Confidence : {confidence:.2f}%

Words : {len(review.split())}

Characters : {len(review)}
"""

        st.download_button(

            "📥 Download Report",

            report,

            file_name="sentiment_report.txt"

        )

st.divider()

st.caption(
"Movie Sentiment Analysis using IMDb Dataset, TF-IDF and Logistic Regression"
)