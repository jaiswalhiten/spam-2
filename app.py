import streamlit as st
import pandas as pd
import re
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(
    page_title="Spam Email Detection",
    page_icon="📧",
    layout="wide"
)

st.title("📧 AI-Powered Spam Email Detection")
st.write("Detect whether an email is **Spam** or **Ham (Not Spam)** using Machine Learning.")

DATA_FILE = "email_text.csv"

@st.cache_resource
def train_models():
    # Load dataset
    df = pd.read_csv(DATA_FILE)

    # Clean text
    def clean_text(text):
        text = str(text).lower()
        text = re.sub(r"http\S+|www\S+", " ", text)
        text = re.sub(r"\S+@\S+", " ", text)
        text = re.sub(r"\d+", " ", text)
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"\s+", " ", text).strip()
        return text

    df["clean_text"] = df["text"].apply(clean_text)

    # Split data
    X = df["clean_text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # TF-IDF
    tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    # Train models
    nb_model = MultinomialNB()
    nb_model.fit(X_train_tfidf, y_train)

    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train_tfidf, y_train)

    svm_model = LinearSVC()
    svm_model.fit(X_train_tfidf, y_train)

    rf_model = RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    )
    rf_model.fit(X_train_tfidf, y_train)

    models = {
        "Multinomial Naive Bayes": nb_model,
        "Logistic Regression": lr_model,
        "Linear SVM": svm_model,
        "Random Forest": rf_model
    }

    results = []
    for name, model in models.items():
        predictions = model.predict(X_test_tfidf)
        results.append({
            "Model": name,
            "Accuracy (%)": round(accuracy_score(y_test, predictions) * 100, 2)
        })

    return df, tfidf, svm_model, models, pd.DataFrame(results), clean_text


try:
    with st.spinner("Loading dataset and training models..."):
        df, tfidf, svm_model, models, results_df, clean_text = train_models()

    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["Spam Detector", "Model Performance", "Dataset Information"]
    )

    # PAGE 1: Spam Detector
    if page == "Spam Detector":
        st.subheader("🔍 Check an Email")

        email = st.text_area(
            "Enter the email message:",
            height=200,
            placeholder="Paste or type an email here..."
        )

        if st.button("Predict Email", type="primary"):
            if email.strip():
                cleaned_email = clean_text(email)
                email_tfidf = tfidf.transform([cleaned_email])
                prediction = svm_model.predict(email_tfidf)[0]

                if prediction == 1:
                    st.error("🚨 Prediction: SPAM EMAIL")
                else:
                    st.success("✅ Prediction: HAM (NOT SPAM)")
            else:
                st.warning("Please enter an email message first.")

        st.divider()
        st.subheader("Example Emails")

        examples = [
            "Congratulations! You have won a free iPhone. Click here to claim your prize now!",
            "Hi, please submit the project report before tomorrow's meeting.",
            "URGENT! You have won 50000 rupees. Click the link immediately!",
            "Hello, your order has been shipped and will arrive tomorrow."
        ]

        for i, example in enumerate(examples, 1):
            with st.expander(f"Example {i}"):
                st.write(example)
                if st.button(f"Test Example {i}", key=f"example_{i}"):
                    cleaned_email = clean_text(example)
                    email_tfidf = tfidf.transform([cleaned_email])
                    prediction = svm_model.predict(email_tfidf)[0]

                    if prediction == 1:
                        st.error("🚨 SPAM EMAIL")
                    else:
                        st.success("✅ HAM (NOT SPAM)")

    # PAGE 2: Model Performance
    elif page == "Model Performance":
        st.subheader("📊 Model Performance Comparison")

        st.dataframe(results_df, use_container_width=True)

        st.bar_chart(
            results_df.set_index("Model")["Accuracy (%)"]
        )

        selected_model = st.selectbox(
            "View detailed classification report:",
            list(models.keys())
        )

        X = df["clean_text"]
        y = df["label"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        X_test_tfidf = tfidf.transform(X_test)
        predictions = models[selected_model].predict(X_test_tfidf)

        report = classification_report(y_test, predictions)
        st.text(report)

        st.info("Final model used for email prediction: Linear SVM")

    # PAGE 3: Dataset Information
    elif page == "Dataset Information":
        st.subheader("📁 Dataset Information")

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Emails", len(df))
        col2.metric("Ham Emails", int((df["label"] == 0).sum()))
        col3.metric("Spam Emails", int((df["label"] == 1).sum()))

        st.subheader("Dataset Preview")
        st.dataframe(df[["text", "label", "clean_text"]].head(10), use_container_width=True)

        st.subheader("Email Category Distribution")
        chart_data = df["label"].map({
            0: "Ham (Not Spam)",
            1: "Spam"
        }).value_counts()
        st.bar_chart(chart_data)

except FileNotFoundError:
    st.error("❌ Dataset file 'email_text.csv' was not found.")
    st.info("Put email_text.csv in the same folder as app.py.")

except Exception as e:
    st.error(f"An error occurred: {e}")
