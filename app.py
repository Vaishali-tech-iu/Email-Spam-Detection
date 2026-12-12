import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

st.set_page_config(page_title="Spam Detector", page_icon="📧")

st.title("📧 SMS Spam Detection System")
st.write("Machine Learning Based Spam Classification")

@st.cache_resource
def train_model():
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"

    data = pd.read_csv(
        url, sep="\t", header=None,
        names=["label", "message"]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        data["message"],
        data["label"],
        test_size=0.2,
        random_state=42,
        stratify=data["label"]
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, pos_label="spam"
        ),
        "Recall": recall_score(
            y_test, predictions, pos_label="spam"
        ),
        "F1 Score": f1_score(
            y_test, predictions, pos_label="spam"
        )
    }

    cm = confusion_matrix(
        y_test, predictions, labels=["ham", "spam"]
    )

    return model, metrics, cm

try:
    model, metrics, cm = train_model()

    st.success("Model trained successfully!")

    st.subheader("Model Evaluation")

    col1, col2 = st.columns(2)

    col1.metric("Accuracy", f"{metrics['Accuracy']*100:.2f}%")
    col2.metric("Precision", f"{metrics['Precision']*100:.2f}%")

    col3, col4 = st.columns(2)

    col3.metric("Recall", f"{metrics['Recall']*100:.2f}%")
    col4.metric("F1 Score", f"{metrics['F1 Score']*100:.2f}%")

    st.subheader("Confusion Matrix")

    fig, ax = plt.subplots()
    ax.imshow(cm, cmap="Blues")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Genuine", "Spam"])
    ax.set_yticklabels(["Genuine", "Spam"])

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Test Your Message")

    message = st.text_area("Enter your message:")

    if st.button("Check Message"):
        if message.strip():
            prediction = model.predict([message])[0]

            if prediction == "spam":
                st.error("⚠️ This message is SPAM!")
            else:
                st.success("✅ This message is GENUINE!")
        else:
            st.warning("Please enter a message.")

except Exception as e:
    st.error("Something went wrong.")
    st.caption(str(e))