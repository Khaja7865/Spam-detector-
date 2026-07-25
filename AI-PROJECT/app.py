import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# 1. Web App Design Heading
st.set_page_config(
    page_title="Spam Detector AI", page_icon="🚨", layout="centered"
)

st.title("🚨 Spam Message Detector AI")
st.write(
    "Use this web app to instantly check whether any message is **Spam** (Fake) or **Normal** (Safe)."
)

# 2. Load the dataset and train the model (Caching makes it faster)
@st.cache_resource
def load_and_train_model():
    df = pd.read_csv("spam.csv", encoding="latin-1")
    df = df[["v1", "v2"]]
    df.columns = ["label", "message"]
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(df["message"])
    y = df["label_num"]

    model = MultinomialNB()
    model.fit(X, y)
    return vectorizer, model


vectorizer, model = load_and_train_model()

# 3. Text Area for User Input
user_message = st.text_area(
    "Enter your message here:",
    placeholder="Example: Congratulations! You won a free lottery...",
)

# 4. Check the message when the button is clicked
if st.button("Check Message"):
    if user_message.strip() == "":
        st.warning("Please enter a message!")
    else:
        # Make prediction
        new_X = vectorizer.transform([user_message])
        prediction = model.predict(new_X)

        # Display the result
        if prediction[0] == 1:
            st.error(
                "🚨 **Result: This is a SPAM (Fake) message!** Please be careful."
            )
        else:
            st.success(
                "✅ **Result: This is a SAFE and NORMAL message.**"
            )