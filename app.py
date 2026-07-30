import joblib
import gradio as gr
import re
import string
import nltk
from nltk.corpus import stopwords

# ---------------------------
# Load saved model + vectorizer
# ---------------------------
model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# download NLTK stopwords if not already downloaded
nltk.download("stopwords")
stop_words = set(stopwords.words('english'))

# ---------------------------
# Preprocessing function
# ---------------------------

def preprocess(text):
    # Step 1: Handling missing values
    if not isinstance(text, str):
        return ""
    # Step 2: lowercase
    text = text.lower()
    # Step 3: remove punctuation
    text = text.translate(str.maketrans('','',string.punctuation))
    # Step 4 & 5: tokenize and remove stopwords
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    # Step 6: return joined string
    return ' '.join(tokens)

# ---------------------------
# Prediction function
# ---------------------------
def predict_sentiment(review):
    cleaned_review = preprocess(review)
    vectorized = vectorizer.transform([cleaned_review])
    prediction = model.predict(vectorized)[0]
    probabilities = model.predict_proba(vectorized)[0]
    confidence = dict(zip(model.classes_, probabilities))
    return prediction, confidence

# ---------------------------
# Gradio Interface
# ---------------------------
demo = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(
        lines=4,
        label="Enter a product review here..."
    ),
    outputs=[
        gr.Textbox(label="Predicted Sentiment"),
        gr.Label(label="Confidence")
    ],
    title="Amazon Review Sentiment Analysis",
    examples=[
        ["This product is amazing! The quality exceeded my expectations and I highly recommend it."],
        ["Terrible app. It crashes every time I open it."]
    ]
)

if __name__ == "__main__":
    demo.launch(share=True) 
