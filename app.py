from flask import Flask, render_template, request
import pandas as pd
import nltk
import re

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK data
nltk.download('stopwords')

app = Flask(__name__)

# Load FAQ dataset
faq = pd.read_csv("faq.csv")

# Initialize stopwords
stop_words = set(stopwords.words("english"))

# Text preprocessing function
def preprocess(text):
    text = text.lower()
    words = re.findall(r'\b\w+\b', text)
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# Preprocess all FAQ questions
faq["Processed"] = faq["Question"].apply(preprocess)

# Create TF-IDF vectors
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(faq["Processed"])

# Chatbot function
def chatbot(user_input):
    processed = preprocess(user_input)

    user_vector = vectorizer.transform([processed])

    similarity = cosine_similarity(user_vector, X)

    best_match_index = similarity.argmax()

    score = similarity[0][best_match_index]

    # Minimum similarity threshold
    if score < 0.25:
        return "Sorry, I couldn't understand your question. Please try asking in a different way."

    return faq.iloc[best_match_index]["Answer"]


# Home page
@app.route("/", methods=["GET", "POST"])
def home():

    answer = ""
    question = ""

    if request.method == "POST":
        question = request.form["question"]
        answer = chatbot(question)

    return render_template(
        "index.html",
        answer=answer,
        question=question
    )


# Run Flask App
if __name__ == "__main__":
    app.run(debug=True)