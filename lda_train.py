import pandas as pd
import nltk
import pickle
import os
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from gensim import corpora, models

nltk.download("stopwords")
nltk.download("wordnet")

# Load dataset
df = pd.read_csv("data.csv")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    tokens = text.lower().split()
    tokens = [
        lemmatizer.lemmatize(w)
        for w in tokens
        if w.isalpha() and w not in stop_words
    ]
    return tokens

processed_texts = df["accident_text"].apply(preprocess)

dictionary = corpora.Dictionary(processed_texts)
corpus = [dictionary.doc2bow(text) for text in processed_texts]

# Train LDA with 5 clusters
lda_model = models.LdaModel(
    corpus=corpus,
    id2word=dictionary,
    num_topics=5,
    passes=20,
    random_state=42
)

# Save models
os.makedirs("models", exist_ok=True)
pickle.dump(lda_model, open("models/lda_model.pkl", "wb"))
pickle.dump(dictionary, open("models/dictionary.pkl", "wb"))

print("✅ Backend: LDA model trained with 5 accident clusters")
