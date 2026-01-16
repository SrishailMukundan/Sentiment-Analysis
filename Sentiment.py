from gensim.models import Word2Vec
import numpy as np
import re
import pandas as pd


# ----------------------
# Dataset
# ----------------------
sentences = pd.read_csv('IMDB Dataset.csv', engine='python', on_bad_lines='skip')

# ----------------------
# Preprocessing
# ----------------------
def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text.split()

corpus = [tokenize(text) for text in sentences['review']]


# ----------------------
# Train Word2Vec
# ----------------------
model = Word2Vec(
    corpus,
    vector_size=50,
    window=4,
    min_count=5,   
    sg=1,
    workers=1,     
    epochs=5
)


# ----------------------
# Sentence vector
# ----------------------
def sentence_vector(tokens):
    vecs = [model.wv[w] for w in tokens if w in model.wv]
    if not vecs:
        return np.zeros(model.vector_size)
    return np.mean(vecs, axis=0)

X = np.array([sentence_vector(tokens) for tokens in corpus])
y = sentences['sentiment'].map({'positive': 1, 'negative': 0}).values

# Accuracy
def predict_label(sentence):
    v = sentence_vector(tokenize(sentence))
    return 1 if cosine(v, pos_vec) > cosine(v, neg_vec) else 0

# ----------------------
# Simple sentiment prototypes
# ----------------------
pos_vec = np.mean(X[y == 1], axis=0)
neg_vec = np.mean(X[y == 0], axis=0)

def cosine(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0
    return np.dot(a, b) / (na * nb)

def predict(sentence):
    v = sentence_vector(tokenize(sentence))
    return "positive" if cosine(v, pos_vec) > cosine(v, neg_vec) else "negative"

# ----------------------
# Try it
# ----------------------
tests = [
    "not bad, but could have been better",
    "painfully slow and boring",
    "Loved it so much!",
    "Definitely not a must watch",
    "Plot was cooking",
    "Just not worth it"
]

for t in tests:
    print(t, "→", predict(t))

correct = 0

for _, row in sentences.iterrows():
    text = row['review']
    true_label = 1 if row['sentiment'] == 'positive' else 0
    pred = predict_label(text)
    if pred == true_label:
        correct += 1

accuracy = correct / len(sentences)
print("Accuracy:", accuracy)
