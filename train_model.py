import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB

data = pd.read_csv("dataset/resumes.csv")

X = data["Resume"]
y = data["Category"]

vectorizer = TfidfVectorizer()

X_vector = vectorizer.fit_transform(X)

lr = LogisticRegression()
lr.fit(X_vector, y)

rf = RandomForestClassifier()
rf.fit(X_vector, y)

nb = MultinomialNB()
nb.fit(X_vector, y)

joblib.dump(vectorizer, "models/tfidf.pkl")
joblib.dump(lr, "models/logistic_model.pkl")
joblib.dump(rf, "models/randomforest_model.pkl")
joblib.dump(nb, "models/naivebayes_model.pkl")

print("All Models Trained Successfully")