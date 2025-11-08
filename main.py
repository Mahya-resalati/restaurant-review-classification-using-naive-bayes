# Importing libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import nltk
import re
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from nltk.corpus import stopwords

# Importing dataset
data = pd.read_csv("Restaurant_Reviews.tsv", sep='\t', quoting=3)

# Cleaning the dataset
corpus = []
ps = PorterStemmer()

for i in range(len(data)):
    review = re.sub('[^a-zA-Z]', ' ', data['Review'][i])
    review = review.lower()
    review = review.split()
    review = [ps.stem(word) for word in review if word not in stopwords.words('english')]
    review = " ".join(review)

    corpus.append(review)

# Creating the bag of words model
cv = CountVectorizer(max_features=1500)
x = cv.fit_transform(corpus).toarray()
y = data.iloc[:, 1].values

# Splitting the dataset to training set and test set
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.20, random_state=0)

# Creating the naive bayes model
classifier = GaussianNB()

# Training the model
classifier.fit(x_train, y_train)

# Predicting test set results
y_pred = classifier.predict(x_test)

# Printing Evaluation metrics of the test set results
print(f"Accuracy : {accuracy_score(y_test, y_pred)}\n")
print("Confusion matrix :")
print(confusion_matrix(y_test, y_pred))
print("\nClassification report : ")
print(classification_report(y_test, y_pred))

# Testing the model with new inputs
test1 = ["great restaurant"]
test1 = cv.transform(test1).toarray()
print(f"test 1 result : {classifier.predict(test1)}")

test2 = ["I hate this restaurant"]
test2 = cv.transform(test2).toarray()
print(f"test 2 result : {classifier.predict(test2)}")
