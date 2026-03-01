import pandas as pd                      #For reading and processing CSV files
import matplotlib.pyplot as plt          #for plotting emotion distribution

import time                              #Measure training time

import tkinter as tk                     #For GUI app
from tkinter import messagebox           #For GUI alerts

from sklearn.model_selection import train_test_split
# from sklearn.model_selection -> From the machine-learning toolbox
# train_test_split -> tool that divides data into:
# training data (for learning)
# testing data (for exam)
# Ex: 10 HW questions -> 8 for practice and 2 for test

from sklearn.feature_extraction.text import TfidfVectorizer
# text -> Words and sentences
# Vectorizer -> changes words into numbers
# Computers understand numbers not words
# Ex: "I am happy" -> [0.1,0.9,0.0]

from sklearn.naive_bayes import MultinomialNB
# Naive Bayes > A smart math method for guessing
# MultinominalnB -> Best for word counting

from sklearn.linear_model import LogisticRegression
# It is used to teach the computer how to make smart YES/NO or choice decisions.
# In our project, it helps the computer guess the emotion of a sentence

#So, our program uses two brains:
# Naive Bayes -> Fast Guesser
# Logistic Regression -> Careful thinker
# then it averages their answers to get a better result

from sklearn.metrics import accuracy_score, confusion_matrix
# accuracy_score -> how correct the model is
# confusion_matrix -> shows mistakes in a table
# Example:
# Real Predicted


import joblib
# Saves trained brain to a file
# Loads it back later just like a progress in any game

import time
# Used to measure how lonng training takes

def load_dataset():
    path = input("CSV Path:").strip() # prompt user to enter dataset CSV file
    path = ''.join(ch for ch in path if ch.isprintable()) #Cleans path input
    #isprintable() --> \n, \t, emojis are not printable



    try:
        try:
            df = pd.read_csv(path) # Try reading with UTF-8
        except UnicodeDecodeError:
            df = pd.read_csv(path, econding='cp1252') # Fallback to cp1252
        df['Text'] = df['Text'].str.lower().str.replace(r'[^\w\s]','', regex=True) #Lowercase and clean text
        # r --> raw string --> read as it is
        # ^ --> not
        # \w Means: word characterIncludes:
        # a-z, A-Z, 0-9, _(underscore)
        #\s Means Any space like tab , space , newline
        df.columns = df.columns.str.strip()
        if not {'Text', "Emotion"}.issubset(df.columns):
            print("Need columns 'Text' & 'Emotion'.")
            return None
        print("Loaded:", df.shape, "sample:\n", df.head(2))
        return df
    except Exception as e:
        print(" Load error:", e)
        return None

#Takes the dtaset and explores (studies) it
# See how many examples of each emotions exist
# see Average sentence length
# draw a bar chart of emotions
# Understand if data is balanced or not
# This is called Data Exploration (EDA - Exploratory Data Analysis)
def explore_dataset(df):
    #Count how many times each emotion appears and display the result
    print("\nCounts:\n", df['Emotion'].value_counts())
    df['Len'] = df['Text'].str.len()
    print("\n Avg length:\n", df.groupby('Emotion')['Len'].mean())
    df['Emotion'].value_counts().plot(kind='bar')
    plt.title("Emotion Distribution")
    plt.xlabel("Emotion")
    plt.ylabel("count")
    plt.show()

#It does 2 Things:

def split_vectorize(df):
    X_train, X_text, y_train, y_test = train_test_split(
        df['Text'], df['Emotion'], test_size=0.2, random_state=67)
    vect =TfidfVectorizer(ngram_range=(1,2), stop_words='english',max_df=0.9,min_df=2)
    X_train_vec = vect.fit_transform(X_train)
    X_test_vec = vect.transform(X_text)
    print(f"\nVectorized: {X_train_vec.shape}")
    return X_train_vec, X_test_vec, y_train, y_test, vect

# fit --> Learn vocabulary from training data.

def train_model(X_train_vec,y_train):
    #X_train_vec -> Training data (numbers, not text)
    #y_train -> correct answers (emotions)
    # MultinominalNB = Navie Bayes model
    # alph=0.7 = smoothing parameter
    # Navie Bayes is a probability-based classifier
    # Alpha prevents problems with rare words.
    # If a word never appeared in training, probability becomes zero.
    # Alpha fixes that by adding a small value.
    # Giving every word a tiny chance, even if unseen.
    nb = MultinomialNB(alpha=0.7)
    # records the current time. To measure how long training session take.
    t0 = time.time()
    #fit(): learn from this data
    nb.fit(X_train_vec, y_train)
    print(f"NB trained in {time.time()-t0:.2f}s")
    lr = LogisticRegression(max_iter=200)
    t1 = time.time()
    lr.fit(X_train_vec, y_train)
    print(f"LR trained in {time.time()-t1:.2f}s")
    return nb, lr

# nb→ trained Naive Bayes model
# lr → trained Logistic Regression model
# X_test_vec → vectorized test features (Test data)
# y_test → actual labels for test data (Output)

def evaluate(nb, lr, X_test_vec, y_test):
    def report(name, model):
        preds = model.predict(X_test_vec)
        acc = accuracy_score(y_test, preds)
        print(f"\n {name} Acc: {acc:.2f}")
        print(confusion_matrix(y_test, preds))
    report("Naive Bayes", nb)
    report("logistic Reg", lr)
    proba_nb = nb.predict_proba(X_test_vec)
    proba_lr = lr.predict_proba(X_test_vec)
    proba_avg= (proba_nb + proba_lr)/2
    y_ens = nb.classes_[proba_avg.argmax(axis=1)]
    #argmax = finds the arguemnt with highest value
    acc_e = accuracy_score(y_test, y_ens)
    print(f"\n Enesemeble Acc: {acc_e:.2f}")
    print(confusion_matrix(y_test, y_ens))

def create_gui(nb, lr, vect):
    emoji= {'happy':'😊','sad':'😢','angry':'😠','surprise':'😲',
             'fear':'😨','love':'❤️','neutral':'😐'}
    def predict():
        txt = entry.get().strip().lower()
        if not txt:
            messagebox.showwarning("Input Error","Enter some text.")
            return
        vec = vect.transform([txt])
        p_nb = nb.predict_proba(vec)[0] # confidence and accuracy levels, 0 = first on the list
        p_lr = lr.predict_proba(vec)[0]
        p_avg = (p_nb + p_lr)/2
        idx = p_avg.argmax()
        label = nb.classes_[idx] # converts emotion number to emotion name
        conf = p_avg[idx]
        res.set(f"Emotion: {label} {emoji.get(label,'🙂')}  (Conf: {conf:.2f})")
    root = tk.Tk()
    root.title("Ensemble Emotion Predictor")
    tk.Label(root,text="Enter sentence:").pack(pady=5)
    entry=tk.Entry(root, width=50)
    entry.pack(pady=5)
    tk.Button(root,text="Predict",command=predict).pack(pady=5)
    res = tk.StringVar()
    tk.Label(root,textvariable=res,font=('Arial',14)).pack(pady=10)
    root.mainloop()

def save_model(nb, lr, vect):
    #saves models and vectoriser for future use.
    joblib.dump({'nb': nb, 'lr': lr,'vect': vect}, 'emotion_model.pk1')
    print(" Model and Vectorizer saved as emotion_model.pk1")

def load_model():
    # reload the saved modeland vectorizer
    print("Loading saved model")
    saved = joblib.load('emotion_model.pk1')
    print('Model loaded')
    return saved['nb'], saved['lr'],saved['vect']

df = load_dataset()
if df is not None:
    explore_dataset(df)
    Xtr, Xte, ytr, yte, vect = split_vectorize(df)
    nb_model, lr_model = train_model(Xtr, ytr)
    evaluate(nb_model,lr_model,Xte, yte)
    save_model(nb_model, lr_model, vect)
    create_gui(nb_model,lr_model, vect)