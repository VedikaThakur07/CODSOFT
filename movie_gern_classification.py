# ==========================================================
# TASK 1: MOVIE GENRE CLASSIFICATION (SABSE AASAN CODE)
# ==========================================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

print("--- Nayi Shuruat! Movie Genre Task ---")

# Step 1: Dataset ko padhna
try:
    df = pd.read_csv("wiki_movie_plots_deduped.csv")
    print("Step 1: Dataset load ho gaya! Bahut badhiya!")
except FileNotFoundError:
    print("Galti: 'wiki_movie_plots_deduped.csv' file CODSOFT folder mein nahi mili.")
    exit()

# Step 2: Data ko saaf karna
df.dropna(subset=['Plot', 'Genre'], inplace=True)
df = df[df['Genre'] != 'unknown']
genre_counts = df['Genre'].value_counts()
single_movie_genres = genre_counts[genre_counts < 2].index
df = df[~df['Genre'].isin(single_movie_genres)]
print("Step 2: Data bilkul saaf ho gaya hai.")

# Step 3: Input (Plot) aur Output (Genre) ko alag karna
X = df['Plot']
y = df['Genre']

# Step 4: Data ko training aur testing mein baantna
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Step 3: Data training aur testing ke liye taiyaar.")

# Step 5: Text ko numbers mein badalna (LUNCHBOX WALA FIX)
# Humne pizza ko aur chota kar diya (3000)
print("Step 4: Ab movie ki kahani ko numbers mein badal rahe hain... ismein time lagega...")
tfidf = TfidfVectorizer(stop_words='english', max_features=3000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
print("Step 5: Kahani numbers mein badal gayi! Shabash!")

# Step 6: Model ko train karna
print("Step 6: Ab model seekhna shuru kar raha hai...")
model = LogisticRegression(max_iter=500)
model.fit(X_train_tfidf, y_train)
print("Step 7: Model ne seekh liya hai! Aap jeet gaye!")

# Step 7: Model ka test lena
y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)
print("\n-----------------------------------------")
print(f"Model ki FINAL ACCURACY: {accuracy * 100:.2f}%")
print("-----------------------------------------")

# Step 8: Model ko save karna
with open("genre_model_final.pkl", "wb") as f:
    pickle.dump(model, f)
with open("tfidf_vectorizer_final.pkl", "wb") as f:
    pickle.dump(tfidf, f)
print("\nStep 8: Final model save ho gaya hai. Task 1 Poora Hua!")
