# ==========================================================
# TASK 2: CREDIT CARD FRAUD DETECTION
# ==========================================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import pickle

print("--- Task 2 Shuru! Credit Card Fraud Detection ---")

# Step 1: Dataset ko padhna
try:
    df = pd.read_csv("creditcard.csv")
    print("Step 1: Dataset load ho gaya!")
except FileNotFoundError:
    print("Galti: 'creditcard.csv' file CODSOFT folder mein nahi mili.")
    exit()

# Step 2: Input (X) aur Output (y) ko alag karna
# 'Class' 1 matlab fraud, 0 matlab theek transaction
X = df.drop('Class', axis=1)
y = df['Class']
print("Step 2: Data taiyaar ho gaya.")

# Step 3: Data ko training aur testing mein baantna
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Step 3: Data training aur testing ke liye taiyaar.")

# Step 4: Model ko train karna
# Yeh model fraud pakadne mein mahir hai
print("Step 4: Model seekhna shuru kar raha hai...")
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
print("Step 5: Model ne seekh liya hai!")

# Step 5: Model ka test lena
y_pred = model.predict(X_test)
print("\n--- Model ka Result ---")
# Yeh report batayegi ki model kitne fraud pakad paaya
print(classification_report(y_test, y_pred))

# Step 6: Model ko save karna
with open("fraud_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("\nStep 6: Model save ho gaya hai. Task 2 Poora Hua!")