import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

#  Simulated Dataset (for training)

np.random.seed(42)
n_samples = 300
X = np.random.randint(1, 6, size=(n_samples, 10))

# Create synthetic dosha levels (these simulate real assessment patterns)
Vata = np.clip(40 + 5*X[:, 0] - 2*X[:, 1] + np.random.normal(0, 5, n_samples), 0, 100)
Pitta = np.clip(30 + 3*X[:, 2] + 2*X[:, 3] - X[:, 4] + np.random.normal(0, 5, n_samples), 0, 100)
Kapha = np.clip(100 - (Vata + Pitta), 0, 100)

y = np.vstack([Vata, Pitta, Kapha]).T
y = y / y.sum(axis=1, keepdims=True) * 100


#Train the model

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Interactive User Assessment

print("\n🌿 Welcome to the Ayurvedic Dosha Assessment 🌿")
print("Please answer the following 10 questions on a scale of 1–5:")
print("(1 = Very Low / Rarely true, 5 = Very High / Always true)\n")

questions = [
    "1️  How active or restless are you generally?",
    "2️  How would you describe your body build (thin to heavy)?",
    "3️  How strong is your digestion and appetite?",
    "4️  How often do you feel hot or experience warmth easily?",
    "5️  How is your sleep quality (deep/restless)?",
    "6️  How often do you feel anxious or worried?",
    "7️  How oily or dry is your skin?",
    "8️  How is your memory and focus?",
    "9️  How quickly do you gain or lose weight?",
    "10  How steady or calm is your mind?"
]

user_answers = []

for q in questions:
    while True:
        try:
            ans = int(input(f"{q} (1–5): "))
            if 1 <= ans <= 5:
                user_answers.append(ans)
                break
            else:
                print("⚠️ Please enter a number between 1 and 5.")
        except ValueError:
            print("⚠️ Invalid input! Please enter a number (1–5).")

user_input = np.array(user_answers).reshape(1, -1)

# 4️⃣ Predict Dosha Levels

predicted_doshas = model.predict(user_input)[0]
predicted_doshas = np.clip(predicted_doshas, 0, 100)
predicted_doshas = predicted_doshas / predicted_doshas.sum() * 100

# 5️⃣ Show Results

print("\n🌸 Your Ayurvedic Dosha Composition 🌸")
print(f"Vata  : {predicted_doshas[0]:.2f}%")
print(f"Pitta : {predicted_doshas[1]:.2f}%")
print(f"Kapha : {predicted_doshas[2]:.2f}%")

# Optionally evaluate model accuracy on test data
score = model.score(X_test, y_test)
print(f"\n(Model internal accuracy R² = {score:.3f})")
