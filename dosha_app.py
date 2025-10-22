import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# ----------------------------------------
# 1️⃣ Train Model (Synthetic Data)
# ----------------------------------------
np.random.seed(42)
n_samples = 300
X = np.random.randint(1, 6, size=(n_samples, 10))

Vata = np.clip(40 + 5*X[:, 0] - 2*X[:, 1] + np.random.normal(0, 5, n_samples), 0, 100)
Pitta = np.clip(30 + 3*X[:, 2] + 2*X[:, 3] - X[:, 4] + np.random.normal(0, 5, n_samples), 0, 100)
Kapha = np.clip(100 - (Vata + Pitta), 0, 100)

y = np.vstack([Vata, Pitta, Kapha]).T
y = y / y.sum(axis=1, keepdims=True) * 100

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# ----------------------------------------
# 2️⃣ Streamlit App UI
# ----------------------------------------
st.set_page_config(page_title="Ayurvedic Dosha Predictor", layout="centered")

st.title("🌿 Ayurvedic Dosha Assessment")
st.write("""
Discover your body constitution based on Ayurvedic principles.
Please answer the following 10 questions honestly (1 = Low, 5 = High):
""")

questions = [
    "How active or restless are you generally?",
    "How would you describe your body build (thin to heavy)?",
    "How strong is your digestion and appetite?",
    "How often do you feel hot or experience warmth easily?",
    "How is your sleep quality (deep/restless)?",
    "How often do you feel anxious or worried?",
    "How oily or dry is your skin?",
    "How is your memory and focus?",
    "How quickly do you gain or lose weight?",
    "How steady or calm is your mind?"
]

user_answers = []
cols = st.columns(2)

for i, q in enumerate(questions):
    col = cols[i % 2]
    with col:
        ans = st.slider(f"{i+1}. {q}", 1, 5, 3)
        user_answers.append(ans)

user_input = np.array(user_answers).reshape(1, -1)

if st.button("Predict My Dosha"):
    predicted_doshas = model.predict(user_input)[0]
    predicted_doshas = np.clip(predicted_doshas, 0, 100)
    predicted_doshas = predicted_doshas / predicted_doshas.sum() * 100

    vata, pitta, kapha = predicted_doshas

    st.success("### Your Ayurvedic Dosha Composition")
    st.write(f"**Vata**  : {vata:.2f}%")
    st.write(f"**Pitta** : {pitta:.2f}%")
    st.write(f"**Kapha** : {kapha:.2f}%")

    # Pie chart visualization
    fig, ax = plt.subplots()
    labels = ['Vata', 'Pitta', 'Kapha']
    colors = ['#f4b942', '#e87a5d', '#74c69d']
    ax.pie(predicted_doshas, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
    ax.axis('equal')
    st.pyplot(fig, clear_figure=True)

    # Model internal accuracy
    score = model.score(X_test, y_test)
    st.caption(f"Model internal accuracy (R²): {score:.3f}")
