import streamlit as st
import pandas as pd
import joblib
import os

# Charger le modèle sauvegardé avec joblib
# Trouve le dossier où se trouve le script actuel
base_dir = os.path.dirname(__file__)
model_path = os.path.join(base_dir, "best_model.joblib")

# Charge le modèle avec le chemin complet
model = joblib.load(model_path)

# voila pour moi Interface Streamlit
st.set_page_config(page_title="Prédiction température moteur", page_icon="⚙️")
st.title(" Prédiction de la Température d’un Moteur Électrique")
st.markdown("""
Cette application prédit la **température du moteur (°C)** à partir des paramètres de fonctionnement :
- Tension (V)
- Courant (A)
- Vitesse (rpm)
- Couple (Nm)
""")

st.divider()

# Entrées utilisateur
tension = st.slider("Tension du moteur (V)", 220, 240, 230)
courant = st.slider("Courant (A)", 1.0, 10.0, 5.0, step=0.1)
vitesse = st.slider("Vitesse de rotation (rpm)", 100, 500, 300, step=50)
couple = st.slider("Couple (Nm)", 0.1, 5.0, 2.5, step=0.1)

# Créer le DataFrame d’entrée
X_new = pd.DataFrame([[tension, courant, vitesse, couple]],
                     columns=['tension', 'courant', 'vitesse', 'couple'])

st.write("### 🔍 Données saisies")
st.dataframe(X_new)

# Bouton de prédiction
if st.button("🔮 Prédire la température"):
    prediction = model.predict(X_new)[0]
    st.success(f"🌡️ Température prédite du moteur : **{prediction:.2f} °C**")

    # Interprétation de la température
    if prediction < 500:
        st.info("✅ Température normale — fonctionnement optimal.")
    elif prediction > 500:
        st.warning("⚠️ Température élevée — attention à la charge du moteur.")
    else:
        st.error("🔥 Surchauffe détectée — risque de dommage !")

st.divider()

st.caption("Projet de Mécatronique — Machine Learning appliqué à la prédiction de la température moteur")