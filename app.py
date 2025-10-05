# =====================================
# app.py — Streamlit DNA Multi-Output Predictor
# =========================================

import streamlit as st
import re
import joblib

# -------------------------------
# 1️⃣ Load model & vectorizer once
# -------------------------------
@st.cache_data(show_spinner=True)
def load_model():
    multi = joblib.load("3_dna_multioutput_model.pkl")
    vectorizer = joblib.load("3_dna_vectorizer.pkl")
    return multi, vectorizer

multi, vectorizer = load_model()

# -------------------------------
# 2️⃣ Utility functions
# -------------------------------
def get_kmers(sequence, k=6):
    """Generate overlapping k-mers from a DNA sequence."""
    return [sequence[i:i+k] for i in range(len(sequence) - k + 1)]

def predict_sequence(seq):
    """Predict Phylum, Class, Order, Family, Genus, Species, lat for a given DNA sequence"""
    # Clean sequence
    seq = re.sub(r'[^ACGT]', 'N', seq.upper())
    kmers = ' '.join(get_kmers(seq, 6))
    
    # Vectorize
    X_new = vectorizer.transform([kmers])
    
    # Predict
    pred = multi.predict(X_new)[0]
    
    # Target labels
    target_labels = ['Phylum', 'Class', 'Order', 'Family', 'Genus', 'Species', 'lat']
    
    return {label: value for label, value in zip(target_labels, pred)}

# -------------------------------
# 3️⃣ Streamlit UI
# -------------------------------
st.set_page_config(page_title="DNA Sequence Classifier", layout="wide")
st.title("🧬 DNA Sequence Multi-Output Classifier")

st.markdown("""
Enter a DNA sequence (letters A, C, G, T). The model will predict:
**Phylum, Class, Order, Family, Genus, Species, lat**
""")

# Input DNA sequence
sequence_input = st.text_area("Enter DNA sequence here", height=150)

if st.button("Predict"):
    if not sequence_input.strip():
        st.warning("Please enter a valid DNA sequence!")
    else:
        with st.spinner("Predicting..."):
            result = predict_sequence(sequence_input)
        st.success("Prediction Complete ✅")
        
        # Display results nicely
        st.table(result)
