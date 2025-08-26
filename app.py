import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, LSTM, Input, Multiply
from tensorflow.keras.initializers import GlorotUniform
import pennylane as qml

import joblib
import numpy as np

SEED = 42
n_qubits = 5
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev)
def circuit(x_, params):
    qml.AngleEmbedding(x_, wires=range(n_qubits))
    qml.BasicEntanglerLayers(params, wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

def quantum_feature_extractor(params, X_input):
    return np.array([circuit(x[:n_qubits], params) for x in X_input])

def preprocess_input(df_input, cat_cols, feature_names, scaler):
    for col in df_input.columns:
        if df_input[col].dtype == 'object':
            df_input[col].fillna(df_input[col].mode()[0], inplace=True)
        else:
            df_input[col].fillna(df_input[col].median(), inplace=True)

    if cat_cols:
        df_input = pd.get_dummies(df_input, columns=cat_cols, drop_first=True)

    for col in feature_names:
        if col not in df_input.columns:
            df_input[col] = 0

    df_input = df_input[feature_names]
    return scaler.transform(df_input)

def extract_attention_features(input_scaled, lstm_model, selector_quantum, params, attention_model, fusion_scaler):
    # LSTM
    X_lstm = lstm_model.predict(input_scaled.reshape(-1, input_scaled.shape[1], 1), verbose=0)

    # Quantum
    X_quantum_input = selector_quantum.transform(input_scaled)
    X_quantum = np.array([circuit(x, params) for x in X_quantum_input])

    # Fusion
    concat = tf.concat([
        tf.convert_to_tensor(X_lstm, dtype=tf.float32),
        tf.convert_to_tensor(X_quantum, dtype=tf.float32),
        tf.convert_to_tensor(input_scaled, dtype=tf.float32)
    ], axis=1)

    fused = attention_model(concat, training=False).numpy()
    return fusion_scaler.transform(fused)

# ===========================
# ⬇️ UI
# ===========================

st.title("Prediksi Penyakit Kronis")
disease_type = st.selectbox("Pilih Jenis Penyakit:", ["Ginjal", "Diabetes", "Jantung"])

# ===========================
# ⬇️ Setup berdasarkan penyakit
# ===========================

if disease_type == "Ginjal":
    model = joblib.load("models/adaboost_ckd_fusion.pkl")
    scaler = joblib.load("models/scaler_ckd.pkl")
    fusion_scaler = joblib.load("models/fusion_scaler_ckd.pkl")
    lstm_model = joblib.load("models/lstm_model_ckd.pkl")  
    attention_model = joblib.load("models/attention_model_ckd.pkl")  
    selector_quantum = joblib.load("models/selector_quantum_ckd.pkl") 
    params = np.load("models/quantum_params_ckd.npy")
    feature_names = joblib.load("models/feature_names_ckd.pkl")

    #st.write(f"Jumlah fitur input model: {model.n_features_in_}")

    num_cols = ['age', 'bp', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wbcc', 'rbcc']
    cat_cols = ['sg', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane']

elif disease_type == "Diabetes":
    model = joblib.load("models/adaboost_diabetes_fusion.pkl")
    scaler = joblib.load("models/scaler_diabetes.pkl")
    fusion_scaler = joblib.load("models/fusion_scaler_diabetes.pkl")
    lstm_model = joblib.load("models/lstm_model_diabetes.pkl")  
    attention_model = joblib.load("models/attention_model_diabetes.pkl")  
    selector_quantum = joblib.load("models/selector_quantum_diabetes.pkl") 
    params = np.load("models/quantum_params_diabetes.npy")
    feature_names = joblib.load("models/feature_names_diabetes.pkl")
    
    #st.write(f"Jumlah fitur input model: {model.n_features_in_}")

    num_cols = ['age']
    cat_cols = ['gender','polyuria', 'polydipsia', 'sdn_wgt_lss', 'weakness', 'polyphagia', 'gen_thr', 'vis_blur', 'itching', 'irritability',
    'delay_heal', 'part_par', 'mus_stiff', 'alopecia', 'obesity']

elif disease_type == "Jantung":
    model = joblib.load("models/adaboost_heart_fusion.pkl")
    scaler = joblib.load("models/scaler_heart.pkl")
    fusion_scaler = joblib.load("models/fusion_scaler_heart.pkl")
    lstm_model = joblib.load("models/lstm_model_heart.pkl")  
    attention_model = joblib.load("models/attention_model_heart.pkl")  
    selector_quantum = joblib.load("models/selector_quantum_heart.pkl") 
    params = np.load("models/quantum_params_heart.npy")
    feature_names = joblib.load("models/feature_names_heart.pkl")
    
    #st.write(f"Jumlah fitur input model: {model.n_features_in_}")

    num_cols = ['Age', 'Gender', 'BloodPressure', 'Cholesterol', 'HeartRate', 'QuantumPatternFeature']
    cat_cols = []

# ===========================
# ⬇️ Input User
# ===========================

st.write("Masukkan data pasien:")
label_dict = {
    # Ginjal
    'age': 'age (Umur)',
    'bp': 'bp (Tekanan Darah)',
    'sg': 'sg (Berat Jenis Urin)',
    'al': 'al (Albumin)',
    'su': 'su (Gula Darah)',
    'rbc': 'rbc (Sel Darah Merah)',
    'pc': 'pc (Sel Nanah)',
    'pcc': 'pcc (Gumpalan Sel Nanah)',
    'ba': 'ba (Bakteri)',
    'bgr': 'bgr (Glukosa Darah)',
    'bu': 'bu (Darah Urea)',
    'sc': 'sc (Kreatinin)',
    'sod': 'sod (Sodium)',
    'pot': 'pot (Potasium)',
    'hemo': 'hemo (Hemoglobin)',
    'pcv': 'pcv (Volume Sel Dikemas)',
    'wbcc': 'wbcc (Total sel darah putih)',
    'rbcc': 'rbcc (Total sel darah merah)',
    'htn': 'htn (Hipertensi)',
    'dm': 'dm (Diabetes)',
    'cad': 'cad (Jantung Koroner)',
    'appet': 'appet (Nafsu Makan)',
    'pe': 'pe (Pembengkakan Kaki)',
    'ane': 'ane (Anemia)',

    # Diabetes
    'gender': 'gender (Jenis kelamin)',
    'polyuria': 'polyuria (Sering Pipis)',
    'polydipsia': 'polydipsia (Sering haus)',
    'sdn_wgt_lss': 'sdn_wt (Berat Badan Turun)',
    'weakness': 'weakness (Kelelahan)',
    'polyphagia': 'polyphagia (Sering Lapar)',
    'gen_thr': 'gen_thr (Infeksi Kelamin)',
    'vis_blur': 'vs_br (Penglihatan Kabur)',
    'itching': 'itching (Gatal)',
    'irritability': 'irritability (Mudah Marah)',
    'delay_heal': 'dly_hl (Luka Lama Sembuh)',
    'part_par': 'part_par (Otot Melemah)',
    'mus_stiff': 'mus_stiff (Kaku otot)',
    'alopecia': 'alopecia (Kebotakan)',
    'obesity': 'obesity (Obesitas)',

    # Jantung
    'Age': 'Age (Umur)',
    'Gender': 'Gender (Jenis kelamin)',
    'BloodPressure': 'BP (Tekanan Darah)',
    'Cholesterol': 'Cholesterol (Kolesterol)',
    'HeartRate': 'Heart Rate (Detak Jantung)',
    'QuantumPatternFeature': 'Quantum Pattern Feature',
}

input_data = {}

if disease_type == "Ginjal":
    all_features = ['age', 'bp', 'sg', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba',
                    'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wbcc', 'rbcc',
                    'htn', 'dm', 'cad', 'appet', 'pe', 'ane']
elif disease_type == "Diabetes":
    all_features = ['age', 'gender', 'polyuria', 'polydipsia', 'sdn_wgt_lss', 'weakness', 'polyphagia', 'gen_thr', 'vis_blur',
                 'itching', 'irritability', 'delay_heal', 'part_par', 'mus_stiff', 'alopecia', 'obesity']
elif disease_type == "Jantung":
    all_features = ['Age','Gender','BloodPressure','Cholesterol','HeartRate','QuantumPatternFeature']
else:
    all_features = num_cols + cat_cols

cols_per_row = 4
rows = [st.columns(cols_per_row) for _ in range((len(all_features) + 3) // 4)]

for idx, feature in enumerate(all_features):
    col = rows[idx // cols_per_row][idx % cols_per_row]

    label = label_dict.get(feature, feature)

    # 💡 Fitur numerik
    if feature in num_cols:
        input_data[feature] = col.number_input(label, value=0.0)

    # 💡 Fitur kategorikal
    else:
        # --- GINJAL ---
        if disease_type == "Ginjal":
            if feature == 'sg':
                options = ['1.005', '1.010', '1.015', '1.020', '1.025']
            elif feature in ['al', 'su']:
                options = ['0', '1', '2', '3', '4', '5']
            elif feature in ['rbc', 'pc']:
                options = ['normal', 'abnormal']
            elif feature in ['pcc', 'ba']:
                options = ['notpresent', 'present']
            elif feature in ['htn', 'dm', 'cad', 'pe', 'ane']:
                options = ['no', 'yes']
            elif feature == 'appet':
                options = ['good', 'poor']
            else:
                options = ['unknown']

        # --- DIABETES ---
        elif disease_type == "Diabetes":
            if feature == 'gender':
                options = ['Male', 'Female']
            else:
                options = ['yes', 'no']  # semua fitur lainnya biner yes/no

        # --- JANTUNG ---
        elif disease_type == "Diabetes":
            if feature == 'Gender':
                options = ['Male', 'Female']
            else:
                options = ['unknown']

        else:
            options = ['unknown']

        input_data[feature] = col.selectbox(label, options)

# ===========================
# ⬇️ Prediksi
# ===========================

if st.button("Prediksi"):
    print("Jumlah fitur yang dibutuhkan:", model.n_features_in_)
    df_input = pd.DataFrame([input_data])

    for col in num_cols:
        df_input[col] = pd.to_numeric(df_input[col], errors='coerce')

    input_scaled = preprocess_input(df_input, cat_cols, feature_names, scaler)
    fused = extract_attention_features(
        input_scaled,
        lstm_model,
        selector_quantum,
        params,
        attention_model,
        fusion_scaler
    )

    pred = model.predict(fused)[0]
    prob = model.predict_proba(fused)[0][1]

    st.subheader("Hasil Prediksi:")
    if pred == 1:
        st.error(f"Penderita {disease_type} (Probabilitas: {prob:.2f})")
    else:
        st.success(f"Bukan Penderita {disease_type} (Probabilitas: {prob:.2f})")
