import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# =============================
# KONFIGURASI HALAMAN
# =============================
st.set_page_config(
    page_title="Prediksi Diabetes KNN",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Prediksi Diabetes Menggunakan K-Nearest Neighbor (KNN)")
st.write(
    "Aplikasi ini memprediksi risiko diabetes berdasarkan **gula darah** "
    "dan **tekanan darah** menggunakan algoritma KNN."
)

# =============================
# LOAD DATA
# =============================
df = pd.read_csv("data/diabetes.csv")

# =============================
# SIDEBAR (INPUT USER & PARAMETER)
# =============================
st.sidebar.header("⚙️ Pengaturan & Input")

k = st.sidebar.slider(
    "Jumlah Tetangga (K)",
    min_value=1,
    max_value=7,
    value=3,
    step=1
)

glucose = st.sidebar.number_input(
    "Gula Darah (mg/dL)", 0, 300, 110
)
blood_pressure = st.sidebar.number_input(
    "Tekanan Darah (mmHg)", 0, 200, 80
)

# =============================
# DATA & MODEL
# =============================
X = df[['glucose', 'blood_pressure']]
y = df['diabetes']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train_scaled, y_train)

accuracy = accuracy_score(y_test, knn.predict(X_test_scaled))

# =============================
# METRIK
# =============================
col1, col2 = st.columns(2)

with col1:
    st.metric("📊 Akurasi Model", f"{accuracy:.2f}")

with col2:
    st.metric("👥 Jumlah Data", len(df))

st.divider()

# =============================
# PREDIKSI
# =============================
st.subheader("🔍 Hasil Prediksi")

if st.button("Prediksi Risiko Diabetes"):
    input_data = np.array([[glucose, blood_pressure]])
    input_scaled = scaler.transform(input_data)
    prediction = knn.predict(input_scaled)

    if prediction[0] == 1:
        st.error(
            "⚠️ **POSITIF DIABETES**  \n"
            "Pasien berpotensi mengalami diabetes. "
            "Disarankan melakukan pemeriksaan medis lanjutan."
        )
    else:
        st.success(
            "✅ **NEGATIF DIABETES**  \n"
            "Tidak terdeteksi indikasi diabetes berdasarkan data yang diberikan."
        )

st.divider()

# =============================
# VISUALISASI DATA
# =============================
st.subheader("📈 Visualisasi Data Diabetes")

fig, ax = plt.subplots()
colors = df['diabetes'].map({0: 'green', 1: 'red'})

ax.scatter(
    df['glucose'],
    df['blood_pressure'],
    c=colors,
    alpha=0.7
)

ax.set_xlabel("Gula Darah (mg/dL)")
ax.set_ylabel("Tekanan Darah (mmHg)")
ax.set_title("Sebaran Data Pasien Diabetes")

st.pyplot(fig)

st.divider()

# =============================
# DATASET
# =============================
with st.expander("📄 Lihat Dataset"):
    st.dataframe(df)

st.caption(
    "Model: K-Nearest Neighbor | "
    "Fitur: Gula Darah & Tekanan Darah | "
    "Parameter K dapat diubah | "
    "Dataset: Diabetes | " \
    "By Nisa Muziyawati"
)
