import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from keras import layers, regularizers
from keras.applications import ResNet50
from keras.applications.resnet50 import preprocess_input


MODEL_PATH = "resnet50_rome_weather.weights.h5"
CLASSES = ["Cloudy", "Foggy", "Rainy", "Snowy", "Sunny"]   # urutan harus sama dengan saat training
IMG_SIZE = 224

st.set_page_config(page_title="Klasifikasi Cuaca Roma", page_icon="🌦️", layout="centered")

@st.cache_resource(show_spinner="Memuat model...")
def load_model(path):
    augment = tf.keras.Sequential([
        layers.RandomFlip("horizontal"), layers.RandomRotation(0.03),
        layers.RandomZoom(0.1), layers.RandomTranslation(0.05, 0.05),
    ], name="augmentasi")
    base = ResNet50(include_top=False, weights=None, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = augment(inputs)
    x = preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax",
                           kernel_regularizer=regularizers.l2(1e-4))(x)
    model = tf.keras.Model(inputs, outputs)
    model.load_weights(path)
    return model


def predict(model, image):
    size = model.input_shape[1]
    # Augmentasi dan preprocess_input sudah ada di dalam model, jadi cukup beri piksel 0-255
    arr = np.asarray(image.resize((size, size), Image.BILINEAR), dtype="float32")[None]
    return model.predict(arr, verbose=0)[0]


st.title("🌦️ Klasifikasi Cuaca dengan ResNet50")
st.write("Unggah foto cuaca, model akan memprediksi salah satu dari 5 kelas: "
         + ", ".join(CLASSES) + ".")

try:
    model = load_model(MODEL_PATH)
except Exception as e:
    st.error(f"Model tidak dapat dimuat dari '{MODEL_PATH}'. Pastikan file berada satu folder dengan app.py.\n\n{e}")
    st.stop()

with st.sidebar:
    st.header("Pengaturan")
    sumber = st.radio("Sumber gambar", ["Unggah file", "Kamera"])
    ambang = st.slider("Ambang keyakinan", 0.0, 1.0, 0.6, 0.05,
                       help="Jika probabilitas tertinggi di bawah nilai ini, hasil ditandai kurang yakin.")
    st.caption("Model hanya mengenal 5 kelas. Gambar di luar kelas tersebut tetap akan dimasukkan ke salah satunya.")

if sumber == "Unggah file":
    file = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "webp"])
else:
    file = st.camera_input("Ambil foto")

if file is not None:
    try:
        with Image.open(file) as im:
            gambar = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        st.error("File tidak dapat dibaca sebagai gambar.")
        st.stop()

    kolom1, kolom2 = st.columns(2)
    with kolom1:
        st.image(gambar, caption="Gambar yang diuji", use_container_width=True)

    prob = predict(model, gambar)
    urut = np.argsort(prob)[::-1]
    label, yakin = CLASSES[urut[0]], float(prob[urut[0]])

    with kolom2:
        st.subheader(f"Prediksi: {label}")
        st.metric("Keyakinan", f"{yakin:.1%}")
        if yakin < ambang:
            st.warning("Keyakinan rendah. Hasil ini perlu diperiksa manual.")
        else:
            st.success("Keyakinan cukup tinggi.")

    st.subheader("Probabilitas per kelas")
    tabel = pd.DataFrame({"Kelas": CLASSES, "Probabilitas": prob}).set_index("Kelas")
    st.bar_chart(tabel)
    st.dataframe(tabel.loc[[CLASSES[i] for i in urut]].style.format("{:.1%}"), use_container_width=True)
else:
    st.info("Belum ada gambar. Unggah file atau ambil foto untuk memulai.")
