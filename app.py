import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# =========================
# CONFIGURACIÓN
# =========================
st.set_page_config(layout="centered")
st.title("🧠🎛️ Perceptrón Interactivo")

# =========================
# 🎛️ PERILLAS
# =========================
st.sidebar.header("🎛️ Perillas")

w1 = st.sidebar.slider("w1", -5.0, 5.0, 0.0, step=0.1)
w2 = st.sidebar.slider("w2", -5.0, 5.0, 0.0, step=0.1)
b  = st.sidebar.slider("bias", -5.0, 5.0, 0.0, step=0.1)

# =========================
# 🔘 PROBLEMA
# =========================
problema = st.sidebar.selectbox(
    "Selecciona problema",
    ["AND", "OR", "XOR"]
)

# =========================
# 📍 PUNTOS CLÁSICOS
# =========================
inputs = [(0,0), (0,1), (1,0), (1,1)]

# =========================
# 🏷️ ETIQUETAS
# =========================
def get_labels(tipo):
    if tipo == "AND":
        return {
            (0,0):-1,
            (0,1):-1,
            (1,0):-1,
            (1,1):1
        }
    elif tipo == "OR":
        return {
            (0,0):-1,
            (0,1):1,
            (1,0):1,
            (1,1):1
        }
    else:  # XOR
        return {
            (0,0):-1,
            (0,1):1,
            (1,0):1,
            (1,1):-1
        }

labels = get_labels(problema)

# =========================
# 🔌 ACTIVAR PUNTOS
# =========================
st.sidebar.header("🔌 Activar puntos")

activos = []
for i, p in enumerate(inputs):
    activos.append(st.sidebar.checkbox(f"Punto {p}", True, key=i))

# =========================
# 🧠 PERCEPTRÓN
# =========================
def perceptron(x1, x2):
    z = w1*x1 + w2*x2 + b
    y = 1 if z >= 0 else -1
    return z, y

# =========================
# 💡 RESULTADOS
# =========================
st.subheader("💡 Resultados")

correct = 0
total = 0

cols = st.columns(4)

for i, (x1, x2) in enumerate(inputs):
    if activos[i]:
        z, pred = perceptron(x1, x2)
        real = labels[(x1,x2)]
        ok = pred == real
        
        luz = "🟢" if ok else "🔴"
        
        with cols[i]:
            st.markdown(f"""
            **{(x1,x2)}**  
            z = `{z:.2f}`  
            pred = `{pred}`  
            real = `{real}`  
            {luz}
            """)
        
        total += 1
        if ok:
            correct += 1

st.metric("✔️ Correctos", f"{correct}/{total}")

# =========================
# 📊 MEDIDOR
# =========================
st.subheader("⚡ Medidor de activación")

fig_meter, ax_meter = plt.subplots()
val = w1*1 + w2*1 + b
ax_meter.barh(["z"], [val])
ax_meter.set_xlim(-10, 10)
ax_meter.set_title("Nivel de activación")

st.pyplot(fig_meter)

# =========================
# 📈 FRONTERA DE DECISIÓN
# =========================
st.subheader("📈 Frontera de decisión")

fig, ax = plt.subplots(figsize=(5,5))

for i, (x1, x2) in enumerate(inputs):
    if activos[i]:
        real = labels[(x1,x2)]
        z, pred = perceptron(x1, x2)
        
        color = "blue" if real == 1 else "red"
        borde = "green" if pred == real else "black"
        
        ax.scatter(x1, x2, s=200, color=color, edgecolors=borde)

# Línea de decisión
x_vals = np.linspace(-1, 2, 100)

if w2 != 0:
    y_vals = -(w1 * x_vals + b) / w2
    ax.plot(x_vals, y_vals)

ax.set_xlim(-0.5, 1.5)
ax.set_ylim(-0.5, 1.5)
ax.set_title("Plano de clasificación")

st.pyplot(fig)

# =========================
# ⚠ XOR
# =========================
if problema == "XOR":
    st.warning("⚠️ XOR no es linealmente separable → no se puede resolver con un perceptrón simple")