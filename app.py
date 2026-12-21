import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go

# Configuración de la página
st.set_page_config(page_title="Difusión Unidimensional", layout="wide")

st.markdown("### Alberto Ingalls Cruz")
st.title("Transferencia de Masa")
st.markdown("## Difusión Unidimensional")
st.markdown("## ")

# ************** >> ENTRADA DE DATOS (Widgets de Streamlit) << **************
st.sidebar.header("Parámetros del Sistema")

largo = st.sidebar.number_input("Longitud del sistema (m)", value=0.1, format="%.4f")
a_flujo = st.sidebar.number_input("Área de flujo (m2)", value=0.01, format="%.4f")
C_inicial = st.sidebar.number_input("Concentración inicial (g/m3)", value=100.0, format="%.2f")
C_sup = st.sidebar.number_input("Concentración superficial (g/m3)", value=0.0, format="%.2f")
D_coef = st.sidebar.number_input("Coeficiente de difusión (m2/s)", value=1e-8, format="%.2e")
n_nodos = st.sidebar.number_input("Número total de nodos", value=11, step=1)
delta_t = st.sidebar.number_input("Intervalo de tiempo (s)", value=300.0, format="%.1f")
t_total = st.sidebar.number_input("Tiempo total de cálculo (s)", value=3600.0, format="%.1f")


st.info("   Introduce los datos en el panel izquierdo y pulsa **Calcular**.", width=430)
# st.info("Introduce los datos en el panel izquierdo y pulsa **Calcular**.", width="stretch")

# ************** >> PROCESAMIENTO << **************
if st.button("Calcular"):

    # Cálculos geométricos
    delta_z = largo / (n_nodos - 1)
    v_int = a_flujo * delta_z
    v_front = v_int / 2

    # Inicialización
    C_presente = np.full(n_nodos + 1, C_inicial)
    C_futura = np.zeros(n_nodos + 1)

    # Coeficientes
    Am = (D_coef * a_flujo * delta_t) / (2 * v_int * delta_z)
    Bn = (D_coef * a_flujo * delta_t) / (2 * v_front * delta_z)

    datos_tabla = []
    t_dif = 0

    # Barra de progreso
    progress_bar = st.progress(0)

    while t_dif < t_total:
        t_dif += delta_t

        # Sistema A*x = b
        A = np.zeros((n_nodos, n_nodos))
        b = np.zeros(n_nodos)

        A[0, 0] = 1.0
        b[0] = C_sup

        for i in range(1, n_nodos - 1):
            node_idx = i + 1
            A[i, i - 1] = -Am
            A[i, i] = 1 + 2 * Am
            A[i, i + 1] = -Am
            b[i] = Am * C_presente[node_idx - 1] + (1 - 2 * Am) * C_presente[node_idx] + Am * C_presente[node_idx + 1]

        i = n_nodos - 1
        A[i, i - 1] = -Bn
        A[i, i] = 1 + Bn
        b[i] = Bn * C_presente[n_nodos - 1] + (1 - Bn) * C_presente[n_nodos]

        C_calc_array = np.linalg.solve(A, b)
        C_futura[1:] = C_calc_array

        datos_tabla.append([round(t_dif, 4)] + [round(c, 6) for c in C_futura[1:]])
        C_presente = C_futura.copy()

        progress_bar.progress(min(t_dif / t_total, 1.0))

    # ************** >> RESULTADOS << **************
    columnas_nodos = [f"nodo {u}" for u in range(1, n_nodos + 1)]
    df = pd.DataFrame(datos_tabla, columns=['tiempo(s)'] + columnas_nodos)

    st.subheader("Tabla de Resultados")
    st.dataframe(df)

    # Botón de descarga para el CSV (más útil que TXT en web)
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button("Descargar Resultados (CSV)", csv, "resultados.csv", "text/csv")

    # Visualizaciones
    tiempos = df['tiempo(s)'].values
    posiciones = np.linspace(0, largo, n_nodos)
    matriz_C = df[columnas_nodos].values

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Mapa de Concentración")
        fig1, ax1 = plt.subplots()
        cax = ax1.imshow(matriz_C, aspect='auto', origin='lower',
                         extent=[posiciones[0], posiciones[-1], tiempos[0], tiempos[-1]],
                         cmap='viridis')
        plt.colorbar(cax, label='Concentración')
        ax1.set_xlabel('Posición z (m)')
        ax1.set_ylabel('Tiempo (s)')
        st.pyplot(fig1)

    with col2:
        st.subheader("Superficie 3D")
        fig2 = plt.figure()
        ax2 = fig2.add_subplot(111, projection='3d')
        Z_grid, T_grid = np.meshgrid(posiciones, tiempos)
        ax2.plot_surface(Z_grid, T_grid, matriz_C, cmap='plasma')
        ax2.set_xlabel('z (m)')
        ax2.set_ylabel('t (s)')
        ax2.set_zlabel('C')
        st.pyplot(fig2)

    st.subheader("Gráfico Interactivo 3D")
    fig_plotly = go.Figure(data=[go.Surface(z=matriz_C, x=posiciones, y=tiempos, colorscale='Viridis')])
    st.plotly_chart(fig_plotly)
st.divider()
st.caption("©Alberto Ingalls Cruz — Todos los derechos reservados. Uso permitido únicamente para consulta y ejecución; prohibida su copia o redistribución.")