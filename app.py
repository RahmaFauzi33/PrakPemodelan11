import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.integrate import solve_ivp

st.set_page_config(
    page_title="TA-11 Robertson Stiff ODE", 
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="📊"
)

# Custom CSS untuk styling yang lebih menarik
st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .main-header h1 {
        color: white;
        margin: 0;
        font-size: 2.5rem;
    }
    .main-header p {
        color: rgba(255, 255, 255, 0.9);
        margin-top: 0.5rem;
        font-size: 1.1rem;
    }
    .metric-card {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #667eea;
        margin: 0.5rem 0;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 8px;
        border: none;
        font-size: 1.1rem;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #f8f9fa 0%, #ffffff 100%);
    }
    h3 {
        color: #667eea;
        border-bottom: 2px solid #667eea;
        padding-bottom: 0.5rem;
    }
    .info-box {
        background: #e3f2fd;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #2196f3;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# ------------------------
# Model: Robertson (stiff)
# ------------------------
def robertson(t, y):
    y1, y2, y3 = y
    dy1 = -0.04 * y1 + 1e4 * y2 * y3
    dy2 = 0.04 * y1 - 1e4 * y2 * y3 - 3e7 * (y2**2)
    dy3 = 3e7 * (y2**2)
    return np.array([dy1, dy2, dy3])

def euler_explicit(f, t0, tf, y0, h, fail_threshold=1e6):
    n = int(np.ceil((tf - t0) / h))
    t = np.zeros(n + 1)
    y = np.zeros((n + 1, len(y0)))
    t[0] = t0
    y[0] = y0

    status = "OK"
    for i in range(n):
        t[i + 1] = t[i] + h
        y[i + 1] = y[i] + h * f(t[i], y[i])

        if not np.isfinite(y[i + 1]).all():
            status = "GAGAL (NaN/Inf)"
            t, y = t[: i + 2], y[: i + 2]
            break
        if np.max(np.abs(y[i + 1])) > fail_threshold:
            status = f"GAGAL (meledak > {fail_threshold:g})"
            t, y = t[: i + 2], y[: i + 2]
            break
        if np.min(y[i + 1]) < -1e-8:
            status = "GAGAL (nilai negatif / tidak fisik)"
            t, y = t[: i + 2], y[: i + 2]
            break

    return t, y, status

def make_t_eval(t0, tf, mode="log"):
    if mode == "log":
        # gabungan linear awal + logspace panjang
        a = np.linspace(t0, min(tf, 1.0), 400)
        if tf > 1.0:
            b = np.logspace(0, np.log10(tf), 800)
            b = b[(b >= t0) & (b <= tf)]
            t_eval = np.unique(np.concatenate([a, b]))
        else:
            t_eval = a
        return t_eval
    else:
        return np.linspace(t0, tf, 1500)

def solve(method, t0, tf, y0, t_eval):
    start = time.time()
    sol = solve_ivp(robertson, (t0, tf), y0, method=method, t_eval=t_eval)
    elapsed = time.time() - start
    return sol, elapsed

# ------------------------
# UI
# ------------------------
# Header dengan styling menarik
st.markdown("""
    <div class="main-header">
        <h1>📊 TA-11 — Simulasi Sistem Kaku Robertson</h1>
        <p>Bandingkan metode Euler eksplisit vs solver stiff (RK45, Radau, BDF, LSODA) untuk sistem Robertson</p>
    </div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ⚙️ Parameter Simulasi")
    st.markdown("---")
    
    st.markdown("**📐 Domain Waktu**")
    t0 = st.number_input("t₀ (waktu awal)", value=0.0, format="%.6f", help="Waktu awal simulasi")
    tf = st.number_input("t_f (waktu akhir)", value=1e5, format="%.6f", help="Waktu akhir simulasi")
    
    st.markdown("---")
    st.markdown("**🔢 Kondisi Awal**")
    y1_0 = st.number_input("y₁(0)", value=1.0, format="%.6f", help="Nilai awal y1")
    y2_0 = st.number_input("y₂(0)", value=0.0, format="%.6f", help="Nilai awal y2")
    y3_0 = st.number_input("y₃(0)", value=0.0, format="%.6f", help="Nilai awal y3")
    
    st.markdown("---")
    st.markdown("**⚡ Metode Euler**")
    h = st.number_input("h (step size)", value=0.01, format="%.6f", min_value=1e-8, help="Ukuran langkah untuk metode Euler eksplisit")
    
    st.markdown("---")
    st.markdown("**📈 Pengaturan Grafik**")
    t_eval_mode = st.selectbox("Mode evaluasi waktu", ["log", "linear"], 
                                help="Log: untuk domain waktu besar, Linear: distribusi merata")
    
    st.markdown("---")
    st.markdown("### 🔬 Metode solve_ivp")
    methods = st.multiselect(
        "Pilih metode solver",
        ["RK45", "Radau", "BDF", "LSODA"],
        default=["RK45", "Radau", "BDF"],
        help="RK45: Runge-Kutta adaptif, Radau/BDF: untuk sistem stiff, LSODA: adaptif"
    )
    run_lsoda = st.checkbox("Tambahkan LSODA otomatis", value=True)
    if run_lsoda and "LSODA" not in methods:
        methods.append("LSODA")

st.markdown("<br>", unsafe_allow_html=True)
run = st.button("🚀 Jalankan Simulasi", use_container_width=True)

# ------------------------
# Run
# ------------------------
if run:
    with st.spinner("🔄 Menjalankan simulasi... Mohon tunggu..."):
        y0 = np.array([y1_0, y2_0, y3_0], dtype=float)
        t_eval = make_t_eval(t0, tf, mode=t_eval_mode)

        # Euler
        start = time.time()
        t_eu, y_eu, status_eu = euler_explicit(robertson, t0, tf, y0, h)
        time_eu = time.time() - start

        # solve_ivp methods
        results = []
        sols = {}

        # Euler row
        results.append({
            "Metode": f"Euler eksplisit (h={h})",
            "Waktu (detik)": f"{time_eu:.6f}",
            "nfev/steps": len(t_eu) - 1,
            "Status": status_eu
        })

        for m in methods:
            try:
                sol, elapsed = solve(m, t0, tf, y0, t_eval)
                sols[m] = sol
                results.append({
                    "Metode": m,
                    "Waktu (detik)": f"{elapsed:.6f}",
                    "nfev/steps": sol.nfev,
                    "Status": sol.message
                })
            except Exception as e:
                results.append({
                    "Metode": m,
                    "Waktu (detik)": "N/A",
                    "nfev/steps": "N/A",
                    "Status": f"❌ ERROR: {str(e)[:50]}"
                })

        df = pd.DataFrame(results)

    st.success("✅ Simulasi selesai!")
    st.markdown("---")

    # ------------------------
    # Output layout
    # ------------------------
    st.markdown("### 📊 Hasil Simulasi")
    
    # Tabel Kinerja dengan styling
    st.markdown("#### 📈 Tabel Perbandingan Kinerja")
    st.dataframe(
        df,
        use_container_width=True,
        height=200
    )

    # Grafik dalam 2 kolom
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 🔴 Metode Euler Eksplisit")
        fig, ax = plt.subplots(figsize=(10, 5))
        # Gunakan marker hanya jika data tidak terlalu banyak
        use_marker = len(t_eu) < 500
        marker1 = 'o' if use_marker else None
        marker2 = 's' if use_marker else None
        marker3 = '^' if use_marker else None
        ax.plot(t_eu, y_eu[:, 0], label="y₁", linewidth=2.5, color='#e74c3c', marker=marker1, markersize=3, alpha=0.8)
        ax.plot(t_eu, y_eu[:, 1], label="y₂", linewidth=2.5, color='#3498db', marker=marker2, markersize=3, alpha=0.8)
        ax.plot(t_eu, y_eu[:, 2], label="y₃", linewidth=2.5, color='#2ecc71', marker=marker3, markersize=3, alpha=0.8)
        if tf > 0 and t_eval_mode == "log":
            ax.set_xscale("log")
        ax.set_xlabel("Waktu (t)", fontsize=11, fontweight='bold')
        ax.set_ylabel("Konsentrasi", fontsize=11, fontweight='bold')
        ax.set_title(f"Euler Eksplisit — {status_eu}", fontsize=12, fontweight='bold', pad=15)
        ax.legend(loc='best', frameon=True, shadow=True, fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_facecolor('#fafafa')
        plt.tight_layout()
        st.pyplot(fig)
        
        # Status badge
        if "GAGAL" in status_eu:
            st.error(f"⚠️ Status: {status_eu}")
        else:
            st.success(f"✅ Status: {status_eu}")

    with col2:
        st.markdown("#### 🟢 Solver solve_ivp")
        if len(sols) == 0:
            st.warning("⚠️ Tidak ada solver yang berhasil dijalankan.")
        else:
            chosen = st.selectbox(
                "Pilih metode solver untuk ditampilkan", 
                list(sols.keys()),
                key="solver_select"
            )
            sol = sols[chosen]

            fig2, ax2 = plt.subplots(figsize=(10, 5))
            # Gunakan marker hanya jika data tidak terlalu banyak
            use_marker2 = len(sol.t) < 500
            marker1_2 = 'o' if use_marker2 else None
            marker2_2 = 's' if use_marker2 else None
            marker3_2 = '^' if use_marker2 else None
            ax2.plot(sol.t, sol.y[0], label="y₁", linewidth=2.5, color='#e74c3c', marker=marker1_2, markersize=3, alpha=0.8)
            ax2.plot(sol.t, sol.y[1], label="y₂", linewidth=2.5, color='#3498db', marker=marker2_2, markersize=3, alpha=0.8)
            ax2.plot(sol.t, sol.y[2], label="y₃", linewidth=2.5, color='#2ecc71', marker=marker3_2, markersize=3, alpha=0.8)
            if tf > 0 and t_eval_mode == "log":
                ax2.set_xscale("log")
            ax2.set_xlabel("Waktu (t)", fontsize=11, fontweight='bold')
            ax2.set_ylabel("Konsentrasi", fontsize=11, fontweight='bold')
            ax2.set_title(f"Robertson — {chosen}", fontsize=12, fontweight='bold', pad=15)
            ax2.legend(loc='best', frameon=True, shadow=True, fontsize=10)
            ax2.grid(True, alpha=0.3, linestyle='--')
            ax2.set_facecolor('#fafafa')
            plt.tight_layout()
            st.pyplot(fig2)
            
            st.info(f"ℹ️ Status: {sol.message}")

    st.markdown("---")
    
    # Catatan Analisis dengan styling box
    st.markdown("### 📝 Catatan Analisis")
    st.markdown("""
    <div class="info-box">
        <strong>🔍 Analisis Sistem Robertson:</strong><br>
        • <strong>Stiff System:</strong> Robertson bersifat stiff karena ada konstanta reaksi sangat besar (mis. 3×10⁷) 
        sehingga ada skala waktu cepat & lambat yang berbeda jauh.<br>
        • <strong>Metode Eksplisit:</strong> Metode eksplisit seperti Euler cenderung tidak stabil kecuali memakai 
        step size (h) sangat kecil, yang membuat komputasi tidak efisien.<br>
        • <strong>Solver Stiff:</strong> Solver stiff (BDF/Radau/LSODA) lebih stabil dan biasanya lebih efisien 
        dengan jumlah evaluasi fungsi (nfev) yang lebih masuk akal.
    </div>
    """, unsafe_allow_html=True)

else:
    st.markdown("""
    <div class="info-box">
        <h4 style="margin-top: 0;">👋 Selamat Datang!</h4>
        <p>Atur parameter simulasi di <strong>sidebar kiri</strong>, kemudian klik tombol <strong>🚀 Jalankan Simulasi</strong> 
        untuk memulai analisis sistem Robertson.</p>
        <p><strong>Tips:</strong> Gunakan mode "log" untuk domain waktu yang besar (tf > 1) agar grafik lebih informatif.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Informasi tentang sistem Robertson
    with st.expander("ℹ️ Tentang Sistem Robertson"):
        st.markdown("""
        **Sistem Robertson** adalah sistem ODE stiff yang digunakan sebagai benchmark untuk menguji 
        metode numerik penyelesaian persamaan diferensial biasa (ODE).
        
        **Persamaan Sistem:**
        - dy₁/dt = -0.04·y₁ + 10⁴·y₂·y₃
        - dy₂/dt = 0.04·y₁ - 10⁴·y₂·y₃ - 3×10⁷·y₂²
        - dy₃/dt = 3×10⁷·y₂²
        
        Sistem ini menggambarkan reaksi kimia dengan konstanta reaksi yang sangat berbeda, 
        membuat sistem menjadi "stiff" dan memerlukan metode khusus untuk penyelesaiannya.
        """)
