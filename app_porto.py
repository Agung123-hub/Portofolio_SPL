
import streamlit as st
import pandas as pd
import numpy as np


# Fungsi untuk membaca file CSV atau Excel
def baca_file(file):
    if file.name.lower().endswith(".csv"):
        data = pd.read_csv(file)
    else:
        data = pd.read_excel(file)

    return data


# Fungsi untuk memeriksa dan mengolah data
def olah_data(data):
    data["Simpul"] = data["Simpul"].astype(str).str.strip().str.upper()

    simpul = ["A", "B", "C", "D"]

    # Memastikan setiap simpul memiliki satu data
    if len(data) != 4 or set(data["Simpul"]) != set(simpul):
        raise ValueError(
            "Data harus berisi masing-masing satu baris untuk simpul A, B, C, dan D."
        )

    data = data.set_index("Simpul").loc[simpul].reset_index()

    data["Arus_Masuk"] = pd.to_numeric(
        data["Arus_Masuk"], errors="raise"
    )
    data["Arus_Keluar"] = pd.to_numeric(
        data["Arus_Keluar"], errors="raise"
    )

    if not np.isfinite(
        data[["Arus_Masuk", "Arus_Keluar"]].to_numpy()
    ).all():
        raise ValueError("Data arus tidak boleh kosong atau tak hingga.")

    b = (
        data["Arus_Masuk"].to_numpy(dtype=float)
        - data["Arus_Keluar"].to_numpy(dtype=float)
    )

    return data, b


# Fungsi untuk menghitung solusi SPL
def hitung_spl(A, b):
    matriks_augmented = np.column_stack((A, b))

    rank_A = np.linalg.matrix_rank(A)
    rank_augmented = np.linalg.matrix_rank(matriks_augmented)

    if rank_A == rank_augmented:
        # Solusi umum dengan x4 = t
        solusi_dasar = np.array([
            b[0],
            b[0] + b[1],
            b[0] + b[1] + b[2],
            0
        ])

        return rank_A, rank_augmented, solusi_dasar, True

    else:
        # Menghitung pendekatan jika sistem tidak konsisten
        solusi = np.linalg.pinv(A) @ b

        return rank_A, rank_augmented, solusi, False


# Tampilan dashboard
st.set_page_config(
    page_title="Penyelesaian SPL Margorejo",
    layout="wide"
)

st.title("Dashboard Penyelesaian SPL")
st.subheader("Simulasi Arus Lalu Lintas Simpang Margorejo, Surabaya")

st.write(
    "Dashboard ini digunakan untuk menyelesaikan Sistem Persamaan Linear "
    "berdasarkan model arus lalu lintas empat simpul."
)

st.info(
    "Data arus yang digunakan merupakan data asumsi untuk pemodelan, "
    "bukan hasil pengamatan langsung."
)


# Matriks koefisien sesuai model kelompok
A = np.array([
    [1,  0,  0, -1],
    [-1, 1,  0,  0],
    [0, -1,  1,  0],
    [0,  0, -1,  1]
], dtype=float)


# Menampilkan matriks koefisien
st.subheader("1. Matriks Koefisien")

st.write("Matriks A:")

st.latex(
    r"A = \begin{bmatrix}"
    r"1 & 0 & 0 & -1 \\"
    r"-1 & 1 & 0 & 0 \\"
    r"0 & -1 & 1 & 0 \\"
    r"0 & 0 & -1 & 1"
    r"\end{bmatrix}"
)


# Upload data
st.subheader("2. Input Data Arus")

file = st.file_uploader(
    "Upload file CSV atau Excel",
    type=["csv", "xlsx", "xls"]
)

if file is not None:
    try:
        data = baca_file(file)

        # Memastikan kolom tersedia
        kolom_wajib = [
            "Simpul",
            "Arus_Masuk",
            "Arus_Keluar"
        ]

        if not all(kolom in data.columns for kolom in kolom_wajib):
            st.error(
                "File harus memiliki kolom: Simpul, Arus_Masuk, dan Arus_Keluar."
            )

        else:
            data, b = olah_data(data)

            st.write("Data arus lalu lintas:")
            st.dataframe(data, use_container_width=True)

            # Menampilkan vektor b
            st.subheader("3. Membentuk Vektor Konstanta")

            st.write("Vektor b = Arus Masuk - Arus Keluar")

            st.latex(
                r"b = \begin{bmatrix}"
                + " \\\\ ".join(f"{nilai:g}" for nilai in b)
                + r"\end{bmatrix}"
            )

            # Menghitung SPL
            rank_A, rank_aug, solusi, konsisten = hitung_spl(A, b)

            st.subheader("4. Hasil Penyelesaian SPL")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Rank Matriks A", rank_A)

            with col2:
                st.metric("Rank Matriks Augmented", rank_aug)

            if konsisten:
                st.success("Sistem Persamaan Linear Konsisten")

                st.write("Solusi umum SPL:")

                st.latex(
                    r"x = \begin{bmatrix}"
                    + " \\\\ ".join(f"{nilai:g}" for nilai in solusi)
                    + r"\end{bmatrix}"
                    + r"+ t\begin{bmatrix}1\\1\\1\\1\end{bmatrix}"
                )

                st.write(
                    "Dengan demikian, solusi masing-masing variabel adalah:"
                )

                hasil = pd.DataFrame({
                    "Variabel": ["x1", "x2", "x3", "x4"],
                    "Solusi": [
                        f"{solusi[0]:g} + t",
                        f"{solusi[1]:g} + t",
                        f"{solusi[2]:g} + t",
                        "t"
                    ]
                })

                st.dataframe(hasil, use_container_width=True)

                st.write("Contoh solusi dengan t = 0:")

                contoh = pd.DataFrame({
                    "Variabel": ["x1", "x2", "x3", "x4"],
                    "Nilai": solusi
                })

                st.dataframe(contoh, use_container_width=True)

            else:
                st.warning("Sistem Persamaan Linear tidak konsisten.")

                st.write("Pendekatan solusi menggunakan pseudoinverse:")

                st.write(
                    pd.DataFrame({
                        "Variabel": ["x1", "x2", "x3", "x4"],
                        "Nilai": solusi
                    })
                )

                residual = b - A @ solusi

                st.write(
                    f"Norm residual: {np.linalg.norm(residual):.4f}"
                )

    except Exception as e:
        st.error(f"Terjadi kesalahan: {e}")

else:
    st.info("Silakan upload file data arus lalu lintas untuk memulai.")
