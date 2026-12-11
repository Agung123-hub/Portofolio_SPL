
import streamlit as st
import pandas as pd
import numpy as np


# Fungsi-fungsi bantu

def baca_file(file):
    """Membaca file CSV atau Excel menjadi DataFrame."""
    if file.name.lower().endswith(".csv"):
        return pd.read_csv(file, sep=None, engine="python")
    return pd.read_excel(file)


def bangun_matriks(df, kolom_masuk, kolom_keluar):
    """Membentuk matriks A dan vektor b dari data arus lalu lintas."""

    urutan = ["A", "B", "C", "D"]

    if "Simpul" not in df.columns:
        raise ValueError("Kolom Simpul tidak ditemukan.")

    if len(df) != 4:
        raise ValueError("Data harus memiliki tepat 4 baris.")

    data = df.copy()
    data["Simpul"] = data["Simpul"].astype(str).str.strip().str.upper()

    if sorted(data["Simpul"].tolist()) != sorted(urutan):
        raise ValueError("Simpul harus terdiri dari A, B, C, dan D.")

    data = data.set_index("Simpul").loc[urutan].reset_index()

    data_arus = data[[kolom_masuk, kolom_keluar]].apply(
        pd.to_numeric, errors="raise"
    )

    if data_arus.isnull().any().any():
        raise ValueError("Terdapat data arus yang kosong.")

    masuk = data_arus[kolom_masuk].to_numpy(dtype=float)
    keluar = data_arus[kolom_keluar].to_numpy(dtype=float)

    if not np.isfinite(masuk).all() or not np.isfinite(keluar).all():
        raise ValueError("Data arus harus berupa angka yang valid.")

    # Matriks koefisien SPL
    A = np.array([
        [ 1,  0,  0, -1],
        [-1,  1,  0,  0],
        [ 0, -1,  1,  0],
        [ 0,  0, -1,  1]
    ], dtype=float)

    # Selisih arus eksternal
    b = masuk - keluar

    return data, A, b, masuk, keluar


def selesaikan_spl(A, b):
    """Menyelesaikan SPL dan memeriksa konsistensinya."""

    rank_A = np.linalg.matrix_rank(A)
    Ab = np.column_stack([A, b])
    rank_Ab = np.linalg.matrix_rank(Ab)

    # Pseudoinvers Moore-Penrose
    x_pinv = np.linalg.pinv(A) @ b

    # Residual
    residual = b - A @ x_pinv

    konsisten = rank_A == rank_Ab

    hasil = {
        "rank_A": rank_A,
        "rank_Ab": rank_Ab,
        "konsisten": konsisten,
        "x_pinv": x_pinv,
        "residual": residual,
        "norm_residual": np.linalg.norm(residual)
    }

    if konsisten:
        # Solusi partikular dengan x4 = 0
        x0 = np.array([
            b[0],
            b[0] + b[1],
            b[0] + b[1] + b[2],
            0.0
        ])

        # Solusi norma minimum
        t_min = -np.mean(x0)
        x_min = x0 + t_min * np.ones(4)

        hasil["x0"] = x0
        hasil["t_min"] = t_min
        hasil["x_min"] = x_min

    return hasil


# Tampilan utama

st.set_page_config(
    page_title="SPL Margorejo",
    layout="wide"
)

st.title("Penyelesaian SPL Lalu Lintas Simpang Margorejo")
st.caption(
    "Pemodelan arus lalu lintas menggunakan Sistem Persamaan Linier "
    "dan matriks Ax = b."
)

file = st.file_uploader(
    "Unggah file data (CSV / Excel)",
    type=["csv", "xlsx", "xls"]
)

if file is not None:

    try:
        df = baca_file(file)
    except Exception as e:
        st.error(f"Gagal membaca file: {e}")
        st.stop()

    st.subheader("1. Data yang diunggah")
    st.dataframe(df, use_container_width=True)

    # Memilih kolom
    kolom_numerik = df.select_dtypes(include="number").columns.tolist()

    if len(kolom_numerik) < 2:
        st.error("Data harus memiliki minimal 2 kolom numerik.")
        st.stop()

    st.subheader("2. Pilih variabel arus")

    col1, col2 = st.columns(2)

    with col1:
        default_masuk = (
            kolom_numerik.index("Arus_Masuk")
            if "Arus_Masuk" in kolom_numerik else 0
        )

        kolom_masuk = st.selectbox(
            "Kolom arus masuk",
            kolom_numerik,
            index=default_masuk
        )

    with col2:
        pilihan_keluar = [
            k for k in kolom_numerik if k != kolom_masuk
        ]

        default_keluar = (
            pilihan_keluar.index("Arus_Keluar")
            if "Arus_Keluar" in pilihan_keluar else 0
        )

        kolom_keluar = st.selectbox(
            "Kolom arus keluar",
            pilihan_keluar,
            index=default_keluar
        )

    kapasitas = st.sidebar.number_input(
        "Kapasitas maksimum ruas (kend/menit)",
        min_value=1.0,
        value=80.0
    )

    # Tombol perhitungan
    if st.button("Selesaikan SPL", type="primary"):

        try:
            data, A, b, masuk, keluar = bangun_matriks(
                df, kolom_masuk, kolom_keluar
            )

            hasil = selesaikan_spl(A, b)

            st.session_state["hasil"] = {
                "file": file.name,
                "A": A,
                "b": b,
                "data": data,
                "masuk": masuk,
                "keluar": keluar,
                "hasil": hasil,
                "kapasitas": kapasitas
            }

        except Exception as e:
            st.session_state.pop("hasil", None)
            st.error(f"Terjadi kesalahan: {e}")

    # Menampilkan hasil
    h = st.session_state.get("hasil")

    if h and h["file"] == file.name:

        A = h["A"]
        b = h["b"]
        hasil = h["hasil"]

        st.subheader("3. Pembentukan matriks SPL")

        c1, c2 = st.columns(2)

        with c1:
            st.markdown("**Matriks koefisien A**")
            st.dataframe(
                pd.DataFrame(
                    A,
                    columns=["x1", "x2", "x3", "x4"],
                    index=["A", "B", "C", "D"]
                )
            )

        with c2:
            st.markdown("**Vektor konstanta b**")
            st.dataframe(
                pd.DataFrame(
                    b,
                    columns=["b"],
                    index=["A", "B", "C", "D"]
                )
            )

        st.subheader("4. Pemeriksaan konsistensi SPL")

        c1, c2, c3 = st.columns(3)

        c1.metric("Rank(A)", hasil["rank_A"])
        c2.metric("Rank([A | b])", hasil["rank_Ab"])
        c3.metric("Total selisih neto", f"{np.sum(b):.2f}")

        if hasil["konsisten"]:

            st.success(
                f"Sistem Konsisten (Rank = {hasil['rank_A']})."
            )

            st.markdown("**Solusi umum SPL**")

            x0 = hasil["x0"]

            st.latex(
                rf"x(t) = "
                rf"\begin{{bmatrix}}"
                rf"{x0[0]:g}+t\\"
                rf"{x0[1]:g}+t\\"
                rf"{x0[2]:g}+t\\"
                rf"t"
                rf"\end{{bmatrix}}"
            )

            st.markdown("**Parameter bebas t**")

            batas_bawah = np.max(-x0)
            batas_atas = np.min(h["kapasitas"] - x0)

            if batas_bawah <= batas_atas:

                t = st.slider(
                    "Atur nilai t = x4 (kend/menit)",
                    min_value=float(batas_bawah),
                    max_value=float(batas_atas),
                    value=float(np.clip(0, batas_bawah, batas_atas)),
                    step=0.5
                )

                x = x0 + t * np.ones(4)

                st.info(
                    f"Solusi untuk t = {t:.2f}: {x}"
                )

                st.caption(
                    f"Rentang parameter fisik: "
                    f"{batas_bawah:.2f} ≤ t ≤ {batas_atas:.2f}"
                )

            else:
                st.warning(
                    "Tidak ada rentang parameter yang memenuhi "
                    "batas arus non-negatif dan kapasitas."
                )
                x = x0

            st.markdown("**Solusi dengan norma minimum**")

            st.write(
                f"Parameter minimum-norma: t = {hasil['t_min']:.4f}"
            )

            st.write(
                f"x minimum = {hasil['x_min']}"
            )

            st.caption(
                "Solusi norma minimum matematis tidak selalu memenuhi "
                "batas fisik arus kendaraan."
            )

        else:

            st.warning(
                "Sistem Tidak Konsisten! Tidak terdapat solusi eksak."
            )

            st.markdown(
                "**Solusi Kuadrat Terkecil menggunakan Pseudoinvers**"
            )

            st.write(
                f"x̂ = A⁺b = {hasil['x_pinv']}"
            )

            st.write(
                f"Residual = {hasil['residual']}"
            )

            st.metric(
                "Norma residual ||r||₂",
                f"{hasil['norm_residual']:.4f}"
            )

        # Evaluasi hasil
        st.subheader("5. Evaluasi hasil perhitungan")

        if hasil["konsisten"]:
            x_hasil = x
        else:
            x_hasil = hasil["x_pinv"]

        y_prediksi = A @ x_hasil
        residual = b - y_prediksi

        nama_ruas = [
            "A → B",
            "B → C",
            "C → D",
            "D → A"
        ]

        df_solusi = pd.DataFrame({
            "Variabel": ["x1", "x2", "x3", "x4"],
            "Ruas": nama_ruas,
            "Arus (kend/menit)": x_hasil
        })

        st.markdown("**Hasil solusi arus internal**")
        st.dataframe(df_solusi, hide_index=True)

        c1, c2 = st.columns(2)

        c1.metric(
            "Norma residual",
            f"{np.linalg.norm(residual):.4f}"
        )

        c2.metric(
            "Jumlah kuadrat residual",
            f"{np.sum(residual**2):.4f}"
        )

        st.markdown("**Perbandingan nilai aktual dan hasil perhitungan**")

        df_pred = pd.DataFrame({
            "Simpul": ["A", "B", "C", "D"],
            "Aktual (b)": b,
            "Hasil (Ax)": y_prediksi,
            "Residual": residual
        })

        st.dataframe(df_pred, hide_index=True)

        st.download_button(
            "Unduh hasil perhitungan (CSV)",
            df_pred.to_csv(index=False).encode("utf-8"),
            file_name="hasil_spl_margorejo.csv",
            mime="text/csv"
        )

else:
    st.info(
        "Silakan unggah file CSV/Excel terlebih dahulu."
    )
