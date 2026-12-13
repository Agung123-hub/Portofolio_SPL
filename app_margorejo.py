
import streamlit as st
import pandas as pd
import numpy as np

from scipy.linalg import lu
from scipy.sparse import csr_matrix


# ==========================================
# PENGATURAN HALAMAN
# ==========================================

st.set_page_config(
    page_title="SPL Lalu Lintas Margorejo",
    page_icon="🚦",
    layout="wide"
)

st.title("Dashboard SPL Lalu Lintas Simpang Margorejo")
st.write(
    "Program ini digunakan untuk mengolah data arus lalu lintas "
    "dari empat simpul menggunakan sistem persamaan linear."
)


# ==========================================
# MATRIKS A
# ==========================================

A = np.array([
    [1,  0,  0, -1],
    [-1, 1,  0,  0],
    [0, -1, 1,  0],
    [0,  0, -1, 1]
], dtype=float)

nama_simpul = ["A", "B", "C", "D"]


# ==========================================
# INPUT DATA CSV / EXCEL
# ==========================================

st.sidebar.header("Input Data")

file = st.sidebar.file_uploader(
    "Upload file CSV atau Excel",
    type=["csv", "xlsx", "xls"]
)

if file is None:
    st.info("Silakan upload file CSV atau Excel untuk memulai perhitungan.")
    st.stop()


# Membaca file
try:
    nama_file = file.name.lower()

    if nama_file.endswith(".csv"):
        df = pd.read_csv(file, sep=None, engine="python")
    else:
        df = pd.read_excel(file)

except Exception as e:
    st.error(f"File tidak dapat dibaca: {e}")
    st.stop()


# ==========================================
# VALIDASI DATA
# ==========================================

kolom_wajib = [
    "Simpul",
    "Arus_Masuk",
    "Arus_Keluar"
]

kolom_hilang = [
    kolom for kolom in kolom_wajib
    if kolom not in df.columns
]

if kolom_hilang:
    st.error(
        "Kolom berikut belum ditemukan dalam file: "
        + ", ".join(kolom_hilang)
    )
    st.write("Kolom yang tersedia:", list(df.columns))
    st.stop()


# Mengambil kolom yang diperlukan
data = df[kolom_wajib].copy()

# Membersihkan nama simpul
data["Simpul"] = data["Simpul"].astype(str).str.strip().str.upper()

# Memastikan setiap simpul hanya muncul satu kali
if data["Simpul"].duplicated().any():
    st.error("Terdapat nama simpul yang sama lebih dari satu kali.")
    st.stop()

# Memastikan hanya ada simpul A, B, C, dan D
if set(data["Simpul"]) != set(nama_simpul) or len(data) != 4:
    st.error("Data harus berisi tepat empat simpul: A, B, C, dan D.")
    st.stop()

# Mengurutkan data menjadi A, B, C, D
data["Simpul"] = pd.Categorical(
    data["Simpul"],
    categories=nama_simpul,
    ordered=True
)

data = data.sort_values("Simpul").reset_index(drop=True)

# Mengubah data arus menjadi angka
for kolom in ["Arus_Masuk", "Arus_Keluar"]:
    data[kolom] = pd.to_numeric(data[kolom], errors="coerce")

if data[["Arus_Masuk", "Arus_Keluar"]].isna().any().any():
    st.error("Data arus harus berupa angka dan tidak boleh kosong.")
    st.stop()

if not np.isfinite(data[["Arus_Masuk", "Arus_Keluar"]].to_numpy()).all():
    st.error("Data arus mengandung nilai yang tidak valid.")
    st.stop()

if (data[["Arus_Masuk", "Arus_Keluar"]] < 0).any().any():
    st.error("Data arus tidak boleh bernilai negatif.")
    st.stop()


# ==========================================
# MEMBENTUK VEKTOR b
# ==========================================

arus_masuk = data["Arus_Masuk"].to_numpy(dtype=float)
arus_keluar = data["Arus_Keluar"].to_numpy(dtype=float)

b = arus_masuk - arus_keluar

st.success("Data berhasil dibaca dan siap dihitung.")

st.subheader("Data Arus Lalu Lintas")
st.dataframe(data, use_container_width=True)

st.write("Vektor arus masuk dikurangi arus keluar:")

df_b = pd.DataFrame({
    "Simpul": nama_simpul,
    "Arus Masuk": arus_masuk,
    "Arus Keluar": arus_keluar,
    "Hasil (b)": b
})

st.dataframe(df_b, use_container_width=True)


# ==========================================
# MENAMPILKAN MODEL MATEMATIKA
# ==========================================

st.subheader("Model Persamaan Linear")

st.write("Matriks A:")

st.latex(
    r"A = \begin{bmatrix}"
    r"1&0&0&-1\\"
    r"-1&1&0&0\\"
    r"0&-1&1&0\\"
    r"0&0&-1&1"
    r"\end{bmatrix}"
)

st.write("Vektor b:")

st.latex(
    r"b = \begin{bmatrix}"
    + r"\\".join([f"{nilai:.2f}" for nilai in b])
    + r"\end{bmatrix}"
)

st.write("Sistem persamaan yang digunakan:")

st.latex(r"Ax=b")


# ==========================================
# PERHITUNGAN DASAR
# ==========================================

rank_A = np.linalg.matrix_rank(A)
rank_Ab = np.linalg.matrix_rank(np.column_stack((A, b)))

konsisten = rank_A == rank_Ab

st.subheader("Pemeriksaan Sistem Persamaan")

col1, col2 = st.columns(2)

with col1:
    st.metric("Rank Matriks A", rank_A)

with col2:
    st.metric("Rank Matriks Gabungan [A|b]", rank_Ab)

if konsisten:
    st.success("Sistem persamaan memiliki solusi.")
else:
    st.warning(
        "Sistem persamaan tidak memiliki solusi tepat. "
        "Perhitungan dilanjutkan menggunakan metode kuadrat terkecil."
    )


# ==========================================
# TUGAS 1
# KEBEBASAN LINEAR KOLOM
# ==========================================

st.header("1. Ketergantungan Linear Kolom Matriks")

kolom_A = [A[:, i] for i in range(4)]

st.write("Kolom-kolom matriks A:")

for i, kolom in enumerate(kolom_A):
    st.write(f"Kolom {i + 1}: {kolom}")

st.write("Hubungan antar kolom:")

st.latex(r"A_1 + A_2 + A_3 + A_4 = 0")

st.write(
    "Artinya, keempat kolom memiliki hubungan ketergantungan linear. "
    "Tiga kolom pertama dapat digunakan sebagai basis ruang kolom."
)

basis_kolom = A[:, :3]

st.write("Basis ruang kolom:")

st.write(basis_kolom)

st.write("Dimensi ruang kolom:")

st.success(f"Dimensi Col(A) = {rank_A}")

st.write("Rank matriks A:")

st.success(f"Rank(A) = {rank_A}")


# ==========================================
# TUGAS 2
# KONSISTENSI, NULL SPACE, SOLUSI UMUM
# ==========================================

st.header("2. Konsistensi dan Solusi Umum")

st.write("Syarat konsistensi sistem:")

st.latex(r"\operatorname{rank}(A)=\operatorname{rank}([A|b])")

st.write(
    "Untuk matriks ini, jumlah seluruh komponen vektor b harus sama dengan nol."
)

jumlah_b = np.sum(b)

st.metric("Jumlah seluruh komponen b", f"{jumlah_b:.4f}")

if np.isclose(jumlah_b, 0):
    st.success("Syarat konsistensi terpenuhi.")
else:
    st.warning("Syarat konsistensi tidak terpenuhi.")

# Basis null space
basis_null = np.ones(4)

st.write("Basis Null Space:")

st.latex(
    r"\operatorname{Null}(A)"
    r"=\operatorname{span}\left\{"
    r"\begin{bmatrix}1\\1\\1\\1\end{bmatrix}"
    r"\right\}"
)

st.write(
    "Artinya, jika setiap komponen x ditambah dengan nilai yang sama, "
    "hasil perkalian Ax tidak berubah."
)

# Solusi umum
if konsisten:

    x_dasar = np.array([
        b[0],
        b[0] + b[1],
        b[0] + b[1] + b[2],
        0
    ])

    st.write("Bentuk solusi umum:")

    st.latex(
        r"x = "
        r"\begin{bmatrix}"
        + r"\\".join([f"{nilai:.2f}" for nilai in x_dasar])
        + r"\end{bmatrix}"
        + r"+t"
        + r"\begin{bmatrix}1\\1\\1\\1\end{bmatrix}"
    )

    st.write("Nilai parameter t:")

    batas_t = float(np.max(-x_dasar))

    t_val = st.number_input(
        "Masukkan nilai t",
        value=float(max(0, batas_t)),
        step=1.0
    )

    x_umum = x_dasar + t_val * basis_null

    st.write("Hasil solusi umum:")

    st.dataframe(
        pd.DataFrame({
            "Variabel": ["x1", "x2", "x3", "x4"],
            "Nilai": x_umum
        }),
        use_container_width=True
    )

    st.write(
        f"Agar semua nilai arus tidak negatif, t harus bernilai "
        f"minimal {batas_t:.2f}."
    )

    if t_val < batas_t:
        st.warning("Nilai t membuat salah satu arus bernilai negatif.")
    else:
        st.success("Nilai t memenuhi batas nonnegatif untuk semua arus.")

else:
    st.warning(
        "Solusi umum tidak tersedia karena sistem tidak konsisten."
    )


# ==========================================
# TUGAS 3
# VEKTOR ORTOGONAL DAN MINIMUM NORM
# ==========================================

st.header("3. Vektor Ortogonal dan Solusi Minimum Norm")

st.write(
    "Vektor yang ortogonal terhadap setiap baris matriks A "
    "dapat diperoleh dari Null Space A."
)

v_ortogonal = np.ones(4)

st.write("Vektor ortogonal:")

st.latex(
    r"v=\begin{bmatrix}1\\1\\1\\1\end{bmatrix}"
)

st.write("Pemeriksaan A dikalikan v:")

hasil_ortogonal = A @ v_ortogonal

st.write(hasil_ortogonal)

if np.allclose(hasil_ortogonal, 0):
    st.success("Vektor tersebut ortogonal terhadap setiap baris A.")

# Minimum norm
x_minimum = np.linalg.pinv(A) @ b

st.write("Solusi minimum norm:")

st.dataframe(
    pd.DataFrame({
        "Variabel": ["x1", "x2", "x3", "x4"],
        "Nilai": x_minimum
    }),
    use_container_width=True
)

st.write(
    "Solusi minimum norm adalah solusi yang memiliki panjang vektor "
    "paling kecil di antara solusi kuadrat terkecil."
)

st.metric(
    "Panjang vektor minimum norm",
    f"{np.linalg.norm(x_minimum):.4f}"
)

if konsisten:
    st.caption(
        "Untuk sistem yang konsisten, solusi minimum norm merupakan "
        "solusi tepat dengan panjang vektor terkecil."
    )
else:
    st.caption(
        "Karena sistem tidak konsisten, hasil ini merupakan solusi "
        "kuadrat terkecil dengan norma paling kecil."
    )


# ==========================================
# TUGAS 4
# SISTEM TIDAK KONSISTEN DAN LEAST SQUARES
# ==========================================

st.header("4. Sistem Tidak Konsisten dan Least Squares")

st.write(
    "Pada bagian ini, satu data arus masuk diubah untuk melihat "
    "pengaruhnya terhadap konsistensi sistem."
)

simpul_ubah = st.selectbox(
    "Pilih simpul yang ingin diubah",
    nama_simpul
)

perubahan = st.number_input(
    "Perubahan arus masuk",
    value=1.0,
    step=1.0
)

indeks = nama_simpul.index(simpul_ubah)

b_baru = b.copy()
b_baru[indeks] += perubahan

rank_baru = np.linalg.matrix_rank(
    np.column_stack((A, b_baru))
)

st.write("Vektor b setelah perubahan:")

st.write(b_baru)

rank_gabungan_baru = rank_baru

st.metric("Rank A", rank_A)
st.metric("Rank [A|b baru]", rank_gabungan_baru)

if rank_A == rank_gabungan_baru:
    st.success("Sistem masih konsisten.")
else:
    st.warning("Sistem menjadi tidak konsisten.")

# Least squares
x_ls = np.linalg.lstsq(A, b_baru, rcond=None)[0]

# Residual
residual = A @ x_ls - b_baru

st.write("Solusi Least Squares:")

st.dataframe(
    pd.DataFrame({
        "Variabel": ["x1", "x2", "x3", "x4"],
        "Nilai": x_ls
    }),
    use_container_width=True
)

st.write("Residual:")

st.write(residual)

st.metric(
    "Norma residual",
    f"{np.linalg.norm(residual):.6f}"
)

st.write(
    "Residual menunjukkan selisih antara hasil perhitungan "
    "dan data yang digunakan."
)


# ==========================================
# TUGAS 5
# EIGENVALUE DAN EIGENVECTOR
# ==========================================

st.header("5. Eigenvalue, Eigenvector, dan Diagonalisasi")

eigen_values, eigen_vectors = np.linalg.eig(A)

st.write("Eigenvalue:")

st.write(eigen_values)

st.write("Eigenvector:")

st.write(eigen_vectors)

# Matriks diagonal
D = np.diag(eigen_values)

st.write("Matriks diagonal D:")

st.write(D)

st.write("Pemeriksaan diagonalisasi:")

st.latex(r"A=PDP^{-1}")

if np.linalg.matrix_rank(eigen_vectors) == 4:
    hasil_diagonalisasi = (
        eigen_vectors @ D @ np.linalg.inv(eigen_vectors)
    )

    error_diagonal = np.linalg.norm(A - hasil_diagonalisasi)

    st.write("Hasil P D P⁻¹:")

    st.write(hasil_diagonalisasi)

    st.metric(
        "Selisih hasil diagonalisasi",
        f"{error_diagonal:.8f}"
    )

    st.success(
        "Matriks A dapat didiagonalisasi menggunakan bilangan kompleks."
    )
else:
    st.warning(
        "Matriks eigenvector tidak memiliki rank penuh, "
        "sehingga tidak dapat digunakan untuk diagonalisasi."
    )

st.caption(
    "Matriks A memiliki pasangan eigenvalue kompleks. "
    "Karena itu, diagonalisasi dilakukan pada bilangan kompleks."
)


# ==========================================
# TUGAS 6
# TRANSFORMASI LINEAR
# ==========================================

st.header("6. Transformasi Linear")

st.write("Transformasi linear yang digunakan:")

st.latex(r"T(x)=Ax")

st.write(
    "Kernel merupakan kumpulan vektor x yang menghasilkan Ax = 0."
)

st.latex(
    r"\operatorname{Ker}(T)"
    r"=\operatorname{span}\left\{"
    r"\begin{bmatrix}1\\1\\1\\1\end{bmatrix}"
    r"\right\}"
)

st.write(
    "Range merupakan ruang hasil dari perkalian matriks A dengan vektor x."
)

st.write("Rank dan Nullity:")

nullity_A = 4 - rank_A

col1, col2 = st.columns(2)

with col1:
    st.metric("Rank", rank_A)

with col2:
    st.metric("Nullity", nullity_A)

st.write("Pemeriksaan teorema Rank-Nullity:")

st.latex(r"\operatorname{rank}(A)+\operatorname{nullity}(A)=4")

st.success(
    f"{rank_A} + {nullity_A} = {rank_A + nullity_A}"
)


# ==========================================
# TUGAS 7
# LU, SINGULAR VALUE, DAN SPARSITY
# ==========================================

st.header("7. LU Decomposition, Singular Value, dan Sparsity")

# LU decomposition
P_lu, L_lu, U_lu = lu(A)

st.subheader("A. LU Decomposition")

st.write("Matriks P:")

st.write(P_lu)

st.write("Matriks L:")

st.write(L_lu)

st.write("Matriks U:")

st.write(U_lu)

hasil_lu = P_lu @ L_lu @ U_lu

st.write("Pemeriksaan P × L × U:")

st.write(hasil_lu)

st.metric(
    "Selisih dekomposisi LU",
    f"{np.linalg.norm(A - hasil_lu):.8f}"
)

st.write(
    "Karena matriks A bersifat singular, terdapat pivot nol "
    "pada proses eliminasi tanpa pertukaran baris."
)

# Menampilkan pivot tanpa pivoting
U_tanpa_pivot = A.copy()
pivot = []

for i in range(4):
    pivot_value = U_tanpa_pivot[i, i]
    pivot.append(pivot_value)

    if abs(pivot_value) < 1e-10:
        break

    for j in range(i + 1, 4):
        faktor = U_tanpa_pivot[j, i] / pivot_value
        U_tanpa_pivot[j, i:] -= faktor * U_tanpa_pivot[i, i:]

st.write("Nilai pivot tanpa pertukaran baris:")

st.write(pivot)

st.write("Matriks hasil eliminasi:")

st.write(U_tanpa_pivot)

st.caption(
    "Pivot terakhir bernilai nol, sehingga matriks tidak memiliki "
    "invers dan tidak dapat difaktorkan menjadi LU tanpa pivot "
    "dengan semua pivot diagonal tidak nol."
)


# Singular Value
st.subheader("B. Singular Value")

singular_values = np.linalg.svd(A, compute_uv=False)

st.write("Nilai singular matriks A:")

st.write(singular_values)

st.write(
    "Nilai singular digunakan untuk melihat ukuran pengaruh "
    "matriks terhadap vektor."
)


# Sparsity
st.subheader("C. Sparsity Matriks")

jumlah_elemen = A.size
jumlah_nol = np.count_nonzero(A == 0)
jumlah_nonzero = np.count_nonzero(A)

persentase_nol = (jumlah_nol / jumlah_elemen) * 100
persentase_nonzero = (jumlah_nonzero / jumlah_elemen) * 100

st.write("Matriks A:")

st.write(A)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Jumlah elemen", jumlah_elemen)

with col2:
    st.metric("Jumlah elemen nol", jumlah_nol)

with col3:
    st.metric("Jumlah elemen bukan nol", jumlah_nonzero)

st.metric("Persentase elemen nol", f"{persentase_nol:.2f}%")

st.metric(
    "Persentase elemen bukan nol",
    f"{persentase_nonzero:.2f}%"
)

# Perbandingan ukuran penyimpanan
matriks_csr = csr_matrix(A)

ukuran_dense = A.nbytes

ukuran_csr = (
    matriks_csr.data.nbytes
    + matriks_csr.indices.nbytes
    + matriks_csr.indptr.nbytes
)

st.write("Perbandingan ukuran penyimpanan:")

col1, col2 = st.columns(2)

with col1:
    st.metric("Dense", f"{ukuran_dense} byte")

with col2:
    st.metric("CSR", f"{ukuran_csr} byte")

st.caption(
    "Untuk matriks berukuran kecil seperti 4×4, penyimpanan CSR "
    "belum tentu lebih hemat. Format ini lebih bermanfaat untuk "
    "matriks besar yang memiliki banyak elemen nol."
)


# ==========================================
# PENUTUP
# ==========================================

st.divider()

st.subheader("Kesimpulan Perhitungan")

st.write(f"- Rank matriks A adalah {rank_A}.")
st.write(f"- Rank matriks gabungan adalah {rank_Ab}.")
st.write(f"- Sistem awal {'konsisten' if konsisten else 'tidak konsisten'}.")
st.write(f"- Nullity matriks A adalah {nullity_A}.")
st.write(f"- Jumlah elemen nol matriks A adalah {jumlah_nol} dari {jumlah_elemen}.")

st.info(
    "Seluruh hasil perhitungan pada dashboard ini mengikuti data "
    "yang dimasukkan melalui file CSV atau Excel."
)
