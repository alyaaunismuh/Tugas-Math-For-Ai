# ============================================================
# Verifikasi Math for AI: Kasus 1 (Bayes & Confusion Matrix)
# dan Kasus 2 (Naive Bayes). Tanpa library ML eksternal.
# ============================================================

# ===================== KASUS 1 =====================
def evaluasi_skrining(nama, N, prevalensi, sensitivitas, fpr):
    # 1) Jumlah pasien sakit dan sehat
    sakit = N * prevalensi
    sehat = N - sakit

    # 2) Komponen Confusion Matrix
    TP = sensitivitas * sakit      # sakit & terdeteksi positif
    FN = sakit - TP                # sakit & terdeteksi negatif
    FP = fpr * sehat               # sehat & terdeteksi positif
    TN = sehat - FP                # sehat & terdeteksi negatif

    # 3) Teorema Bayes: P(S|+) = P(+|S)P(S) / P(+)
    p_pos = sensitivitas * prevalensi + fpr * (1 - prevalensi)
    p_s_pos = (sensitivitas * prevalensi) / p_pos

    # 4) Metrik evaluasi
    accuracy    = (TP + TN) / N
    precision   = TP / (TP + FP)
    recall      = TP / (TP + FN)
    specificity = TN / (TN + FP)
    npv         = TN / (TN + FN)
    f1          = 2 * precision * recall / (precision + recall)

    # 5) Cetak hasil
    print("=" * 55)
    print(f"KASUS 1 - {nama} (Prevalensi = {prevalensi:.0%})")
    print("=" * 55)
    print(f"TP={TP:.0f}  FN={FN:.0f}  FP={FP:.0f}  TN={TN:.0f}")
    print(f"P(+)        : {p_pos:.4f}")
    print(f"P(S|+)      : {p_s_pos:.4f}  ({p_s_pos:.2%})")
    print(f"Accuracy    : {accuracy:.4f}")
    print(f"Precision   : {precision:.4f}")
    print(f"Recall      : {recall:.4f}")
    print(f"Specificity : {specificity:.4f}")
    print(f"NPV         : {npv:.4f}")
    print(f"F1-Score    : {f1:.4f}")
    # Bukti: Precision harus sama dengan P(S|+)
    print(f"Precision == P(S|+) ? {abs(precision - p_s_pos) < 1e-12}")
    print()


# ===================== KASUS 2 =====================
jumlah = {"Tifus": 60, "Infeksi Virus": 140}   # data latih per kelas
total = sum(jumlah.values())                    # 200 pasien
ya = {                                          # jumlah pasien bergejala "Ya"
    "Tifus":         {"demam": 48, "lidah": 42, "mual": 36},
    "Infeksi Virus": {"demam": 28, "lidah": 14, "mual": 70},
}

def likelihood(kelas, gejala, nilai):
    p_ya = ya[kelas][gejala] / jumlah[kelas]
    return p_ya if nilai == "Ya" else 1 - p_ya   # aturan komplemen

def naive_bayes(nama, pasien):
    skor = {}
    for kelas in jumlah:
        s = jumlah[kelas] / total                 # prior P(kelas)
        for gejala, nilai in pasien.items():
            s *= likelihood(kelas, gejala, nilai) # kalikan likelihood
        skor[kelas] = s                           # skor = prior x likelihood

    evidence = sum(skor.values())                 # P(X) = jumlah semua skor
    posterior = {k: v / evidence for k, v in skor.items()}  # normalisasi
    diagnosis = max(posterior, key=posterior.get) # kelas posterior terbesar

    print("=" * 55)
    print(f"KASUS 2 - {nama}")
    print("=" * 55)
    print("Gejala :", pasien)
    for k in jumlah:
        print(f"Skor {k:<14}: {skor[k]:.4f}")
    print(f"Evidence P(X)        : {evidence:.4f}")
    for k in jumlah:
        print(f"P({k}|X) : {posterior[k]:.4f} ({posterior[k]:.2%})")
    print(f">> Diagnosis AI: {diagnosis.upper()}")
    print()


if __name__ == "__main__":
    evaluasi_skrining("Klinik Umum", 2000, 0.05, 0.90, 0.10)
    evaluasi_skrining("Daerah Endemis", 2000, 0.25, 0.90, 0.10)
    naive_bayes("Pasien A", {"demam": "Ya", "lidah": "Tidak", "mual": "Ya"})
    naive_bayes("Pasien B", {"demam": "Ya", "lidah": "Ya", "mual": "Tidak"})
