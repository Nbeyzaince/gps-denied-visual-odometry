import os
import matplotlib.pyplot as plt
import numpy as np


class TrajectoryEvaluator:
    """Uçuş sonunda gerçek rota (Ground Truth) ile tahmin edilen rotayı karşılaştırır,

    ATE (Absolute Trajectory Error) hesaplar ve akademik grafik raporu üretir.
    """

    def __init__(self, gt_path="data/ground_truth.csv"):
        self.gt_path = gt_path

    def _align_and_scale(self, gt_pts, est_pts):
        """Monoküler kamerada mutlak ölçek bilinmediği için Umeyama/RMS ölçek hizalaması yapar."""
        n = min(len(gt_pts), len(est_pts))
        gt = gt_pts[:n]
        est = est_pts[:n]

        # Merkezle (0,0 noktasına çek)
        gt_centered = gt - gt[0]
        est_centered = est - est[0]

        # Ölçek faktörü (Scale alignment)
        norm_gt = np.linalg.norm(gt_centered)
        norm_est = np.linalg.norm(est_centered)
        scale = (norm_gt / norm_est) if norm_est > 1e-6 else 1.0

        est_scaled = est_centered * scale
        return gt_centered, est_scaled

    def generate_report(
        self, raw_traj, kf_traj, inlier_history, jam_frame=90, save_dir="results"
    ):
        os.makedirs(save_dir, exist_ok=True)

        if not os.path.exists(self.gt_path):
            print("Uyari: Ground truth dosyasi bulunamadi, rapor atlandi.")
            return

        gt_data = np.loadtxt(self.gt_path, delimiter=",", skiprows=1)
        gt_xy = gt_data[:, 1:3]

        raw_xz = np.array([(p[0], p[2]) for p in raw_traj])
        kf_xz = np.array(kf_traj)

        gt_aligned, raw_aligned = self._align_and_scale(gt_xy, raw_xz)
        _, kf_aligned = self._align_and_scale(gt_xy, kf_xz)

        n = len(gt_aligned)
        # Kare bazlı Öklid hatası (ATE)
        raw_errors = np.linalg.norm(gt_aligned - raw_aligned, axis=1)
        kf_errors = np.linalg.norm(gt_aligned - kf_aligned, axis=1)

        rmse_raw = np.sqrt(np.mean(raw_errors**2))
        rmse_kf = np.sqrt(np.mean(kf_errors**2))

        # 3 Panelli Akademik Grafik Çizimi
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
        fig.suptitle(
            "GPS-Denied UAV Visual Odometry - Ucus ve Hata Analiz Raporu",
            fontsize=14,
            fontweight="bold",
        )

        # 1. Panel: Kuş Bakışı Rota Karşılaştırması
        axes[0].plot(
            gt_aligned[:, 0],
            gt_aligned[:, 1],
            "b--",
            linewidth=2,
            label="Gercek Rota (Ground Truth)",
        )
        axes[0].plot(
            raw_aligned[:, 0],
            raw_aligned[:, 1],
            "r-",
            alpha=0.5,
            label="Ham Visual Odometry",
        )
        axes[0].plot(
            kf_aligned[:, 0],
            kf_aligned[:, 1],
            "g-",
            linewidth=2.2,
            label="Kalman Filtreli VO",
        )
        axes[0].scatter([0], [0], color="black", s=60, zorder=5, label="Kalkis")
        axes[0].set_title("2B Kus Bakisi Rota Karsilastirmasi")
        axes[0].set_xlabel("X Konumu (piksel/birim)")
        axes[0].set_ylabel("Y/Z Konumu (piksel/birim)")
        axes[0].legend(loc="best", fontsize=8)
        axes[0].grid(True, linestyle=":", alpha=0.6)

        # 2. Panel: Mutlak Rota Hatası (ATE - Drift Analizi)
        frames = np.arange(n)
        axes[1].plot(
            frames,
            raw_errors,
            "r-",
            alpha=0.55,
            label=f"Ham VO RMSE: {rmse_raw:.2f}",
        )
        axes[1].plot(
            frames,
            kf_errors,
            "g-",
            linewidth=2,
            label=f"Kalman VO RMSE: {rmse_kf:.2f}",
        )
        axes[1].axvline(
            x=jam_frame,
            color="orange",
            linestyle="--",
            linewidth=1.5,
            label="GPS Jamming Baslangici",
        )
        axes[1].set_title("Mutlak Konum Hatasi (ATE Drift)")
        axes[1].set_xlabel("Kare (Frame)")
        axes[1].set_ylabel("Sapma Hatasi")
        axes[1].legend(loc="best", fontsize=8)
        axes[1].grid(True, linestyle=":", alpha=0.6)

        # 3. Panel: Görsel Takip Kararlılığı (Inlier Sayısı)
        axes[2].plot(
            np.arange(len(inlier_history)),
            inlier_history,
            color="purple",
            linewidth=1.5,
        )
        axes[2].axhline(
            y=15,
            color="red",
            linestyle="--",
            label="Kritik Failsafe Esigi (15)",
        )
        axes[2].set_title("RANSAC Guvenilir Nokta (Inlier) Kararliligi")
        axes[2].set_xlabel("Kare (Frame)")
        axes[2].set_ylabel("Inlier Sayisi")
        axes[2].legend(loc="best", fontsize=8)
        axes[2].grid(True, linestyle=":", alpha=0.6)

        plt.tight_layout()
        report_path = os.path.join(save_dir, "flight_analysis_report.png")
        plt.savefig(report_path, dpi=200)
        print(f"\n[RAPOR OLUSTURULDU] Grafik kaydedildi: {report_path}")
        print(
            f"Ham VO RMSE Hatasi: {rmse_raw:.2f} | Kalman Filtreli RMSE Hatasi: {rmse_kf:.2f}"
        )
        plt.show()