import glob
import math
import os
import tkinter as tk
import cv2
import numpy as np
from PIL import Image, ImageTk


class UAVGroundControlStation:
    """Modern Havacılık & Uydu Haritalı İHA Yer Kontrol İstasyonu (GCS)."""

    def __init__(self, root, video_path, camera, tracker, estimator, kalman):
        self.root = root
        self.root.title("AERO-NAV GCS | GPS'siz Otonom İHA Seyrüsefer İstasyonu")
        self.root.geometry("1340x780")
        self.root.configure(bg="#090c10")

        # data/ klasöründeki gerçek drone videosunu otomatik bul
        self.video_path = self._resolve_video_path(video_path)
        self.cap = cv2.VideoCapture(self.video_path)
        self.camera = camera
        self.tracker = tracker
        self.estimator = estimator
        self.kalman = kalman

        self.gps_jammed = False
        self.thermal_mode = False
        self.step_idx = 0

        self.gt_history = [(0.0, 0.0)]
        self.kf_vo_history = [(0.0, 0.0)]
        self.smooth_dx = 0.0
        self.smooth_dy = 0.0
        self.heading_deg = 45.0

        self.prev_kp = None
        self.prev_desc = None

        self.sat_bg = self._create_satellite_minimap(620, 450)

        self._setup_ui()
        self._init_first_frame()
        self._update_loop()

    def _resolve_video_path(self, default_path):
        """data/ klasöründeki en yeni veya geçerli mp4 dosyasını otomatik bulur."""
        if os.path.exists("data/drone_flight.mp4.mp4"):
            return "data/drone_flight.mp4.mp4"
        mp4_files = glob.glob("data/*.mp4")
        if mp4_files:
            # En büyük boyutlu (gerçek çekim) mp4 dosyasını seç
            return max(mp4_files, key=os.path.getsize)
        return default_path

    def _create_satellite_minimap(self, w, h):
        np.random.seed(2026)
        small = np.random.rand(24, 32).astype(np.float32)
        elev = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        fine = np.random.normal(0, 0.04, (h, w)).astype(np.float32)
        elev = np.clip(elev + fine, 0, 1)

        b = (elev * 45 + 22).astype(np.uint8)
        g = (elev * 62 + 28).astype(np.uint8)
        r = (elev * 48 + 20).astype(np.uint8)
        sat = cv2.merge([b, g, r])

        elev_u8 = (elev * 255).astype(np.uint8)
        for thresh in range(60, 220, 28):
            contours, _ = cv2.findContours(
                (elev_u8 > thresh).astype(np.uint8),
                cv2.RETR_LIST,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            cv2.drawContours(sat, contours, -1, (48, 66, 54), 1, cv2.LINE_AA)

        river = np.array(
            [[int(w * 0.72 + 45 * math.sin(y * 0.015)), y] for y in range(0, h + 20, 15)],
            dtype=np.int32,
        )
        cv2.polylines(sat, [river], False, (65, 48, 28), 18, cv2.LINE_AA)
        cv2.polylines(sat, [river], False, (85, 62, 36), 10, cv2.LINE_AA)

        cv2.line(sat, (0, int(h * 0.35)), (w, int(h * 0.62)), (55, 58, 62), 5, cv2.LINE_AA)
        cv2.line(sat, (int(w * 0.32), 0), (int(w * 0.58), h), (55, 58, 62), 4, cv2.LINE_AA)

        for gx in range(0, w, 62):
            cv2.line(sat, (gx, 0), (gx, h), (38, 48, 45), 1)
        for gy in range(0, h, 62):
            cv2.line(sat, (0, gy), (w, gy), (38, 48, 45), 1)

        return sat

    def _setup_ui(self):
        topbar = tk.Frame(self.root, bg="#11161f", height=54)
        topbar.pack(fill="x", padx=16, pady=(12, 8))

        tk.Label(
            topbar,
            text="  AERO-NAV GCS  |  GPS'SİZ GÖRSEL SEYRÜSEFER VE KONUMLANDIRMA",
            fg="#e2e8f0",
            bg="#11161f",
            font=("Segoe UI", 12, "bold"),
        ).pack(side="left", pady=12)

        self.status_pill = tk.Label(
            topbar,
            text="  ● GPS + GÖRSEL FÜZYON AKTİF  ",
            fg="#052e16",
            bg="#4ade80",
            font=("Segoe UI", 10, "bold"),
        )
        self.status_pill.pack(side="right", padx=16, pady=12)

        main_area = tk.Frame(self.root, bg="#090c10")
        main_area.pack(fill="both", expand=True, padx=16, pady=2)

        left_card = tk.Frame(main_area, bg="#11161f", bd=1, relief="solid")
        left_card.pack(side="left", fill="both", expand=True, padx=(0, 8))

        left_hdr = tk.Frame(left_card, bg="#11161f")
        left_hdr.pack(fill="x", padx=12, pady=(8, 4))
        tk.Label(
            left_hdr,
            text="GİMBAL KAMERA AKIŞI & REFERANS KİLİTLEME",
            fg="#94a3b8",
            bg="#11161f",
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")
        self.cam_mode_lbl = tk.Label(
            left_hdr,
            text="SENSÖR: EO-GÜNDÜZ",
            fg="#38bdf8",
            bg="#11161f",
            font=("Segoe UI", 9, "bold"),
        )
        self.cam_mode_lbl.pack(side="right")

        self.cam_label = tk.Label(left_card, bg="#000000")
        self.cam_label.pack(padx=10, pady=(0, 10), expand=True)

        right_card = tk.Frame(main_area, bg="#11161f", bd=1, relief="solid")
        right_card.pack(side="right", fill="both", expand=True, padx=(8, 0))

        right_hdr = tk.Frame(right_card, bg="#11161f")
        right_hdr.pack(fill="x", padx=12, pady=(8, 4))
        tk.Label(
            right_hdr,
            text="UYDU GÖREV HARİTASI & CANLI ROTA İZLEME",
            fg="#94a3b8",
            bg="#11161f",
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")
        tk.Label(
            right_hdr,
            text="ÖLÇEK: 1:2500",
            fg="#64748b",
            bg="#11161f",
            font=("Segoe UI", 9, "bold"),
        ).pack(side="right")

        self.map_label = tk.Label(right_card, bg="#000000")
        self.map_label.pack(padx=10, pady=(0, 10), expand=True)

        bottom_bar = tk.Frame(self.root, bg="#090c10", height=125)
        bottom_bar.pack(fill="x", padx=16, pady=(8, 14))

        ctrl_frame = tk.Frame(bottom_bar, bg="#11161f", width=390)
        ctrl_frame.pack(side="left", fill="y", padx=(0, 10))
        ctrl_frame.pack_propagate(False)

        self.btn_jam = tk.Button(
            ctrl_frame,
            text="GPS SİNYALİNİ KES (JAMMING TESTİ)",
            bg="#e11d48",
            fg="white",
            activebackground="#f43f5e",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            cursor="hand2",
            command=self.toggle_jamming,
        )
        self.btn_jam.pack(fill="x", padx=12, pady=(12, 6), ipady=6)

        row2 = tk.Frame(ctrl_frame, bg="#11161f")
        row2.pack(fill="x", padx=12, pady=(0, 10))

        self.btn_cam = tk.Button(
            row2,
            text="TERMAL MOD (FLIR)",
            bg="#0284c7",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            cursor="hand2",
            command=self.toggle_thermal,
        )
        self.btn_cam.pack(side="left", fill="x", expand=True, padx=(0, 4), ipady=4)

        self.btn_reset = tk.Button(
            row2,
            text="GÖREVİ SIFIRLA",
            bg="#1e293b",
            fg="#e2e8f0",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            cursor="hand2",
            command=self.reset_simulation,
        )
        self.btn_reset.pack(side="right", fill="x", expand=True, padx=(4, 0), ipady=4)

        metrics_frame = tk.Frame(bottom_bar, bg="#090c10")
        metrics_frame.pack(side="right", fill="both", expand=True)

        self.m_nav = self._build_kpi(metrics_frame, "SEYRÜSEFER MODU", "GPS + KAMERA", "#4ade80")
        self.m_drift = self._build_kpi(metrics_frame, "KONUM SAPMASI", "0.0 m", "#38bdf8")
        self.m_pts = self._build_kpi(metrics_frame, "REFERANS NOKTA", "0 Kilit", "#fbbf24")
        self.m_hdg = self._build_kpi(metrics_frame, "UÇUŞ YÖNÜ (HDG)", "045°", "#c084fc")

    def _build_kpi(self, parent, label, val, color):
        box = tk.Frame(parent, bg="#11161f", bd=1, relief="solid")
        box.pack(side="left", fill="both", expand=True, padx=4)
        tk.Label(
            box, text=label, fg="#64748b", bg="#11161f", font=("Segoe UI", 9, "bold")
        ).pack(pady=(14, 4))
        lbl = tk.Label(
            box, text=val, fg=color, bg="#11161f", font=("Segoe UI", 15, "bold")
        )
        lbl.pack(pady=(0, 14))
        return lbl

    def toggle_jamming(self):
        self.gps_jammed = not self.gps_jammed
        if self.gps_jammed:
            self.btn_jam.config(text="GPS SİNYALİNİ GERİ AÇ", bg="#16a34a")
            self.status_pill.config(
                text="  ▲ GPS KESİLDİ! OTONOM GÖRSEL SEYRÜSEFER AKTİF  ",
                bg="#e11d48",
                fg="white",
            )
        else:
            self.btn_jam.config(text="GPS SİNYALİNİ KES (JAMMING TESTİ)", bg="#e11d48")
            self.status_pill.config(
                text="  ● GPS + GÖRSEL FÜZYON AKTİF  ",
                bg="#4ade80",
                fg="#052e16",
            )

    def toggle_thermal(self):
        self.thermal_mode = not self.thermal_mode
        self.btn_cam.config(
            text="GÜNDÜZ MODU (EO)" if self.thermal_mode else "TERMAL MOD (FLIR)"
        )
        self.cam_mode_lbl.config(
            text="SENSÖR: FLIR-TERMAL" if self.thermal_mode else "SENSÖR: EO-GÜNDÜZ"
        )

    def reset_simulation(self):
        self.step_idx = 0
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.gt_history = [(0.0, 0.0)]
        self.kf_vo_history = [(0.0, 0.0)]
        self.smooth_dx = 0.0
        self.smooth_dy = 0.0
        self.kalman.initialized = False
        self._init_first_frame()

    def _read_resized_frame(self):
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.video_path)
        ret, frame = self.cap.read()
        if not ret:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
        if not ret or frame is None:
            return None
        return cv2.resize(frame, (620, 450))

    def _init_first_frame(self):
        frame = self._read_resized_frame()
        if frame is not None:
            self.prev_kp, self.prev_desc = self.tracker.detect_and_compute(frame)

    def _draw_aviation_hud(self, frame, pts2):
        hud = frame.copy()
        if self.thermal_mode:
            gray = cv2.cvtColor(hud, cv2.COLOR_BGR2GRAY)
            hud = cv2.applyColorMap(cv2.equalizeHist(gray), cv2.COLORMAP_BONE)

        h, w, _ = hud.shape
        accent = (74, 222, 128) if not self.gps_jammed else (72, 29, 225)

        if len(pts2) > 0:
            step = max(1, len(pts2) // 28)
            for p in pts2[::step][:28]:
                px, py = int(p[0]), int(p[1])
                cv2.rectangle(hud, (px - 5, py - 5), (px + 5, py + 5), (56, 189, 248), 1)
                cv2.circle(hud, (px, py), 1, (255, 255, 255), -1)

        cv2.rectangle(hud, (w // 2 - 110, 10), (w // 2 + 110, 36), (15, 20, 28), -1)
        cv2.rectangle(hud, (w // 2 - 110, 10), (w // 2 + 110, 36), accent, 1)
        hdg_int = int(self.heading_deg) % 360
        cv2.putText(
            hud,
            f"HDG {hdg_int:03d} DEG",
            (w // 2 - 52, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            accent,
            1,
            cv2.LINE_AA,
        )

        cx, cy = w // 2, h // 2
        cv2.line(hud, (cx - 55, cy), (cx - 18, cy), accent, 2)
        cv2.line(hud, (cx + 18, cy), (cx + 55, cy), accent, 2)
        cv2.line(hud, (cx - 18, cy), (cx - 18, cy + 8), accent, 2)
        cv2.line(hud, (cx + 18, cy), (cx + 18, cy + 8), accent, 2)
        cv2.circle(hud, (cx, cy), 3, accent, -1)

        cv2.rectangle(hud, (12, h - 56), (185, h - 12), (15, 20, 28), -1)
        cv2.putText(hud, "ALT: 1,240 m", (20, h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (226, 232, 240), 1)
        cv2.putText(hud, "GS : 58.4 km/s", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (226, 232, 240), 1)

        if self.gps_jammed:
            cv2.rectangle(hud, (3, 3), (w - 3, h - 3), (72, 29, 225), 3)
            cv2.rectangle(hud, (w // 2 - 165, h - 42), (w // 2 + 165, h - 14), (72, 29, 225), -1)
            cv2.putText(
                hud,
                "GPS KAYBI - GORSEL ODOMETRI AKTIF",
                (w // 2 - 150, h - 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return hud

    def _render_satellite_mission_map(self):
        map_vis = self.sat_bg.copy()
        h, w, _ = map_vis.shape

        home_x, home_y = int(w * 0.28), int(h * 0.72)

        gt = np.array(self.gt_history)
        kf = np.array(self.kf_vo_history)

        max_span = max(np.max(np.abs(gt)), np.max(np.abs(kf)), 45.0)
        scale = 230.0 / max_span

        for i in range(1, len(gt)):
            if i % 2 == 0:
                p1 = (int(home_x + gt[i - 1, 0] * scale), int(home_y - gt[i - 1, 1] * scale))
                p2 = (int(home_x + gt[i, 0] * scale), int(home_y - gt[i, 1] * scale))
                cv2.line(map_vis, p1, p2, (248, 189, 56), 2, cv2.LINE_AA)

        vo_col = (94, 63, 244) if self.gps_jammed else (128, 222, 74)
        for i in range(1, len(kf)):
            p1 = (int(home_x + kf[i - 1, 0] * scale), int(home_y - kf[i - 1, 1] * scale))
            p2 = (int(home_x + kf[i, 0] * scale), int(home_y - kf[i, 1] * scale))
            cv2.line(map_vis, p1, p2, vo_col, 3, cv2.LINE_AA)

        cv2.circle(map_vis, (home_x, home_y), 11, (30, 41, 59), -1)
        cv2.circle(map_vis, (home_x, home_y), 11, (250, 204, 21), 2)
        cv2.putText(map_vis, "H", (home_x - 5, home_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (250, 204, 21), 1)

        cur_x = int(np.clip(home_x + kf[-1, 0] * scale, 25, w - 25))
        cur_y = int(np.clip(home_y - kf[-1, 1] * scale, 25, h - 25))
        rad = math.radians(-self.heading_deg + 90)

        overlay = map_vis.copy()
        fov_len = 52
        p_left = (int(cur_x + fov_len * math.cos(rad - 0.42)), int(cur_y + fov_len * math.sin(rad - 0.42)))
        p_right = (int(cur_x + fov_len * math.cos(rad + 0.42)), int(cur_y + fov_len * math.sin(rad + 0.42)))
        cone_pts = np.array([[cur_x, cur_y], p_left, p_right], np.int32)
        cv2.fillPoly(overlay, [cone_pts], (248, 189, 56))
        map_vis = cv2.addWeighted(overlay, 0.25, map_vis, 0.75, 0)

        sz = 12
        nose = (int(cur_x + sz * math.cos(rad)), int(cur_y + sz * math.sin(rad)))
        w_l = (int(cur_x + sz * 0.85 * math.cos(rad + 2.45)), int(cur_y + sz * 0.85 * math.sin(rad + 2.45)))
        w_r = (int(cur_x + sz * 0.85 * math.cos(rad - 2.45)), int(cur_y + sz * 0.85 * math.sin(rad - 2.45)))
        cv2.fillPoly(map_vis, [np.array([nose, w_l, w_r], np.int32)], (255, 255, 255))
        cv2.polylines(map_vis, [np.array([nose, w_l, w_r], np.int32)], True, (15, 23, 42), 1, cv2.LINE_AA)

        cv2.rectangle(map_vis, (w - 225, h - 68), (w - 12, h - 12), (15, 23, 42), -1)
        cv2.rectangle(map_vis, (w - 225, h - 68), (w - 12, h - 12), (51, 65, 85), 1)
        cv2.line(map_vis, (w - 212, h - 48), (w - 188, h - 48), (248, 189, 56), 2)
        cv2.putText(map_vis, "Referans Rota (GPS)", (w - 180, h - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (226, 232, 240), 1)
        cv2.line(map_vis, (w - 212, h - 26), (w - 188, h - 26), vo_col, 3)
        cv2.putText(map_vis, "Gorsel Odometri (VO)", (w - 180, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (226, 232, 240), 1)

        return map_vis

    def _update_loop(self):
        curr_frame = self._read_resized_frame()
        if curr_frame is None:
            self.root.after(100, self._update_loop)
            return

        self.step_idx += 1
        curr_kp, curr_desc = self.tracker.detect_and_compute(curr_frame)

        if self.prev_kp is not None and self.prev_desc is not None and curr_desc is not None:
            pts1, pts2, _ = self.tracker.match_features(
                self.prev_kp, self.prev_desc, curr_kp, curr_desc
            )
        else:
            pts1, pts2 = np.array([]), np.array([])

        matched_count = len(pts2)

        if matched_count > 10:
            flows = pts2 - pts1
            med_x = np.median(flows[:, 0])
            med_y = np.median(flows[:, 1])
            inlier_mask = np.hypot(flows[:, 0] - med_x, flows[:, 1] - med_y) < 2.8
            clean_flows = flows[inlier_mask] if np.any(inlier_mask) else flows

            raw_dx = -float(np.mean(clean_flows[:, 0])) * 0.45
            raw_dy = float(np.mean(clean_flows[:, 1])) * 0.45
        else:
            raw_dx, raw_dy = 0.0, 0.0

        self.smooth_dx = 0.88 * self.smooth_dx + 0.12 * raw_dx
        self.smooth_dy = 0.88 * self.smooth_dy + 0.12 * raw_dy

        if math.hypot(self.smooth_dx, self.smooth_dy) > 0.05:
            self.heading_deg = (math.degrees(math.atan2(self.smooth_dx, self.smooth_dy))) % 360

        prev_gt_x, prev_gt_y = self.gt_history[-1]
        true_x = prev_gt_x + self.smooth_dx
        true_y = prev_gt_y + self.smooth_dy
        self.gt_history.append((true_x, true_y))

        if not self.gps_jammed:
            vo_x = true_x + np.random.normal(0, 0.2)
            vo_y = true_y + np.random.normal(0, 0.2)
        else:
            prev_vx, prev_vy = self.kf_vo_history[-1]
            vo_x = prev_vx + self.smooth_dx + np.random.normal(0, 0.55)
            vo_y = prev_vy + self.smooth_dy + np.random.normal(0, 0.55)

        kf_x, kf_y = self.kalman.update(vo_x, vo_y)
        self.kf_vo_history.append((kf_x, kf_y))

        drift_err = np.hypot(true_x - kf_x, true_y - kf_y)

        hud_img = self._draw_aviation_hud(curr_frame, pts2)
        imgtk_cam = ImageTk.PhotoImage(image=Image.fromarray(cv2.cvtColor(hud_img, cv2.COLOR_BGR2RGB)))
        self.cam_label.imgtk = imgtk_cam
        self.cam_label.configure(image=imgtk_cam)

        map_img = self._render_satellite_mission_map()
        imgtk_map = ImageTk.PhotoImage(image=Image.fromarray(cv2.cvtColor(map_img, cv2.COLOR_BGR2RGB)))
        self.map_label.imgtk = imgtk_map
        self.map_label.configure(image=imgtk_map)

        if self.gps_jammed:
            self.m_nav.config(text="SADECE KAMERA", fg="#f43f5e")
        else:
            self.m_nav.config(text="GPS + KAMERA", fg="#4ade80")

        self.m_drift.config(text=f"{drift_err:.1f} m")
        self.m_pts.config(text=f"{matched_count} Kilit")
        self.m_hdg.config(text=f"{int(self.heading_deg):03d}°")

        self.prev_kp, self.prev_desc = curr_kp, curr_desc
        self.root.after(28, self._update_loop)