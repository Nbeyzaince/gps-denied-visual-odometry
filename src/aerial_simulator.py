import os
import cv2
import numpy as np


class AerialFlightSimulator:
    """Kuş bakışı zengin dokulu bir şehir/arazi haritası oluşturur ve drone'un

    bu harita üzerindeki uçuş kamerası görüntüsü ile gerçek rotasını (Ground Truth) üretir.
    """

    def __init__(self, map_size=2400, frame_w=640, frame_h=480):
        self.map_size = map_size
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.world_map = self._generate_textured_city_map()

    def _generate_textured_city_map(self):
        """ORB algoritmasının kolayca nokta yakalayabileceği zengin dokulu uydu haritası."""
        np.random.seed(42)
        # Temel arazi dokusu (gürültülü toprak/yeşil tonları)
        canvas = np.random.randint(
            45, 75, (self.map_size, self.map_size, 3), dtype=np.uint8
        )
        canvas[:, :, 1] += 20  # Hafif yeşil arazi tonu

        # Ana yollar ve kavşaklar (Izgara + Çapraz otoyollar)
        for i in range(200, self.map_size, 320):
            cv2.line(canvas, (i, 0), (i, self.map_size), (85, 85, 90), 28)
            cv2.line(canvas, (0, i), (self.map_size, i), (85, 85, 90), 28)
            # Yol şerit çizgileri
            for dash in range(0, self.map_size, 40):
                cv2.line(
                    canvas, (i, dash), (i, dash + 18), (210, 210, 210), 2
                )
                cv2.line(
                    canvas, (dash, i), (dash + 18, i), (210, 210, 210), 2
                )

        # Çapraz taktik pist / otoyol
        cv2.line(
            canvas, (150, 150), (self.map_size - 150, self.map_size - 150), (70, 70, 75), 45
        )
        cv2.line(
            canvas,
            (150, 150),
            (self.map_size - 150, self.map_size - 150),
            (0, 200, 255),
            2,
        )

        # Binalar, çatılar, helikopter pistleri ve keskin köşeli yapılar
        for _ in range(380):
            bx = np.random.randint(100, self.map_size - 180)
            by = np.random.randint(100, self.map_size - 180)
            bw = np.random.randint(35, 110)
            bh = np.random.randint(35, 110)

            color = (
                int(np.random.randint(110, 200)),
                int(np.random.randint(110, 190)),
                int(np.random.randint(120, 210)),
            )
            # Bina gölgesi
            cv2.rectangle(
                canvas, (bx + 6, by + 6), (bx + bw + 6, by + bh + 6), (25, 30, 25), -1
            )
            # Bina çatısı
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), color, -1)
            cv2.rectangle(
                canvas, (bx, by), (bx + bw, by + bh), (40, 40, 45), 2
            )
            # Çatı içi klima/detay kutuları (Ekstra anahtar nokta üretir)
            cv2.rectangle(
                canvas,
                (bx + 8, by + 8),
                (bx + bw // 2, by + bh // 2),
                (60, 60, 70),
                1,
            )

        # Özel Helikopter Pisti (H) işaretleri
        for hx, hy in [(700, 700), (1600, 1500), (1500, 700)]:
            cv2.circle(canvas, (hx, hy), 45, (50, 50, 55), -1)
            cv2.circle(canvas, (hx, hy), 42, (255, 255, 255), 3)
            cv2.putText(
                canvas,
                "H",
                (hx - 18, hy + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.6,
                (0, 220, 255),
                4,
            )

        return canvas

    def generate_flight_data(
        self, video_path="data/drone_flight.mp4", gt_path="data/ground_truth.csv"
    ):
        """Drone'u harita üzerinde kapalı bir görev rotasında (dikdörtgen/kavisli devriye) uçurur."""
        os.makedirs("data", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(
            video_path, fourcc, 30.0, (self.frame_w, self.frame_h)
        )

        # Görev rotası: Kapalı devriye uçuşu (360 kare = 12 saniyelik uçuş)
        total_frames = 360
        gt_positions = []

        # Başlangıç merkezi (haritanın ortası)
        start_x, start_y = 850.0, 850.0
        cur_x, cur_y = start_x, start_y

        for i in range(total_frames):
            # 4 aşamalı devriye uçuşu (İleri -> Sağa -> Geri -> Sola dönüşlü rota)
            if i < 90:
                dx, dy = 5.5, 0.8 * np.sin(i * 0.08)
            elif i < 180:
                dx, dy = 0.8 * np.cos(i * 0.08), 5.5
            elif i < 270:
                dx, dy = -5.5, -0.8 * np.sin(i * 0.08)
            else:
                dx, dy = -0.8 * np.cos(i * 0.08), -5.5

            cur_x += dx
            cur_y += dy

            # Başlangıca göre bağıl gerçek konum (Ground Truth)
            rel_x = cur_x - start_x
            rel_y = cur_y - start_y
            gt_positions.append((i, rel_x, rel_y))

            # Kameranın o an gördüğü pencereyi kes
            x1 = int(cur_x - self.frame_w // 2)
            y1 = int(cur_y - self.frame_h // 2)
            frame = self.world_map[
                y1 : y1 + self.frame_h, x1 : x1 + self.frame_w
            ].copy()

            # Hafif gerçekçi sensör gürültüsü ekle
            noise = np.random.normal(0, 2.5, frame.shape).astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(
                np.uint8
            )

            out.write(frame)

        out.release()
        np.savetxt(
            gt_path,
            np.array(gt_positions),
            delimiter=",",
            header="frame,gt_x,gt_y",
            comments="",
        )
        print(
            f"Simulasyon hazir: {video_path} ve {gt_path} basariyla olusturuldu."
        )