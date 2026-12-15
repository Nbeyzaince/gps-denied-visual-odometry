import cv2
import numpy as np


class SatelliteTerrainEngine:
    """Çok katmanlı frekans gürültüsü, nehir yatakları, karayolu ağları ve

    endüstriyel yapılarla gerçekçi uydu (EO) ve termal (FLIR) arazi haritası üretir.
    """

    def __init__(self, size=2400):
        self.size = size
        self.eo_map = self._build_realistic_satellite_map()
        self.thermal_map = self._build_thermal_map(self.eo_map)

    def _generate_fractal_noise(self, octaves=5):
        """Doğal dağ, vadi ve toprak dokusu için çok ölçekli gürültü üretir."""
        np.random.seed(108)
        base = np.zeros((self.size, self.size), dtype=np.float32)
        amplitude = 1.0
        total_amp = 0.0

        for o in range(octaves):
            grid_size = 16 * (2**o)
            small = np.random.rand(grid_size, grid_size).astype(np.float32)
            resized = cv2.resize(
                small, (self.size, self.size), interpolation=cv2.INTER_CUBIC
            )
            base += resized * amplitude
            total_amp += amplitude
            amplitude *= 0.5

        base /= total_amp
        return (base * 255).astype(np.uint8)

    def _build_realistic_satellite_map(self):
        elevation = self._generate_fractal_noise(octaves=6)

        # Topoğrafik renk haritası (Toprak, bitki örtüsü ve kayalık tonları)
        b = np.clip(elevation * 0.42 + 25, 0, 255).astype(np.uint8)
        g = np.clip(elevation * 0.58 + 35, 0, 255).astype(np.uint8)
        r = np.clip(elevation * 0.50 + 30, 0, 255).astype(np.uint8)
        sat_map = cv2.merge([b, g, r])

        # İnce yüzey mikro-dokusu (ORB feature detector için zengin köşe/doku sağlar)
        micro_tex = np.random.normal(0, 10, (self.size, self.size, 3)).astype(
            np.int16
        )
        sat_map = np.clip(sat_map.astype(np.int16) + micro_tex, 0, 255).astype(
            np.uint8
        )

        # Tarım ve arazi parselleri (Yarı saydam doğal geometrik alanlar)
        overlay = sat_map.copy()
        np.random.seed(77)
        for _ in range(90):
            px = np.random.randint(100, self.size - 300)
            py = np.random.randint(100, self.size - 300)
            pw = np.random.randint(90, 240)
            ph = np.random.randint(90, 240)
            tone = (
                int(np.random.randint(35, 65)),
                int(np.random.randint(65, 110)),
                int(np.random.randint(55, 95)),
            )
            cv2.rectangle(overlay, (px, py), (px + pw, py + ph), tone, -1)
            cv2.rectangle(
                overlay, (px, py), (px + pw, py + ph), (45, 60, 50), 1
            )
        sat_map = cv2.addWeighted(overlay, 0.45, sat_map, 0.55, 0)

        # Kıvrımlı Nehir Yatağı
        river_pts = []
        for y in range(0, self.size + 50, 40):
            x = int(self.size * 0.65 + 180 * np.sin(y * 0.0035))
            river_pts.append([x, y])
        river_pts = np.array(river_pts, dtype=np.int32)
        cv2.polylines(
            sat_map, [river_pts], False, (95, 75, 45), 38, cv2.LINE_AA
        )
        cv2.polylines(
            sat_map, [river_pts], False, (120, 95, 55), 22, cv2.LINE_AA
        )

        # Asfalt Karayolu ve Kavşak Ağı
        road_coords = [450, 950, 1450, 1950]
        for rc in road_coords:
            cv2.line(sat_map, (rc, 0), (rc, self.size), (58, 60, 62), 18)
            cv2.line(sat_map, (0, rc), (self.size, rc), (58, 60, 62), 18)
            for d in range(0, self.size, 32):
                cv2.line(sat_map, (rc, d), (rc, d + 14), (170, 170, 170), 1)
                cv2.line(sat_map, (d, rc), (d + 14, rc), (170, 170, 170), 1)

        # Stratejik Tesisler, Hangarlar ve Köprü Yapıları (Yüksek kontrastlı hedefler)
        for _ in range(260):
            bx = np.random.randint(150, self.size - 200)
            by = np.random.randint(150, self.size - 200)
            bw = np.random.randint(24, 70)
            bh = np.random.randint(24, 70)
            # Bina gölgesi
            cv2.rectangle(
                sat_map,
                (bx + 5, by + 5),
                (bx + bw + 5, by + bh + 5),
                (22, 25, 22),
                -1,
            )
            # Beton çatı yüzeyi
            roof_val = int(np.random.randint(135, 195))
            cv2.rectangle(
                sat_map,
                (bx, by),
                (bx + bw, by + bh),
                (roof_val, roof_val - 5, roof_val - 10),
                -1,
            )
            cv2.rectangle(
                sat_map, (bx, by), (bx + bw, by + bh), (45, 45, 50), 1
            )

        return sat_map

    def _build_thermal_map(self, eo_map):
        """EO görüntüsünden kızılötesi (FLIR White-Hot) termal harita türetir."""
        gray = cv2.cvtColor(eo_map, cv2.COLOR_BGR2GRAY)
        # Binalar ve yollar ısı tuttuğu için termalde daha parlak görünür
        enhanced = cv2.equalizeHist(gray)
        thermal = cv2.applyColorMap(enhanced, cv2.COLORMAP_BONE)
        return thermal

    def get_camera_view(self, center_x, center_y, yaw_deg, w=640, h=420, thermal=False):
        """Drone'un o anki konum ve yönelim (yaw) açısına göre döndürülmüş kamera görüntüsü verir."""
        source = self.thermal_map if thermal else self.eo_map
        cx = np.clip(center_x, 450, self.size - 450)
        cy = np.clip(center_y, 450, self.size - 450)

        # Önce geniş bir pencere kes, sonra drone'un dönüş açısına (yaw) göre döndür
        crop_r = 450
        patch = source[
            int(cy - crop_r) : int(cy + crop_r),
            int(cx - crop_r) : int(cx + crop_r),
        ]

        M = cv2.getRotationMatrix2D((crop_r, crop_r), -yaw_deg, 1.0)
        rotated = cv2.warpAffine(patch, M, (crop_r * 2, crop_r * 2))

        x1 = crop_r - w // 2
        y1 = crop_r - h // 2
        view = rotated[y1 : y1 + h, x1 : x1 + w].copy()

        # Gerçekçi sensör gürültüsü
        noise = np.random.normal(0, 1.8, view.shape).astype(np.int16)
        return np.clip(view.astype(np.int16) + noise, 0, 255).astype(np.uint8)