# GPS-Denied Autonomous UAV Visual Odometry & Ground Control Station (GCS)

**GPS-Denied Autonomous UAV Visual Odometry**, uydu sinyallerinin (GNSS/GPS) elektronik harp (jamming) veya çevresel engeller nedeniyle kesildiği senaryolarda, İnsansız Hava Araçlarının (İHA) yalnızca aşağı bakan monoküler kamera görüntülerini işleyerek gerçek zamanlı konum kestirimi (pose estimation) ve otonom seyrüsefer yapmasını sağlayan bir bilgisayarlı görü sistemidir.

---

## Sistem Mimarisi ve Görüntü İşleme Boru Hattı

1. **Özellik Çıkarımı (`src/feature_tracker.py`):** Ardışık video kareleri gri tonlamaya dönüştürülerek **ORB (Oriented FAST and Rotated BRIEF)** algoritması ile yüksek kontrastlı arazi köşeleri ve sabit referans noktaları tespit edilir.
2. **Kareler Arası Eşleştirme & Aykırı Değer Eleme:** İkili öznitelik tanımlayıcıları **Hamming Mesafesi (`BFMatcher`)** ile eşleştirilir. Hareketli araçlar ve dinamik nesnelerin oluşturduğu bozulmalar **RANSAC (Random Sample Consensus)** ve medyan tabanlı optik akış filtrelemesi ile elenir.
3. **3B Hareket Kestirimi (`src/motion_estimator.py`):** İğne deliği kamera modeli (`PinholeCamera`) matrisi ($K$) kullanılarak **Essential Matrix** ayrıştırması yapılır; kameranın dönme ($R$) ve öteleme ($t$) vektörleri hesaplanır.
4. **Sensör Füzyonu ve Gürültü Süzme (`src/kalman_filter.py`):** Piksel tabanlı görsel odometri ölçümlerindeki titremeleri sönümlemek ve sürüklenme (drift) hatasını azaltmak için 4 durumlu ($x, z, v_x, v_z$) **Kalman Filtresi** uygulanır.
5. **Yer Kontrol İstasyonu Arayüzü (`src/gcs_dashboard.py`):**
   * **Havacılık HUD:** Canlı pusula şeridi, hedef kilit işaretleri, irtifa/hız telemetrisi ve **FLIR Termal Kamera** modu (`cv2.equalizeHist` + `COLORMAP_BONE`).
   * **Uydu Görev Haritası:** Kalkış noktası, referans rota, görsel odometri tahmini ve İHA kamera görüş konisi (FOV).
   * **Etkileşimli GPS Jamming Testi:** Tek tuşla GPS sinyal kesintisi simülasyonu ve canlı sapma hatası (ATE) ölçümü.

---

## Kurulum ve Çalıştırma

```bash
# Depoyu klonlayın
git clone [https://github.com/Nbeyzaince/gps-denied-visual-odometry.git](https://github.com/Nbeyzaince/gps-denied-visual-odometry.git)
cd gps-denied-visual-odometry

# Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt

# Yer Kontrol İstasyonunu (GCS) başlatın
python main.py