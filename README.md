# XOR Probleminin Yapay Sinir Ağlarıyla Çözülmesi

Bu proje, tek katmanlı sinir ağlarıyla çözülemeyen XOR problemini, çok katmanlı yapay sinir ağı (Multi-Layer Perceptron - MLP) yöntemi kullanarak çözmek üzere geliştirilmiştir.

## Proje İçeriği
- Klasik tek katmanlı perceptron modellerinin çözemediği XOR mantık kapısı problemi (1-0, 0-1, 1-1, 0-0) eğitim verisi olarak ele alınmıştır.
- Ara katmanlar (hidden layers) sayesinde doğrusal olarak ayrılamayan (linearly inseparable) yapı çözümlenmiş ve %100 oranında başarılı tahminler yapılmıştır.
- Model değerlendirmesi olarak bir önceki sınıflandırma ödevinde olduğu gibi Doğruluk (Accuracy), Kesinlik (Precision), Duyarlılık (Recall) ve F1-skoru (F1-score) metrikleri kullanılmıştır.

## Kurulum ve Kullanım
Projeyi kendi bilgisayarınızda çalıştırmak için Python'un kurulu olduğundan emin olun. Gerekli kütüphaneleri yüklemek için terminalinizde şu komutu çalıştırabilirsiniz:

```bash
pip install -r requirements.txt
```

Ardından, eğitim ve test scriptini çalıştırmak için:

```bash
python xor_nn.py
```

*Not: XOR probleminin veri seti oldukça küçük (toplam 4 satır) olduğu için kodun içerisine diziler (array) olarak tanımlanmıştır. Çalıştırmak için ek bir veri seti (.csv vb.) dosyasına ihtiyaç yoktur.*
