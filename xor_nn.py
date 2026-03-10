import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Veri setini oluşturuyoruz (XOR tablosu)
# X: Girdiler (2 özellik: A ve B)
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

# y: Beklenen çıktılar (XOR sonuçları)
y = np.array([0, 1, 1, 0])

# 2. Yapay Sinir Ağı modelini oluşturuyoruz
# Tek katmanlı perceptron XOR'u çözemediği için birden fazla gizli katman kullandım.
# (8, 4) boyutlarında gizli katmanlar işimizi görecektir.
mlp = MLPClassifier(hidden_layer_sizes=(8, 4), activation='tanh', solver='lbfgs', max_iter=2000, random_state=42)

# 3. Modeli eğitiyoruz
print("Model eğitiliyor...")
mlp.fit(X, y)
print("Eğitim tamamlandı!\n")

# 4. Tahminleri alıyoruz
predictions = mlp.predict(X)

print("--- Tahmin Sonuçları ---")
for i in range(len(X)):
    print(f"Girdi: {X[i]} -> Olması Gereken: {y[i]} | Modelin Tahmini: {predictions[i]}")

# 5. Modelin performansını metriklerle değerlendiriyoruz
print("\n--- Değerlendirme Metrikleri ---")
print(f"Accuracy : %{accuracy_score(y, predictions) * 100:.2f}")
print(f"Precision: %{precision_score(y, predictions) * 100:.2f}")
print(f"Recall   : %{recall_score(y, predictions) * 100:.2f}")
print(f"F1-Score : %{f1_score(y, predictions) * 100:.2f}")
