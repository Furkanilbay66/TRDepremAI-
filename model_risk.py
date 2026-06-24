# model_risk.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

from data_loader import create_earthquake_data, prepare_risk_data, save_models

print("=" * 70)
print("🌍 DEPREM RİSKİ SINIFLANDIRMA MODELİ")
print("=" * 70)

# Veri oluştur
df = create_earthquake_data()
os.makedirs('data', exist_ok=True)
df.to_csv('data/turkey_earthquake_housing.csv', index=False)

# Veriyi hazırla
(X_risk_train, X_risk_test, y_risk_train, y_risk_test,
 X_price_train, X_price_test, y_price_train, y_price_test,
 scaler_risk, scaler_price, risk_features, price_features, df) = prepare_risk_data(df)

# ============================================
# RİSK SINIFLANDIRMA MODELİ
# ============================================
print("\n🌲 Random Forest ile Risk Sınıflandırma modeli eğitiliyor...")

risk_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
risk_model.fit(X_risk_train, y_risk_train)

# Tahmin
y_risk_pred = risk_model.predict(X_risk_test)
accuracy = accuracy_score(y_risk_test, y_risk_pred)

print(f"\n📈 Risk Modeli Performansı:")
print(f"   Doğruluk: {accuracy*100:.2f}%")
print(f"\n📋 Sınıflandırma Raporu:")
print(classification_report(y_risk_test, y_risk_pred))

# Konfüzyon matrisi
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_risk_test, y_risk_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn_r', 
            xticklabels=['Düşük', 'Orta', 'Yüksek', 'Çok Yüksek'],
            yticklabels=['Düşük', 'Orta', 'Yüksek', 'Çok Yüksek'])
plt.title('Risk Sınıflandırma Konfüzyon Matrisi', fontsize=14)
plt.xlabel('Tahmin', fontsize=12)
plt.ylabel('Gerçek', fontsize=12)
plt.tight_layout()
plt.savefig('static/images/risk_confusion.png', dpi=150)
plt.close()

# Özellik önemi
importance = pd.DataFrame({
    'Özellik': risk_features,
    'Önem': risk_model.feature_importances_
}).sort_values('Önem', ascending=False)

print("\n📊 Risk Modeli Özellik Önemi:")
for i, row in importance.iterrows():
    print(f"   {row['Özellik']:20s}: {row['Önem']*100:.2f}%")

# ============================================
# FİYAT TAHMİN MODELİ (model_price.py'de devam edecek)
# ============================================
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

print("\n" + "=" * 70)
print("💰 KONUT FİYAT TAHMİN MODELİ")
print("=" * 70)

price_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
price_model.fit(X_price_train, y_price_train)

y_price_pred = price_model.predict(X_price_test)
r2 = r2_score(y_price_test, y_price_pred)
mae = mean_absolute_error(y_price_test, y_price_pred)

print(f"\n📈 Fiyat Modeli Performansı:")
print(f"   R²: {r2:.4f}")
print(f"   MAE: {mae:,.0f} TL")

# Fiyat modeli özellik önemi
price_importance = pd.DataFrame({
    'Özellik': price_features,
    'Önem': price_model.feature_importances_
}).sort_values('Önem', ascending=False)

print("\n📊 Fiyat Modeli Özellik Önemi:")
for i, row in price_importance.iterrows():
    print(f"   {row['Özellik']:20s}: {row['Önem']*100:.2f}%")

# Gerçek vs Tahmin grafiği
plt.figure(figsize=(10, 6))
plt.scatter(y_price_test, y_price_pred, alpha=0.5, color='#FF6B6B')
plt.plot([y_price_test.min(), y_price_test.max()], 
         [y_price_test.min(), y_price_test.max()], 'r--', lw=2)
plt.xlabel('Gerçek Fiyat (TL)')
plt.ylabel('Tahmin Edilen Fiyat (TL)')
plt.title(f'Gerçek vs Tahmin - Konut Fiyatları\nR² = {r2:.4f}')
plt.tight_layout()
plt.savefig('static/images/price_scatter.png', dpi=150)
plt.close()

# Modelleri kaydet
save_models(risk_model, price_model, scaler_risk, scaler_price)

print("\n" + "=" * 70)
print("✅ TÜM MODELLER BAŞARIYLA EĞİTİLDİ!")
print("=" * 70)