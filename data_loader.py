# data_loader.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os
import json

def create_earthquake_data():
    """Türkiye deprem riski ve konut verisi oluşturur"""
    
    print("🌍 Deprem Riski ve Konut Verisi Oluşturuluyor...")
    
    # Türkiye 81 ili ve risk bilgileri (AFAD deprem zonlarına göre)
    cities_data = {
        'Adana':           {'risk': 0.65, 'zone': '2.Derece', 'fault_distance': 15},
        'Adıyaman':        {'risk': 0.70, 'zone': '1.Derece', 'fault_distance': 12},
        'Afyonkarahisar':  {'risk': 0.55, 'zone': '2.Derece', 'fault_distance': 22},
        'Ağrı':            {'risk': 0.75, 'zone': '1.Derece', 'fault_distance': 10},
        'Aksaray':         {'risk': 0.35, 'zone': '3.Derece', 'fault_distance': 42},
        'Amasya':          {'risk': 0.40, 'zone': '2.Derece', 'fault_distance': 35},
        'Ankara':          {'risk': 0.35, 'zone': '3.Derece', 'fault_distance': 45},
        'Antalya':         {'risk': 0.42, 'zone': '2.Derece', 'fault_distance': 35},
        'Ardahan':         {'risk': 0.20, 'zone': '4.Derece', 'fault_distance': 68},
        'Artvin':          {'risk': 0.25, 'zone': '3.Derece', 'fault_distance': 55},
        'Aydın':           {'risk': 0.70, 'zone': '1.Derece', 'fault_distance': 10},
        'Balıkesir':       {'risk': 0.68, 'zone': '1.Derece', 'fault_distance': 14},
        'Bartın':          {'risk': 0.30, 'zone': '3.Derece', 'fault_distance': 50},
        'Batman':          {'risk': 0.50, 'zone': '2.Derece', 'fault_distance': 25},
        'Bayburt':         {'risk': 0.30, 'zone': '3.Derece', 'fault_distance': 50},
        'Bilecik':         {'risk': 0.58, 'zone': '2.Derece', 'fault_distance': 20},
        'Bingöl':          {'risk': 0.78, 'zone': '1.Derece', 'fault_distance': 8},
        'Bitlis':          {'risk': 0.65, 'zone': '1.Derece', 'fault_distance': 15},
        'Bolu':            {'risk': 0.80, 'zone': '1.Derece', 'fault_distance': 6},
        'Burdur':          {'risk': 0.52, 'zone': '2.Derece', 'fault_distance': 24},
        'Bursa':           {'risk': 0.72, 'zone': '1.Derece', 'fault_distance': 12},
        'Çanakkale':       {'risk': 0.72, 'zone': '1.Derece', 'fault_distance': 12},
        'Çankırı':         {'risk': 0.32, 'zone': '3.Derece', 'fault_distance': 48},
        'Çorum':           {'risk': 0.38, 'zone': '3.Derece', 'fault_distance': 40},
        'Denizli':         {'risk': 0.58, 'zone': '2.Derece', 'fault_distance': 20},
        'Diyarbakır':      {'risk': 0.52, 'zone': '2.Derece', 'fault_distance': 25},
        'Düzce':           {'risk': 0.85, 'zone': '1.Derece', 'fault_distance': 4},
        'Edirne':          {'risk': 0.55, 'zone': '2.Derece', 'fault_distance': 22},
        'Elazığ':          {'risk': 0.72, 'zone': '1.Derece', 'fault_distance': 10},
        'Erzincan':        {'risk': 0.82, 'zone': '1.Derece', 'fault_distance': 5},
        'Erzurum':         {'risk': 0.62, 'zone': '2.Derece', 'fault_distance': 18},
        'Eskişehir':       {'risk': 0.38, 'zone': '3.Derece', 'fault_distance': 40},
        'Gaziantep':       {'risk': 0.55, 'zone': '2.Derece', 'fault_distance': 22},
        'Giresun':         {'risk': 0.25, 'zone': '3.Derece', 'fault_distance': 55},
        'Gümüşhane':       {'risk': 0.28, 'zone': '3.Derece', 'fault_distance': 52},
        'Hakkari':         {'risk': 0.68, 'zone': '1.Derece', 'fault_distance': 14},
        'Hatay':           {'risk': 0.75, 'zone': '1.Derece', 'fault_distance': 8},
        'Iğdır':           {'risk': 0.62, 'zone': '2.Derece', 'fault_distance': 18},
        'Isparta':         {'risk': 0.48, 'zone': '2.Derece', 'fault_distance': 28},
        'İstanbul':        {'risk': 0.85, 'zone': '1.Derece', 'fault_distance': 5},
        'İzmir':           {'risk': 0.78, 'zone': '1.Derece', 'fault_distance': 8},
        'Kahramanmaraş':   {'risk': 0.78, 'zone': '1.Derece', 'fault_distance': 8},
        'Karabük':         {'risk': 0.30, 'zone': '3.Derece', 'fault_distance': 50},
        'Karaman':         {'risk': 0.28, 'zone': '3.Derece', 'fault_distance': 52},
        'Kars':            {'risk': 0.65, 'zone': '2.Derece', 'fault_distance': 15},
        'Kastamonu':       {'risk': 0.30, 'zone': '3.Derece', 'fault_distance': 50},
        'Kayseri':         {'risk': 0.45, 'zone': '2.Derece', 'fault_distance': 32},
        'Kilis':           {'risk': 0.60, 'zone': '2.Derece', 'fault_distance': 18},
        'Kırıkkale':       {'risk': 0.38, 'zone': '3.Derece', 'fault_distance': 40},
        'Kırklareli':      {'risk': 0.50, 'zone': '2.Derece', 'fault_distance': 28},
        'Kırşehir':        {'risk': 0.35, 'zone': '3.Derece', 'fault_distance': 44},
        'Kocaeli':         {'risk': 0.82, 'zone': '1.Derece', 'fault_distance': 6},
        'Konya':           {'risk': 0.25, 'zone': '4.Derece', 'fault_distance': 60},
        'Kütahya':         {'risk': 0.55, 'zone': '2.Derece', 'fault_distance': 22},
        'Malatya':         {'risk': 0.70, 'zone': '1.Derece', 'fault_distance': 12},
        'Manisa':          {'risk': 0.68, 'zone': '1.Derece', 'fault_distance': 12},
        'Mardin':          {'risk': 0.48, 'zone': '2.Derece', 'fault_distance': 28},
        'Mersin':          {'risk': 0.48, 'zone': '2.Derece', 'fault_distance': 28},
        'Muğla':           {'risk': 0.68, 'zone': '2.Derece', 'fault_distance': 14},
        'Muş':             {'risk': 0.72, 'zone': '1.Derece', 'fault_distance': 10},
        'Nevşehir':        {'risk': 0.38, 'zone': '3.Derece', 'fault_distance': 40},
        'Niğde':           {'risk': 0.40, 'zone': '2.Derece', 'fault_distance': 36},
        'Ordu':            {'risk': 0.22, 'zone': '4.Derece', 'fault_distance': 65},
        'Osmaniye':        {'risk': 0.62, 'zone': '2.Derece', 'fault_distance': 18},
        'Rize':            {'risk': 0.20, 'zone': '4.Derece', 'fault_distance': 70},
        'Sakarya':         {'risk': 0.75, 'zone': '1.Derece', 'fault_distance': 10},
        'Samsun':          {'risk': 0.28, 'zone': '3.Derece', 'fault_distance': 55},
        'Siirt':           {'risk': 0.55, 'zone': '2.Derece', 'fault_distance': 22},
        'Sinop':           {'risk': 0.22, 'zone': '4.Derece', 'fault_distance': 65},
        'Sivas':           {'risk': 0.42, 'zone': '2.Derece', 'fault_distance': 34},
        'Şanlıurfa':       {'risk': 0.52, 'zone': '2.Derece', 'fault_distance': 25},
        'Şırnak':          {'risk': 0.58, 'zone': '2.Derece', 'fault_distance': 20},
        'Tekirdağ':        {'risk': 0.58, 'zone': '2.Derece', 'fault_distance': 20},
        'Tokat':           {'risk': 0.45, 'zone': '2.Derece', 'fault_distance': 30},
        'Trabzon':         {'risk': 0.20, 'zone': '4.Derece', 'fault_distance': 70},
        'Tunceli':         {'risk': 0.78, 'zone': '1.Derece', 'fault_distance': 7},
        'Uşak':            {'risk': 0.55, 'zone': '2.Derece', 'fault_distance': 22},
        'Van':             {'risk': 0.72, 'zone': '1.Derece', 'fault_distance': 10},
        'Yalova':          {'risk': 0.80, 'zone': '1.Derece', 'fault_distance': 6},
        'Yozgat':          {'risk': 0.40, 'zone': '3.Derece', 'fault_distance': 38},
        'Zonguldak':       {'risk': 0.32, 'zone': '3.Derece', 'fault_distance': 48},
    }
    
    # Zemin sınıfları
    soil_types = ['A', 'B', 'C', 'D', 'E']
    soil_risk_factor = {'A': 0.2, 'B': 0.4, 'C': 0.6, 'D': 0.8, 'E': 1.0}
    
    data = []
    city_list = list(cities_data.keys())
    
    # Her şehir için 800 örnek (81 il × 800 = 64,800 toplam)
    for city, info in cities_data.items():
        for _ in range(800):
            # Konut özellikleri
            m2 = np.random.randint(50, 350)
            rooms = np.random.randint(1, 7)
            age = np.random.randint(0, 50)
            floor = np.random.randint(1, 20)
            current_floor = np.random.randint(1, floor + 1)
            soil = np.random.choice(soil_types, p=[0.1, 0.2, 0.3, 0.25, 0.15])
            
            # Deprem risk skoru hesapla
            base_risk = info['risk']
            soil_risk = soil_risk_factor[soil]
            age_factor = age / 100
            floor_factor = current_floor / 30
            
            risk_score = base_risk + soil_risk * 0.3 + age_factor * 0.2 + floor_factor * 0.1
            risk_score = min(max(risk_score, 0), 1)
            
            # Risk seviyesi
            if risk_score < 0.3:
                risk_level = 'Düşük'
            elif risk_score < 0.5:
                risk_level = 'Orta'
            elif risk_score < 0.7:
                risk_level = 'Yüksek'
            else:
                risk_level = 'Çok Yüksek'
            
            # Fiyat hesapla
            price = 500000 + (m2 * 8000) + (rooms * 50000) - (age * 3000)
            price = price * (1 + (0.5 - base_risk) * 0.3)
            price = price * np.random.uniform(0.85, 1.15)
            
            data.append({
                'sehir': city,
                'bolge': info['zone'],
                'm2': m2,
                'oda_sayisi': rooms,
                'yas': age,
                'kat': floor,
                'bulundugu_kat': current_floor,
                'zemin_sinifi': soil,
                'fay_uzaklik': info['fault_distance'] + np.random.uniform(-2, 2),
                'risk_skor': round(risk_score, 3),
                'risk_seviye': risk_level,
                'fiyat': int(price)
            })
    
    df = pd.DataFrame(data)
    
    print(f"✅ {len(df)} örnek oluşturuldu!")
    print(f"   Şehir sayısı: {df['sehir'].nunique()}")
    print(f"   Ortalama fiyat: {df['fiyat'].mean():,.0f} TL")
    print(f"   Risk dağılımı:")
    print(df['risk_seviye'].value_counts())
    
    return df

def prepare_risk_data(df):
    """Deprem risk modeli için veri hazırla"""
    
    # Label Encoding
    le_city = LabelEncoder()
    le_soil = LabelEncoder()
    le_risk = LabelEncoder()
    
    df['sehir_encoded'] = le_city.fit_transform(df['sehir'])
    df['zemin_encoded'] = le_soil.fit_transform(df['zemin_sinifi'])
    df['risk_encoded'] = le_risk.fit_transform(df['risk_seviye'])
    
    # Risk modeli için özellikler
    risk_features = ['sehir_encoded', 'zemin_encoded', 'yas', 'kat', 'bulundugu_kat', 'fay_uzaklik']
    X_risk = df[risk_features]
    y_risk = df['risk_encoded']
    
    # Fiyat modeli için özellikler
    price_features = ['m2', 'oda_sayisi', 'yas', 'kat', 'bulundugu_kat', 'sehir_encoded', 'zemin_encoded', 'risk_skor']
    X_price = df[price_features]
    y_price = df['fiyat']
    
    # Verileri böl
    X_risk_train, X_risk_test, y_risk_train, y_risk_test = train_test_split(
        X_risk, y_risk, test_size=0.2, random_state=42
    )
    
    X_price_train, X_price_test, y_price_train, y_price_test = train_test_split(
        X_price, y_price, test_size=0.2, random_state=42
    )
    
    # Ölçeklendir
    scaler_risk = StandardScaler()
    scaler_price = StandardScaler()
    
    X_risk_train_scaled = scaler_risk.fit_transform(X_risk_train)
    X_risk_test_scaled = scaler_risk.transform(X_risk_test)
    
    X_price_train_scaled = scaler_price.fit_transform(X_price_train)
    X_price_test_scaled = scaler_price.transform(X_price_test)
    
    # Encoder'ları kaydet
    os.makedirs('models', exist_ok=True)
    joblib.dump(le_city, 'models/le_city.pkl')
    joblib.dump(le_soil, 'models/le_soil.pkl')
    joblib.dump(le_risk, 'models/le_risk.pkl')
    
    # Şehir listesini kaydet
    with open('models/cities.json', 'w', encoding='utf-8') as f:
        json.dump(df['sehir'].unique().tolist(), f, ensure_ascii=False)
    
    return (X_risk_train_scaled, X_risk_test_scaled, y_risk_train, y_risk_test,
            X_price_train_scaled, X_price_test_scaled, y_price_train, y_price_test,
            scaler_risk, scaler_price, risk_features, price_features, df)

def save_models(risk_model, price_model, scaler_risk, scaler_price):
    """Modelleri kaydet"""
    joblib.dump(risk_model, 'models/risk_model.pkl')
    joblib.dump(price_model, 'models/price_model.pkl')
    joblib.dump(scaler_risk, 'models/scaler_risk.pkl')
    joblib.dump(scaler_price, 'models/scaler_price.pkl')
    print("✅ Modeller kaydedildi!")

if __name__ == "__main__":
    df = create_earthquake_data()
    df.to_csv('data/turkey_earthquake_housing.csv', index=False)
    print("\n📊 Veri özeti:")
    print(df.groupby('sehir')['risk_skor'].agg(['mean', 'min', 'max']).round(3))