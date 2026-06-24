# app.py
from flask import Flask, render_template, request, jsonify, session
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime
import folium
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
import os

app = Flask(__name__)
app.secret_key = 'deprem-ai-secret-2024'
CORS(app)

# Modelleri yükle
risk_model = joblib.load('models/risk_model.pkl')
price_model = joblib.load('models/price_model.pkl')
scaler_risk = joblib.load('models/scaler_risk.pkl')
scaler_price = joblib.load('models/scaler_price.pkl')
le_city = joblib.load('models/le_city.pkl')
le_soil = joblib.load('models/le_soil.pkl')
le_risk = joblib.load('models/le_risk.pkl')

with open('models/cities.json', 'r', encoding='utf-8') as f:
    CITIES = sorted(json.load(f), key=lambda x: x.lower())

# Zemin sınıfları
SOIL_TYPES = ['A', 'B', 'C', 'D', 'E']
SOIL_DESC = {
    'A': 'Çok sağlam zemin (Kaya)',
    'B': 'Sağlam zemin (Sıkı kum/çakıl)',
    'C': 'Orta sağlam zemin (Kumlu)',
    'D': 'Zayıf zemin (Yumuşak)',
    'E': 'Çok zayıf zemin (Dolgu)'
}

RISK_LEVELS = ['Düşük', 'Orta', 'Yüksek', 'Çok Yüksek']
RISK_COLORS = {
    'Düşük': '#00D68F',
    'Orta': '#FFAA44',
    'Yüksek': '#FF6B6B',
    'Çok Yüksek': '#FF0033'
}

# 81 il koordinatları (lat, lng) ve AFAD'a göre risk
CITIES_GEO = {
    'Adana':          {'lat': 37.00, 'lng': 35.32, 'risk': 0.65, 'zone': '2.Derece'},
    'Adıyaman':       {'lat': 37.76, 'lng': 38.28, 'risk': 0.70, 'zone': '1.Derece'},
    'Afyonkarahisar': {'lat': 38.75, 'lng': 30.54, 'risk': 0.55, 'zone': '2.Derece'},
    'Ağrı':           {'lat': 39.72, 'lng': 43.05, 'risk': 0.75, 'zone': '1.Derece'},
    'Aksaray':        {'lat': 38.37, 'lng': 34.03, 'risk': 0.35, 'zone': '3.Derece'},
    'Amasya':         {'lat': 40.65, 'lng': 35.83, 'risk': 0.40, 'zone': '2.Derece'},
    'Ankara':         {'lat': 39.93, 'lng': 32.85, 'risk': 0.35, 'zone': '3.Derece'},
    'Antalya':        {'lat': 36.90, 'lng': 30.70, 'risk': 0.42, 'zone': '2.Derece'},
    'Ardahan':        {'lat': 41.11, 'lng': 42.70, 'risk': 0.20, 'zone': '4.Derece'},
    'Artvin':         {'lat': 41.18, 'lng': 41.82, 'risk': 0.25, 'zone': '3.Derece'},
    'Aydın':          {'lat': 37.84, 'lng': 27.84, 'risk': 0.70, 'zone': '1.Derece'},
    'Balıkesir':      {'lat': 39.65, 'lng': 27.89, 'risk': 0.68, 'zone': '1.Derece'},
    'Bartın':         {'lat': 41.64, 'lng': 32.33, 'risk': 0.30, 'zone': '3.Derece'},
    'Batman':         {'lat': 37.88, 'lng': 41.13, 'risk': 0.50, 'zone': '2.Derece'},
    'Bayburt':        {'lat': 40.26, 'lng': 40.23, 'risk': 0.30, 'zone': '3.Derece'},
    'Bilecik':        {'lat': 40.14, 'lng': 29.98, 'risk': 0.58, 'zone': '2.Derece'},
    'Bingöl':         {'lat': 38.88, 'lng': 40.50, 'risk': 0.78, 'zone': '1.Derece'},
    'Bitlis':         {'lat': 38.40, 'lng': 42.12, 'risk': 0.65, 'zone': '1.Derece'},
    'Bolu':           {'lat': 40.74, 'lng': 31.61, 'risk': 0.80, 'zone': '1.Derece'},
    'Burdur':         {'lat': 37.72, 'lng': 30.29, 'risk': 0.52, 'zone': '2.Derece'},
    'Bursa':          {'lat': 40.18, 'lng': 29.06, 'risk': 0.72, 'zone': '1.Derece'},
    'Çanakkale':      {'lat': 40.15, 'lng': 26.41, 'risk': 0.72, 'zone': '1.Derece'},
    'Çankırı':        {'lat': 40.60, 'lng': 33.62, 'risk': 0.32, 'zone': '3.Derece'},
    'Çorum':          {'lat': 40.55, 'lng': 34.95, 'risk': 0.38, 'zone': '3.Derece'},
    'Denizli':        {'lat': 37.77, 'lng': 29.09, 'risk': 0.58, 'zone': '2.Derece'},
    'Diyarbakır':     {'lat': 37.91, 'lng': 40.24, 'risk': 0.52, 'zone': '2.Derece'},
    'Düzce':          {'lat': 40.84, 'lng': 31.16, 'risk': 0.85, 'zone': '1.Derece'},
    'Edirne':         {'lat': 41.68, 'lng': 26.56, 'risk': 0.55, 'zone': '2.Derece'},
    'Elazığ':         {'lat': 38.67, 'lng': 39.22, 'risk': 0.72, 'zone': '1.Derece'},
    'Erzincan':       {'lat': 39.75, 'lng': 39.49, 'risk': 0.82, 'zone': '1.Derece'},
    'Erzurum':        {'lat': 39.90, 'lng': 41.27, 'risk': 0.62, 'zone': '2.Derece'},
    'Eskişehir':      {'lat': 39.78, 'lng': 30.52, 'risk': 0.38, 'zone': '3.Derece'},
    'Gaziantep':      {'lat': 37.07, 'lng': 37.38, 'risk': 0.55, 'zone': '2.Derece'},
    'Giresun':        {'lat': 40.91, 'lng': 38.39, 'risk': 0.25, 'zone': '3.Derece'},
    'Gümüşhane':      {'lat': 40.46, 'lng': 39.48, 'risk': 0.28, 'zone': '3.Derece'},
    'Hakkari':        {'lat': 37.57, 'lng': 43.74, 'risk': 0.68, 'zone': '1.Derece'},
    'Hatay':          {'lat': 36.20, 'lng': 36.16, 'risk': 0.75, 'zone': '1.Derece'},
    'Iğdır':          {'lat': 39.92, 'lng': 44.04, 'risk': 0.62, 'zone': '2.Derece'},
    'Isparta':        {'lat': 37.76, 'lng': 30.55, 'risk': 0.48, 'zone': '2.Derece'},
    'İstanbul':       {'lat': 41.01, 'lng': 28.95, 'risk': 0.85, 'zone': '1.Derece'},
    'İzmir':          {'lat': 38.42, 'lng': 27.14, 'risk': 0.78, 'zone': '1.Derece'},
    'Kahramanmaraş':  {'lat': 37.59, 'lng': 36.94, 'risk': 0.78, 'zone': '1.Derece'},
    'Karabük':        {'lat': 41.20, 'lng': 32.63, 'risk': 0.30, 'zone': '3.Derece'},
    'Karaman':        {'lat': 37.18, 'lng': 33.22, 'risk': 0.28, 'zone': '3.Derece'},
    'Kars':           {'lat': 40.60, 'lng': 43.09, 'risk': 0.65, 'zone': '2.Derece'},
    'Kastamonu':      {'lat': 41.38, 'lng': 33.78, 'risk': 0.30, 'zone': '3.Derece'},
    'Kayseri':        {'lat': 38.73, 'lng': 35.49, 'risk': 0.45, 'zone': '2.Derece'},
    'Kilis':          {'lat': 36.71, 'lng': 37.12, 'risk': 0.60, 'zone': '2.Derece'},
    'Kırıkkale':      {'lat': 39.85, 'lng': 33.51, 'risk': 0.38, 'zone': '3.Derece'},
    'Kırklareli':     {'lat': 41.73, 'lng': 27.22, 'risk': 0.50, 'zone': '2.Derece'},
    'Kırşehir':       {'lat': 39.14, 'lng': 34.16, 'risk': 0.35, 'zone': '3.Derece'},
    'Kocaeli':        {'lat': 40.76, 'lng': 29.92, 'risk': 0.82, 'zone': '1.Derece'},
    'Konya':          {'lat': 37.87, 'lng': 32.49, 'risk': 0.25, 'zone': '4.Derece'},
    'Kütahya':        {'lat': 39.42, 'lng': 29.99, 'risk': 0.55, 'zone': '2.Derece'},
    'Malatya':        {'lat': 38.35, 'lng': 38.31, 'risk': 0.70, 'zone': '1.Derece'},
    'Manisa':         {'lat': 38.62, 'lng': 27.43, 'risk': 0.68, 'zone': '1.Derece'},
    'Mardin':         {'lat': 37.31, 'lng': 40.74, 'risk': 0.48, 'zone': '2.Derece'},
    'Mersin':         {'lat': 36.81, 'lng': 34.64, 'risk': 0.48, 'zone': '2.Derece'},
    'Muğla':          {'lat': 37.21, 'lng': 28.37, 'risk': 0.68, 'zone': '2.Derece'},
    'Muş':            {'lat': 38.75, 'lng': 41.50, 'risk': 0.72, 'zone': '1.Derece'},
    'Nevşehir':       {'lat': 38.62, 'lng': 34.72, 'risk': 0.38, 'zone': '3.Derece'},
    'Niğde':          {'lat': 37.97, 'lng': 34.68, 'risk': 0.40, 'zone': '2.Derece'},
    'Ordu':           {'lat': 40.98, 'lng': 37.88, 'risk': 0.22, 'zone': '4.Derece'},
    'Osmaniye':       {'lat': 37.07, 'lng': 36.25, 'risk': 0.62, 'zone': '2.Derece'},
    'Rize':           {'lat': 41.02, 'lng': 40.52, 'risk': 0.20, 'zone': '4.Derece'},
    'Sakarya':        {'lat': 40.69, 'lng': 30.43, 'risk': 0.75, 'zone': '1.Derece'},
    'Samsun':         {'lat': 41.29, 'lng': 36.33, 'risk': 0.28, 'zone': '3.Derece'},
    'Siirt':          {'lat': 37.93, 'lng': 41.95, 'risk': 0.55, 'zone': '2.Derece'},
    'Sinop':          {'lat': 42.02, 'lng': 35.15, 'risk': 0.22, 'zone': '4.Derece'},
    'Sivas':          {'lat': 39.75, 'lng': 37.02, 'risk': 0.42, 'zone': '2.Derece'},
    'Şanlıurfa':      {'lat': 37.17, 'lng': 38.80, 'risk': 0.52, 'zone': '2.Derece'},
    'Şırnak':         {'lat': 37.52, 'lng': 42.46, 'risk': 0.58, 'zone': '2.Derece'},
    'Tekirdağ':       {'lat': 40.98, 'lng': 27.51, 'risk': 0.58, 'zone': '2.Derece'},
    'Tokat':          {'lat': 40.32, 'lng': 36.55, 'risk': 0.45, 'zone': '2.Derece'},
    'Trabzon':        {'lat': 41.00, 'lng': 39.73, 'risk': 0.20, 'zone': '4.Derece'},
    'Tunceli':        {'lat': 39.11, 'lng': 39.55, 'risk': 0.78, 'zone': '1.Derece'},
    'Uşak':           {'lat': 38.68, 'lng': 29.41, 'risk': 0.55, 'zone': '2.Derece'},
    'Van':            {'lat': 38.50, 'lng': 43.38, 'risk': 0.72, 'zone': '1.Derece'},
    'Yalova':         {'lat': 40.66, 'lng': 29.27, 'risk': 0.80, 'zone': '1.Derece'},
    'Yozgat':         {'lat': 39.82, 'lng': 34.80, 'risk': 0.40, 'zone': '3.Derece'},
    'Zonguldak':      {'lat': 41.46, 'lng': 31.79, 'risk': 0.32, 'zone': '3.Derece'},
}

# İl bazında fay hattı mesafesi (km) - eğitim verisiyle uyumlu
CITY_FAULT_DIST = {
    'Adana': 15, 'Adıyaman': 12, 'Afyonkarahisar': 22, 'Ağrı': 10,
    'Aksaray': 42, 'Amasya': 35, 'Ankara': 45, 'Antalya': 35,
    'Ardahan': 68, 'Artvin': 55, 'Aydın': 10, 'Balıkesir': 14,
    'Bartın': 50, 'Batman': 25, 'Bayburt': 50, 'Bilecik': 20,
    'Bingöl': 8, 'Bitlis': 15, 'Bolu': 6, 'Burdur': 24,
    'Bursa': 12, 'Çanakkale': 12, 'Çankırı': 48, 'Çorum': 40,
    'Denizli': 20, 'Diyarbakır': 25, 'Düzce': 4, 'Edirne': 22,
    'Elazığ': 10, 'Erzincan': 5, 'Erzurum': 18, 'Eskişehir': 40,
    'Gaziantep': 22, 'Giresun': 55, 'Gümüşhane': 52, 'Hakkari': 14,
    'Hatay': 8, 'Iğdır': 18, 'Isparta': 28, 'İstanbul': 5,
    'İzmir': 8, 'Kahramanmaraş': 8, 'Karabük': 50, 'Karaman': 52,
    'Kars': 15, 'Kastamonu': 50, 'Kayseri': 32, 'Kilis': 18,
    'Kırıkkale': 40, 'Kırklareli': 28, 'Kırşehir': 44, 'Kocaeli': 6,
    'Konya': 60, 'Kütahya': 22, 'Malatya': 12, 'Manisa': 12,
    'Mardin': 28, 'Mersin': 28, 'Muğla': 14, 'Muş': 10,
    'Nevşehir': 40, 'Niğde': 36, 'Ordu': 65, 'Osmaniye': 18,
    'Rize': 70, 'Sakarya': 10, 'Samsun': 55, 'Siirt': 22,
    'Sinop': 65, 'Sivas': 34, 'Şanlıurfa': 25, 'Şırnak': 20,
    'Tekirdağ': 20, 'Tokat': 30, 'Trabzon': 70, 'Tunceli': 7,
    'Uşak': 22, 'Van': 10, 'Yalova': 6, 'Yozgat': 38,
    'Zonguldak': 48,
}

# ============================================
# ANA SAYFA
# ============================================
@app.route('/')
def index():
    return render_template('index.html', cities=CITIES)

# ============================================
# RİSK SORGULAMA
# ============================================
@app.route('/risk', methods=['GET', 'POST'])
def risk():
    result = None
    error = None
    
    if request.method == 'POST':
        try:
            sehir = request.form.get('sehir')
            zemin = request.form.get('zemin')
            yas = int(request.form.get('yas', 10))
            kat = int(request.form.get('kat', 5))
            bulundugu_kat = int(request.form.get('bulundugu_kat', 3))
            
            sehir_encoded = le_city.transform([sehir])[0]
            zemin_encoded = le_soil.transform([zemin])[0]
            
            fay_uzaklik = CITY_FAULT_DIST.get(sehir, 25.0)
            input_data = pd.DataFrame([{
                'sehir_encoded': sehir_encoded,
                'zemin_encoded': zemin_encoded,
                'yas': yas,
                'kat': kat,
                'bulundugu_kat': bulundugu_kat,
                'fay_uzaklik': fay_uzaklik
            }])
            
            scaled = scaler_risk.transform(input_data)
            pred = risk_model.predict(scaled)[0]
            proba = risk_model.predict_proba(scaled)[0]
            
            risk_level = RISK_LEVELS[pred]
            confidence = max(proba) * 100
            
            result = {
                'sehir': sehir,
                'zemin': zemin,
                'zemin_desc': SOIL_DESC[zemin],
                'yas': yas,
                'kat': kat,
                'bulundugu_kat': bulundugu_kat,
                'risk_level': risk_level,
                'risk_color': RISK_COLORS[risk_level],
                'confidence': round(confidence, 2),
                'message': f'Bu bina için deprem risk seviyesi: {risk_level}'
            }
            
            session['last_risk'] = result
            
        except Exception as e:
            error = str(e)
    
    return render_template('risk.html', 
                         cities=CITIES, 
                         soil_types=SOIL_TYPES,
                         soil_desc=SOIL_DESC,
                         result=result,
                         error=error)

# ============================================
# FİYAT TAHMİNİ
# ============================================
@app.route('/price', methods=['GET', 'POST'])
def price():
    result = None
    error = None
    
    if request.method == 'POST':
        try:
            sehir = request.form.get('sehir')
            m2 = float(request.form.get('m2', 100))
            oda = int(request.form.get('oda', 3))
            yas = int(request.form.get('yas', 10))
            kat = int(request.form.get('kat', 5))
            bulundugu_kat = int(request.form.get('bulundugu_kat', 3))
            zemin = request.form.get('zemin', 'C')
            risk_skor = float(request.form.get('risk_skor', 0.5))
            
            sehir_encoded = le_city.transform([sehir])[0]
            zemin_encoded = le_soil.transform([zemin])[0]
            
            input_data = pd.DataFrame([{
                'm2': m2,
                'oda_sayisi': oda,
                'yas': yas,
                'kat': kat,
                'bulundugu_kat': bulundugu_kat,
                'sehir_encoded': sehir_encoded,
                'zemin_encoded': zemin_encoded,
                'risk_skor': risk_skor
            }])
            
            scaled = scaler_price.transform(input_data)
            pred = price_model.predict(scaled)[0]
            
            result = {
                'sehir': sehir,
                'm2': m2,
                'oda': oda,
                'yas': yas,
                'kat': kat,
                'bulundugu_kat': bulundugu_kat,
                'zemin': zemin,
                'risk_skor': risk_skor,
                'fiyat': round(pred, 0),
                'fiyat_format': f"{pred:,.0f} TL"
            }
            
            session['last_price'] = result
            
        except Exception as e:
            error = str(e)
    
    return render_template('price.html',
                         cities=CITIES,
                         soil_types=SOIL_TYPES,
                         soil_desc=SOIL_DESC,
                         result=result,
                         error=error)

# ============================================
# HARİTA
# ============================================
@app.route('/map')
def map_view():
    return render_template('map.html', cities=CITIES)

# ============================================
# KARŞILAŞTIRMA
# ============================================
@app.route('/compare')
def compare():
    return render_template('compare.html', cities=CITIES)

# ============================================
# RAPOR OLUŞTUR
# ============================================
@app.route('/report', methods=['GET', 'POST'])
def report():
    if request.method == 'POST':
        try:
            data = request.form
            sehir = data.get('sehir', 'İstanbul')
            risk_data = session.get('last_risk', {})
            price_data = session.get('last_price', {})
            
            return render_template('report.html',
                                 cities=CITIES,
                                 soil_types=SOIL_TYPES,
                                 soil_desc=SOIL_DESC,
                                 sehir=sehir,
                                 risk_data=risk_data,
                                 price_data=price_data)
        except Exception as e:
            return jsonify({'error': str(e)}), 400
    
    return render_template('report.html', cities=CITIES, soil_types=SOIL_TYPES, soil_desc=SOIL_DESC)

# ============================================
# PDF RAPOR İNDİR
# ============================================
@app.route('/download_pdf', methods=['POST'])
def download_pdf():
    try:
        data = request.get_json()
        sehir = data.get('sehir', 'İstanbul')
        
        os.makedirs('reports', exist_ok=True)
        filename = f'reports/rapor_{sehir}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf'
        
        c = canvas.Canvas(filename, pagesize=A4)
        c.setTitle(f'Deprem Riski Raporu - {sehir}')
        
        # Başlık
        c.setFont("Helvetica-Bold", 24)
        c.drawString(50, 750, f"DEPREM RİSKİ RAPORU")
        c.setFont("Helvetica-Bold", 16)
        c.drawString(50, 720, f"Şehir: {sehir}")
        c.line(50, 700, 550, 700)
        
        # Risk bilgileri
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, 670, "DEPREM RİSK BİLGİLERİ")
        c.setFont("Helvetica", 12)
        c.drawString(50, 645, f"Risk Seviyesi: {data.get('risk_level', 'Bilinmiyor')}")
        c.drawString(50, 625, f"Zemin Sınıfı: {data.get('zemin', 'Bilinmiyor')}")
        c.drawString(50, 605, f"Bina Yaşı: {data.get('yas', 'Bilinmiyor')}")
        c.drawString(50, 585, f"Kat Sayısı: {data.get('kat', 'Bilinmiyor')}")
        c.drawString(50, 565, f"Bulunduğu Kat: {data.get('bulundugu_kat', 'Bilinmiyor')}")
        
        # Fiyat bilgileri
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, 535, "KONUT DEĞERLENDİRME")
        c.setFont("Helvetica", 12)
        c.drawString(50, 510, f"Tahmini Fiyat: {data.get('fiyat', 'Bilinmiyor')} TL")
        c.drawString(50, 490, f"Metrekare: {data.get('m2', 'Bilinmiyor')} m²")
        c.drawString(50, 470, f"Oda Sayısı: {data.get('oda', 'Bilinmiyor')}")
        
        # Öneriler
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, 440, "ÖNERİLER")
        c.setFont("Helvetica", 12)
        risk_level = data.get('risk_level', '')
        if risk_level in ['Düşük', 'Orta']:
            c.drawString(50, 415, "✅ Bu bina deprem riski açısından güvenlidir.")
        else:
            c.drawString(50, 415, "⚠️ Bu bina deprem riski taşımaktadır. Detaylı inceleme önerilir.")
        
        c.drawString(50, 395, "🔍 Profesyonel bir zemin etüdü yaptırmanız tavsiye edilir.")
        c.drawString(50, 375, "🏗️ Binanın periyodik bakım ve güçlendirme kontrollerini yaptırın.")
        
        c.save()
        
        return jsonify({'success': True, 'filename': filename})
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

# ============================================
# HAKKINDA
# ============================================
@app.route('/about')
def about():
    return render_template('about.html')

# ============================================
# API ENDPOINT'LERİ
# ============================================
@app.route('/api/risk', methods=['POST'])
def api_risk():
    try:
        data = request.get_json()
        sehir = data.get('sehir')
        zemin = data.get('zemin', 'C')
        yas = data.get('yas', 10)
        kat = data.get('kat', 5)
        bulundugu_kat = data.get('bulundugu_kat', 3)
        
        sehir_encoded = le_city.transform([sehir])[0]
        zemin_encoded = le_soil.transform([zemin])[0]
        
        fay_uzaklik = CITY_FAULT_DIST.get(sehir, 25.0)
        input_data = pd.DataFrame([{
            'sehir_encoded': sehir_encoded,
            'zemin_encoded': zemin_encoded,
            'yas': yas,
            'kat': kat,
            'bulundugu_kat': bulundugu_kat,
            'fay_uzaklik': fay_uzaklik
        }])
        
        scaled = scaler_risk.transform(input_data)
        pred = risk_model.predict(scaled)[0]
        proba = risk_model.predict_proba(scaled)[0]
        
        return jsonify({
            'success': True,
            'sehir': sehir,
            'risk_level': RISK_LEVELS[pred],
            'confidence': round(max(proba) * 100, 2)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/price', methods=['POST'])
def api_price():
    try:
        data = request.get_json()
        sehir = data.get('sehir')
        m2 = data.get('m2', 100)
        oda = data.get('oda', 3)
        yas = data.get('yas', 10)
        zemin = data.get('zemin', 'C')
        risk_skor = data.get('risk_skor', 0.5)
        
        sehir_encoded = le_city.transform([sehir])[0]
        zemin_encoded = le_soil.transform([zemin])[0]
        
        input_data = pd.DataFrame([{
            'm2': m2,
            'oda_sayisi': oda,
            'yas': yas,
            'kat': 5,
            'bulundugu_kat': 3,
            'sehir_encoded': sehir_encoded,
            'zemin_encoded': zemin_encoded,
            'risk_skor': risk_skor
        }])
        
        scaled = scaler_price.transform(input_data)
        pred = price_model.predict(scaled)[0]
        
        return jsonify({
            'success': True,
            'price': round(pred, 0),
            'price_format': f"{pred:,.0f} TL"
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

# ============================================
# HARİTA VERİSİ
# ============================================
@app.route('/api/map_data')
def api_map_data():
    cities_list = []
    for city, info in CITIES_GEO.items():
        risk = info['risk']
        if risk >= 0.70:
            risk_label = 'Çok Yüksek'
            color = '#FF0033'
        elif risk >= 0.55:
            risk_label = 'Yüksek'
            color = '#FF6B6B'
        elif risk >= 0.40:
            risk_label = 'Orta'
            color = '#FFAA44'
        else:
            risk_label = 'Düşük'
            color = '#00D68F'
        cities_list.append({
            'name': city,
            'lat': info['lat'],
            'lng': info['lng'],
            'risk': risk,
            'risk_label': risk_label,
            'zone': info['zone'],
            'color': color,
        })
    return jsonify(cities_list)

if __name__ == '__main__':
    print("=" * 70)
    print("🌍 TÜRKİYE DEPREM RİSK ve KONUT DEĞERLENDİRME SİSTEMİ")
    print("=" * 70)
    print(f"📁 Ana Sayfa: http://localhost:5000/")
    print(f"📁 Risk Sorgulama: http://localhost:5000/risk")
    print(f"📁 Fiyat Tahmini: http://localhost:5000/price")
    print(f"📁 Harita: http://localhost:5000/map")
    print("=" * 70)
    app.run(debug=True, host='0.0.0.0', port=5000)