import google.generativeai as genai
import os
import json
from dotenv import load_dotenv

# .env yükle
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=api_key)

def mulakat_analiz_et(transkript):
    model = genai.GenerativeModel('models/gemini-3-flash-preview')
    
    prompt = f"""
    Aşağıdaki mülakat metnini bir İK uzmanı gibi analiz et ve SADECE aşağıdaki JSON formatında cevap ver. 
    Başka hiçbir açıklama metni ekleme.
    
    Metin: "{transkript}"
    
    İstediğim JSON formatı:
    {{
        "teknik_puan": 85,
        "iletisim_puanı": 90,
        "ozet_yorum": "Adayın performansı şöyledir..."
    }}
    """
    
    try:
        response = model.generate_content(prompt)
        # Gemini bazen ```json ... ``` içinde verir, onu temizleyip sözlüğe çeviriyoruz
        temiz_cevap = response.text.replace('```json', '').replace('```', '').strip()
        return json.loads(temiz_cevap)
    except Exception as e:
        return {{"error": str(e)}}