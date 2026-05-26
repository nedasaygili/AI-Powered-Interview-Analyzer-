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
    Aşağıdaki mülakat metnini bir İnsan Kaynakları (İK) uzmanı gibi analiz et. 
    Adayın özgüvenini, konuşma akıcılığını ve profesyonel iletişim becerilerini en detaylı şekilde değerlendir.
    SADECE aşağıdaki JSON formatında cevap ver. Başka hiçbir açıklama metni ekleme.
    
    Metin: "{transkript}"
    
    İstediğim JSON formatı:
    {{
        "ozguven": (0-100 arası bir sayı),
        "iletisim": (0-100 arası bir sayı),
        "ozet_yorum": "Adayın özgüveni ve hitabeti hakkında profesyonel bir değerlendirme."
    }}
    """
    
    try:
        response = model.generate_content(prompt)
        # Gemini bazen ```json ... ``` içinde verir, onu temizleyip sözlüğe çeviriyoruz
        temiz_cevap = response.text.replace('```json', '').replace('```', '').strip()
        return json.loads(temiz_cevap)
    except Exception as e:
        return {{"error": str(e)}}