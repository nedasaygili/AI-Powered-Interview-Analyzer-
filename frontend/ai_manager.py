from google import genai
import os
import json
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

def mulakat_analiz_et(transkript):
    prompt = f"""
    Aşağıdaki mülakat metnini bir İnsan Kaynakları (İK) uzmanı gibi analiz et.
    Adayın özgüvenini, konuşma akıcılığını ve profesyonel iletişim becerilerini değerlendir.
    SADECE aşağıdaki JSON formatında cevap ver, başka hiçbir şey yazma.

    Metin: "{transkript}"

    JSON:
    {{
        "ozguven": 0,
        "iletisim": 0,
        "ozet_yorum": "Profesyonel değerlendirme."
    }}
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )
        temiz_cevap = response.text.replace('```json', '').replace('```', '').strip()
        return json.loads(temiz_cevap)
    except Exception as e:
        return {"error": str(e)}