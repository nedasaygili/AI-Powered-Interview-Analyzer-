# RecruitVision — AI Destekli Mülakat Analiz Sistemi

Mülakat videolarını yapay zeka ile analiz eden, adayın göz teması, özgüven, konuşma akıcılığı ve duygu durumunu ölçen bir web uygulaması.

## Proje Ekibi

- **Emin Badur** — Backend (CV analizi, ses işleme, NLP, FastAPI)
- **Neda Filiz Saygılı** — Frontend (Streamlit arayüzü, Gemini AI entegrasyonu, PDF rapor)

## Sistem Mimarisi

Kullanıcı videoyu Streamlit arayüzünden yükler. Video FastAPI backend'e gönderilir. Backend sırasıyla yüz/göz analizi (MediaPipe), ses çıkarma ve transkript (Whisper), duygu analizi (DeepFace) ve NLP analizi yapar. Sonuçlar JSON rapor olarak frontend'e döner. Frontend radar grafik, teknik bulgular ve Gemini AI yorumuyla sonuçları gösterir. PDF rapor indirilebilir.

## Kullanılan Teknolojiler

### Backend
- **FastAPI** — REST API sunucusu
- **MediaPipe** — Yüz mesh tespiti, göz ve baş takibi
- **DeepFace** — Duygu analizi (TensorFlow tabanlı)
- **OpenAI Whisper** — Konuşma-metin dönüştürme (medium model, Türkçe)
- **MoviePy** — Videodan ses çıkarma

### Frontend
- **Streamlit** — Web arayüzü
- **Plotly** — Radar grafik
- **Google Gemini** — AI tabanlı mülakat değerlendirmesi
- **FPDF + Matplotlib** — PDF rapor üretimi

## Kurulum

### Gereksinimler
- Python 3.11
- FFmpeg

### Backend

```bash
cd backend
python -m venv venv
.\venv\Scripts\activate
pip install numpy==1.26.4
pip install tensorflow==2.17.0 tf-keras
pip install opencv-python mediapipe
pip install moviepy openai-whisper
pip install deepface
pip install fastapi uvicorn[standard] pandas python-multipart
```

### Frontend

```bash
cd frontend
pip install streamlit plotly requests fpdf2 matplotlib
pip install google-genai python-dotenv
```

Frontend klasöründe `.env` dosyası oluşturun:

```
GEMINI_API_KEY=your_api_key_here
```

## Çalıştırma

### Otomatik (Önerilen)

`projeyi_baslat.bat` dosyasına çift tıklayın. Backend ve frontend otomatik başlar, tarayıcı açılır.

### Manuel

**Terminal 1 — Backend:**

```bash
cd backend
.\venv\Scripts\activate
set WHISPER_MODEL=medium
set WHISPER_LANGUAGE=tr
.\venv\Scripts\uvicorn.exe api:app
```

**Terminal 2 — Frontend:**

```bash
cd frontend
python -m streamlit run app.py
```

Uygulama: `http://localhost:8501`

## API Endpoints

| Method | Endpoint | Açıklama |
|--------|----------|----------|
| POST | `/analyze` | Video yükle, analiz başlat |
| GET | `/report/{job_id}` | Analiz sonucunu sorgula |
| DELETE | `/report/{job_id}` | Job temizle |
| GET | `/health` | Sunucu durumu |

## Analiz Metrikleri ve Ağırlıklar

| Metrik | Ağırlık | Kaynak |
|--------|---------|--------|
| Göz teması | %30 | MediaPipe |
| Özgüven | %30 | MediaPipe |
| Pozitiflik | %25 | DeepFace |
| Yüz varlığı | %15 | MediaPipe |

**Not sistemi:** A (85+), B (70+), C (55+), D (40+), F (40 altı)