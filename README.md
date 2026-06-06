\# RecruitVision — AI Destekli Mülakat Analiz Sistemi



Mülakat videolarını yapay zeka ile analiz eden, adayın göz teması, özgüven, konuşma akıcılığı ve duygu durumunu ölçen bir web uygulaması.



\## Proje Ekibi

\- \*\*Emin Badur\*\* — Backend (CV analizi, ses işleme, NLP, FastAPI)

\- \*\*Neda Filiz Saygılı\*\* — Frontend (Streamlit arayüzü, Gemini AI entegrasyonu, PDF rapor)



\## Sistem Mimarisi



```

Video Yükleme (Streamlit)

&#x20;       ↓

FastAPI Backend

├── CV Modülü        → Yüz tespiti, göz teması, baş açısı, göz kırpma

├── Ses Modülü       → Ses çıkarma, Whisper transkript, duygu analizi

├── NLP Modülü       → Konuşma akıcılığı, dolgu kelime analizi

└── Rapor Oluşturucu → JSON rapor, A-F notu

&#x20;       ↓

Streamlit Arayüzü

├── Radar grafik (5 eksen)

├── Teknik bulgular

├── Gemini AI yorumu

└── PDF rapor indirme

```



\## Kullanılan Teknolojiler



\### Backend

\- \*\*FastAPI\*\* — REST API sunucusu

\- \*\*MediaPipe\*\* — Yüz mesh tespiti, göz ve baş takibi

\- \*\*DeepFace\*\* — Duygu analizi (TensorFlow tabanlı)

\- \*\*OpenAI Whisper\*\* — Konuşma-metin dönüştürme

\- \*\*MoviePy\*\* — Video'dan ses çıkarma



\### Frontend

\- \*\*Streamlit\*\* — Web arayüzü

\- \*\*Plotly\*\* — Radar grafik

\- \*\*Google Gemini\*\* — AI tabanlı mülakat değerlendirmesi

\- \*\*FPDF + Matplotlib\*\* — PDF rapor üretimi



\## Kurulum



\### Gereksinimler

\- Python 3.11

\- FFmpeg (ses işleme için)



\### Backend Kurulumu



```bash

cd interview-analysis

python -m venv venv

.\\venv\\Scripts\\activate          # Windows

pip install numpy==1.26.4

pip install tensorflow==2.17.0 tf-keras

pip install opencv-python mediapipe

pip install moviepy openai-whisper

pip install deepface

pip install fastapi uvicorn\[standard] pandas python-multipart

```



\### Frontend Kurulumu



```bash

cd frontend-repo

pip install streamlit plotly requests fpdf2 matplotlib

pip install google-generativeai python-dotenv

```



Frontend klasöründe `.env` dosyası oluşturun:

```

GEMINI\_API\_KEY=your\_api\_key\_here

```



\## Çalıştırma



\### Yöntem 1 — Otomatik (Önerilen)

`projeyi\_baslat.bat` dosyasına çift tıklayın.



\### Yöntem 2 — Manuel



\*\*Terminal 1 — Backend:\*\*

```bash

cd interview-analysis

.\\venv\\Scripts\\activate

$env:WHISPER\_LANGUAGE="tr"

.\\venv\\Scripts\\uvicorn.exe api:app

```



\*\*Terminal 2 — Frontend:\*\*

```bash

cd frontend-repo

python -m streamlit run app.py

```



Uygulama: `http://localhost:8501`



\## API Endpoints



| Method | Endpoint | Açıklama |

|--------|----------|----------|

| POST | `/analyze` | Video yükle, analiz başlat |

| GET | `/report/{job\_id}` | Analiz sonucunu sorgula |

| DELETE | `/report/{job\_id}` | Job temizle |

| GET | `/health` | Sunucu durumu |



\## Analiz Metrikleri



| Metrik | Ağırlık | Kaynak |

|--------|---------|--------|

| Göz teması | %30 | MediaPipe |

| Özgüven | %30 | MediaPipe (baş stabilitesi + gülümseme) |

| Pozitiflik | %25 | DeepFace (duygu analizi) |

| Yüz varlığı | %15 | MediaPipe |



\*\*Not Sistemi:\*\* A (≥85), B (≥70), C (≥55), D (≥40), F (<40)

