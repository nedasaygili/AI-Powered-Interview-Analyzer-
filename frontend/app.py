import streamlit as st
import time
import requests
import plotly.graph_objects as go
from ai_manager import mulakat_analiz_et
from pdf_manager import pdf_rapor_olustur

BACKEND_URL = "http://localhost:8000"

st.set_page_config(page_title="AI Mülakat Analizi", page_icon="𓆜", layout="wide")

if "analiz_sonucu" not in st.session_state:
    st.session_state.analiz_sonucu = None
if "backend_rapor" not in st.session_state:
    st.session_state.backend_rapor = None

st.title("˙✮ 𓆝 𓆞 𓆝 𓆜 ⋆˚࿔ AI Mülakat Analiz Portalı")
st.write("---")

with st.sidebar:
    st.title("GÜNCEL PROJE DURUMU")
    st.info("Sistem Aktif ➜ Gemini 3 Bağlandı")
    st.markdown("---")
    st.markdown("### GELİŞTİRİCİLER:")
    st.write("Neda Filiz SAYGILI &")
    st.write("Emin BADUR")

st.subheader("Mülakat Videosunu Yükleyin")
uploaded_video = st.file_uploader(
    "Analiz edilecek .mp4 videosunu seçiniz:", type=["mp4", "mov", "avi"]
)

if uploaded_video:
    col_vid, col_text = st.columns([1, 1])

    with col_vid:
        st.video(uploaded_video)
        st.caption("Yüklenen Mülakat Videosu")

    with col_text:
        # Backend analizi henüz yapılmadıysa butonu göster
        if st.session_state.backend_rapor is None:
            if st.button("🎬 Videoyu Analiz Et (CV + Ses + NLP)", use_container_width=True):
                with st.spinner("Video backend'e gönderiliyor..."):
                    try:
                        files = {"file": (uploaded_video.name, uploaded_video.getvalue(), "video/mp4")}
                        resp = requests.post(f"{BACKEND_URL}/analyze", files=files, timeout=30)
                        resp.raise_for_status()
                        job_id = resp.json()["job_id"]
                    except Exception as e:
                        st.error(f"Backend'e bağlanılamadı: {e}")
                        st.stop()

                # Polling — done olana kadar bekle
                progress = st.progress(0, text="Pipeline başlatılıyor...")
                steps = [
                    (10, "Yüz ve göz analizi yapılıyor..."),
                    (30, "Ses dosyası çıkarılıyor..."),
                    (50, "Whisper ile transkript oluşturuluyor..."),
                    (70, "Duygu analizi yapılıyor..."),
                    (85, "NLP analizi yapılıyor..."),
                    (95, "Rapor oluşturuluyor..."),
                ]
                step_idx = 0
                for attempt in range(120):  # max 4 dakika
                    time.sleep(2)
                    try:
                        r = requests.get(f"{BACKEND_URL}/report/{job_id}", timeout=10)
                        data = r.json()
                    except Exception:
                        continue

                    status = data.get("status", "")
                    if step_idx < len(steps):
                        pct, msg = steps[min(step_idx, len(steps) - 1)]
                        progress.progress(pct, text=msg)
                        step_idx += 1

                    if status == "done":
                        progress.progress(100, text="Analiz tamamlandı!")
                        st.session_state.backend_rapor = data
                        st.rerun()
                    elif status == "error":
                        st.error(f"Backend hatası: {data.get('error', 'Bilinmeyen hata')}")
                        st.stop()

                st.error("Zaman aşımı — backend yanıt vermedi.")
                st.stop()

        # Transkript alanı — backend'den geldiyse doldur
        transkript_default = "Burada iletişim becerilerini ölçüyoruz."
        if st.session_state.backend_rapor:
            transkript_default = (
                st.session_state.backend_rapor
                .get("report", {})
                .get("transcript", {})
                .get("text", transkript_default)
            )
            st.success("✓ Backend analizi tamamlandı — transkript Whisper'dan geldi.")

        user_input = st.text_area(
            "Video Transkripti (Düzenlenebilir):",
            value=transkript_default,
            height=250,
        )

    # Gemini analiz butonu — backend raporu varsa göster
    if st.session_state.backend_rapor:
        st.markdown("---")
        rapor = st.session_state.backend_rapor.get("report", {})

        # Backend'den gelen ham skorlar (0-1 aralığı → 0-100'e çevir)
        eye_score    = rapor.get("eye_contact", {}).get("eye_contact_score", 0)
        conf_score   = rapor.get("confidence", {}).get("confidence_score", 0)
        fluency_score = rapor.get("nlp", {}).get("fluency_score", 0)
        pos_score    = rapor.get("emotion", {}).get("adjusted_positivity", 0)
        overall      = rapor.get("overall", {}).get("score", 0)

        if st.button("🤖 Gemini ile Yorum Üret", use_container_width=True):
            with st.spinner("Gemini adayı değerlendiriyor..."):
                gemini_prompt = f"""
Transkript: {user_input}

Nesnel ölçüm skorları (0-100):
- Göz teması: {round(eye_score * 100)}
- Özgüven (ses/duruş): {round(conf_score * 100)}
- Akıcılık: {round(fluency_score * 100)}
- Pozitiflik: {round(pos_score * 100)}
- Genel skor: {round(overall * 100)}
"""
                st.session_state.analiz_sonucu = mulakat_analiz_et(gemini_prompt)
                st.session_state.user_input_saved = user_input
                st.rerun()

    # Sonuçları göster
    if (
        st.session_state.analiz_sonucu
        and "error" not in st.session_state.analiz_sonucu
        and st.session_state.backend_rapor
    ):
        sonuc = st.session_state.analiz_sonucu
        rapor = st.session_state.backend_rapor.get("report", {})
        saved_text = st.session_state.get("user_input_saved", "")

        # Skorları backend'den al, Gemini'den al, birleştir
        eye_score   = rapor.get("eye_contact", {}).get("eye_contact_score", 0)
        conf_score  = rapor.get("confidence", {}).get("confidence_score", 0)
        fluency_score = rapor.get("nlp", {}).get("fluency_score", 0)
        pos_score   = rapor.get("emotion", {}).get("adjusted_positivity", 0)
        overall     = rapor.get("overall", {}).get("score", 0)

        ozguven   = sonuc.get("ozguven",  round(conf_score * 100))
        iletisim  = sonuc.get("iletisim", round(eye_score  * 100))
        akicilik  = round(fluency_score * 100)
        ikna      = round(pos_score     * 100)
        prof_dil  = round(overall       * 100)
        ozet_yorum = sonuc.get("ozet_yorum", "Yorum oluşturulamadı.")

        # Durum mesajı
        if ozguven >= 70:
            st.balloons()
            st.success(f"Aday, %{ozguven} özgüven puanıyla yüksek potansiyel gösterdi.")
        else:
            st.warning(f"⚠ Adayın özgüven puanı (%{ozguven}), geliştirilmesi gerekiyor.")

        # Metrikler
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Özgüven",    f"%{ozguven}")
        c2.metric("İletişim",   f"%{iletisim}")
        c3.metric("Akıcılık",   f"%{akicilik}")
        c4.metric("Genel Skor", f"%{prof_dil}")
        st.markdown("---")

        # Radar grafik
        st.subheader("🗠 Yetkinlik Analiz Grafiği")
        categories = ["Özgüven", "İletişim", "Akıcılık", "İkna Kabiliyeti", "Profesyonel Dil"]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=[ozguven, iletisim, akicilik, ikna, prof_dil],
            theta=categories,
            fill="toself",
            name="Aday Performansı",
            line_color="#2a529b",
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=False,
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Backend notları
        notes = rapor.get("overall", {}).get("notes", [])
        if notes:
            st.markdown("---")
            st.subheader("📋 Teknik Bulgular")
            for note in notes:
                st.write(f"• {note}")

        # Gemini yorumu
        st.markdown("---")
        st.markdown("### Yapay Zeka Analiz Raporu")
        st.info(ozet_yorum)

        # PDF
        st.markdown("---")
        st.subheader("📩 Kurumsal Çıktı")
        pdf_bytes = pdf_rapor_olustur(
            ozguven, iletisim, akicilik, ikna, ozet_yorum, saved_text
        )
        st.download_button(
            label="📄 Mülakat PDF Raporunu İndir",
            data=pdf_bytes,
            file_name=f"mulakat_raporu_{ozguven}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    elif (
        st.session_state.analiz_sonucu
        and "error" in st.session_state.analiz_sonucu
    ):
        st.error(f"Hata oluştu: {st.session_state.analiz_sonucu['error']}")
