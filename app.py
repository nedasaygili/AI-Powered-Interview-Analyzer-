import streamlit as st 
import time
import plotly.graph_objects as go
from ai_manager import mulakat_analiz_et
from pdf_manager import pdf_rapor_olustur # <--- YENİ DOSYAYI BURAYA BAĞLADIK KANKA

# Sayfanın en üstündeki başlık
st.set_page_config(page_title="AI Mülakat Analizi", page_icon="𓆜", layout="wide")

# --- STREAMLIT SESSION STATE (HAFIZA) AYARI ---
if "analiz_sonucu" not in st.session_state:
    st.session_state.analiz_sonucu = None

# Ana Başlık
st.title("˙✮ 𓆝 𓆞 𓆝 𓆜 ⋆˚࿔ AI Mülakat Analiz Portalı")
st.write("---") 

# Yan Panel 
with st.sidebar:
    st.title("GÜNCEL PROJE DURUMU")
    st.info("Sistem Aktif ➜ Gemini 3 Bağlandı")
    st.markdown("---")
    st.markdown("### GELİŞTİRİCİLER:")
    st.write("Neda Filiz SAYGILI &")
    st.write("Emin BADUR")

st.subheader("Mülakat Videosunu Yükleyin")
uploaded_video = st.file_uploader("Analiz edilecek .mp4 videosunu seçiniz:", type=["mp4", "mov", "avi"])

if uploaded_video:
    col_vid, col_text = st.columns([1, 1])
    
    with col_vid:
        st.video(uploaded_video)
        st.caption("Yüklenen Mülakat Videosu")

    with col_text:
        st.info("Video yüklendiğinde Whisper modeli burayı otomatik dolduracak!")
        user_input = st.text_area(
            "Video Transkripti (Düzenlenebilir):", 
            value="Burada iletişim becerilerini ölçüyoruz.",
            height=250
        )
    
    # ANALİZ BUTONU
    st.markdown("---")
    if st.button("Videoyu Analiz Et ve Sonuçları Getir", use_container_width=True):
        with st.spinner('Yapay Zeka ile adayın özgüvenini ve hitabetini analiz ediyoruz... Biraz bekleyin lütfen'):
            st.session_state.analiz_sonucu = mulakat_analiz_et(user_input)
            st.session_state.user_input_saved = user_input

    # --- HAFIZADAN VERİLERİ OKUMA VE EKRANA BASMA ---
    if st.session_state.analiz_sonucu and "error" not in st.session_state.analiz_sonucu:
        sonuc = st.session_state.analiz_sonucu
        saved_text = st.session_state.user_input_saved
        
        ozguven = sonuc.get('ozguven', 0)
        iletisim = sonuc.get('iletisim', 0)
        akicilik = 80 
        ikna = 75
        prof_dil = int((ozguven + iletisim) / 2)
        ozet_yorum = sonuc.get('ozet_yorum', 'Yorum oluşturulamadı.')
        
        # Koşullu Durum Mesajları
        if ozguven >= 70:
            st.balloons()
            st.success(f"Aday, %{ozguven} özgüven puanıyla yüksek potansiyel gösterdi.")
        else:
            st.warning(f"⚠ Adayın özgüven puanı (%{ozguven}), geliştirilmesi gerek.")

        # Metrikler
        c1, c2, c3 = st.columns(3)
        c1.metric("Özgüven Puanı", f"%{ozguven}")
        c2.metric("İletişim Puanı", f"%{iletisim}")
        c3.metric("Yeterlilik", "Olumlu" if ozguven >= 70 else "Olumsuz")
        st.markdown("---")

        # Grafik Bölümü 
        st.subheader("🗠 Yetkinlik Analiz Grafiği")
        categories = ['Özgüven', 'İletişim', 'Akıcılık', 'İkna Kabiliyeti', 'Profesyonel Dil']
        fig = go.Figure()

        fig.add_trace(go.Scatterpolar(
            r=[ozguven, iletisim, akicilik, ikna, prof_dil],
            theta=categories,
            fill='toself',
            name='Aday Performansı',
            line_color="#2a529b" 
        ))

        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=False,
            template="plotly_dark" 
        )
        st.plotly_chart(fig, use_container_width=True)

        # Detaylı Yapay Zeka Raporu
        st.markdown("---")
        st.markdown("### Yapay Zeka Analiz Raporu")
        st.info(ozet_yorum)

        # --- PDF İNDİRME ALANI (Artık pdf_manager'dan besleniyor) ---
        st.markdown("---")
        st.subheader("📩 Kurumsal Çıktı")
        
        # pdf_manager.py dosyasındaki fonksiyonu çağırıyoruz
        pdf_bytes = pdf_rapor_olustur(ozguven, iletisim, akicilik, ikna, ozet_yorum, saved_text)
        
        st.download_button(
            label="📄 Mülakat PDF Raporunu İndir",
            data=pdf_bytes,
            file_name=f"mulakat_raporu_{ozguven}.pdf",
            mime="application/pdf",
            use_container_width=True
        )
            
    elif st.session_state.analiz_sonucu and "error" in st.session_state.analiz_sonucu:
        st.error(f"Hata oluştu kanka: {st.session_state.analiz_sonucu['error']}")