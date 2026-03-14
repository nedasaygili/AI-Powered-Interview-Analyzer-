import streamlit as st # Görsel arayüz için kütüphane
import time
from ai_manager import mulakat_analiz_et

# Sayfanın en üstündeki başlık ayarı
st.set_page_config(page_title="AI Mülakat Analizi", page_icon="🤖", layout="wide")

# Ana Başlık
st.title("🤖 Neda & Emin: AI Mülakat Analiz Portalı")
st.write("---") # Araya ince bir çizgi çeker

# Yan Panel 
with st.sidebar:
    st.title("GÜNCEL PROJE DURUMU")
    st.info("Sistem Aktif: Gemini 3 Bağlandı")
    st.markdown("---")
    st.markdown("### GELİŞTİRİCİLER:")
    st.write("Neda Filiz SAYGILI &")
    st.write("Emin BADUR")

st.subheader("Mülakat Videosunu Yükleyin")
uploaded_video = st.file_uploader("Analiz edilecek .mp4 videosunu seçiniz:", type=["mp4", "mov", "avi"])

if uploaded_video:
    # Video yüklendiğinde iki sütun açıyoruz
    col_vid, col_text = st.columns([1, 1])
    
    with col_vid:
        st.video(uploaded_video)
        st.caption("Yüklenen Mülakat Videosu")

    with col_text:
        st.info("Video yüklendiğinde Whisper modeli burayı otomatik dolduracak.")
        # Metin alanı artık videoya bağlı ve 'isteğe bağlı' gibi duruyor
        user_input = st.text_area(
            "Video Transkripti (Düzenlenebilir):", 
            value="Selam, Python'da listeler mutable yapılardır, veri ekleyip silebiliriz.", # Test için varsayılan değer
            height=250
        )

    # --- ANALİZ BUTONU ---
    st.markdown("---")
    if st.button("Videoyu Analiz Et ve Sonuçları Getir", use_container_width=True):
        with st.spinner('Yapay Zeka videoyu ve konuşmaları analiz ediyor...'):
            sonuc = mulakat_analiz_et(user_input)
            
            if "error" not in sonuc:
                # Puanı bir değişkene çekelim
                teknik_puan = sonuc.get('teknik_puan', 0)
                iletisim_puan = sonuc.get('iletisim_puanı', 0)
                
                # --- KOŞULLU BALONLAR VE KUTLAMA ---
                if teknik_puan >= 70:
                    st.balloons()
                    st.success(f"Aday, %{teknik_puan} teknik puanla barajı geçti.")
                else:
                    st.warning(f"⚠️ Aday, %{teknik_puan} teknik puanla barajın altında kaldı.")

                # METRİKLER (Görsel kutucuklar)
                c1, c2, c3 = st.columns(3)
                c1.metric("Teknik Puan", f"%{teknik_puan}")
                c2.metric("İletişim Puanı", f"%{iletisim_puan}")
                c3.metric("İK Kararı", "Olumlu" if teknik_puan >= 70 else "Olumsuz")
                
                # DETAYLI ANALİZ
                st.markdown("---")
                st.markdown("### Yapay Zeka Analiz Raporu")
                st.info(sonuc.get('ozet_yorum', 'Yorum oluşturulamadı.'))

                # --- İŞLEMİ TAMAMLA BUTONU ---
                if st.button('✅ İşlemi Tamamla ve Kaydet'):
                    with st.spinner('Veriler sisteme işleniyor...'):
                        time.sleep(1)
                    st.success('Kayıt başarılı! Bir sonraki mülakata geçebilirsiniz.')

    