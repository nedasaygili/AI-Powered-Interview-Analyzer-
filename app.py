import streamlit as st 
import time
import plotly.graph_objects as go
from ai_manager import mulakat_analiz_et

# Sayfanın en üstündeki başlık
st.set_page_config(page_title="AI Mülakat Analizi", page_icon="𓆜", layout="wide")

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
    # Video yüklendiğindeki iki sütun açılması
    col_vid, col_text = st.columns([1, 1])
    
    with col_vid:
        st.video(uploaded_video)
        st.caption("Yüklenen Mülakat Videosu")

    with col_text:
        st.info("Video yüklendiğinde Whisper modeli burayı otomatik dolduracak!")
        # Metin alanının video bağlantısı
        user_input = st.text_area(
            "Video Transkripti (Düzenlenebilir):", 
            value="Burada iletişim becerilerini ölçüyoruz.", # Test için değer
            height=250
        )

    # ANALİZ BUTONU
    st.markdown("---")
    if st.button("Videoyu Analiz Et ve Sonuçları Getir", use_container_width=True):
        with st.spinner('Yapay Zeka ile adayın özgüvenini ve hitabetini analiz ediyoruz... Biraz bekleyin lütfen'):
            sonuc = mulakat_analiz_et(user_input)
            
            if "error" not in sonuc:
                # Puanı değişkene çekmek
                ozguven = sonuc.get('ozguven', 0)
                iletisim = sonuc.get('iletisim', 0)

                # Şablon için 2 örnek (Emin'in çıkardığı veri gibi)
                akicilik = 80 
                ikna = 75
                
                # Balonlar
                if ozguven >= 70:
                    st.balloons()
                    st.success(f"Aday, %{ozguven} özgüven puanıyla yüksek potansiyel gösterdi.")
                else:
                    st.warning(f"⚠ Adayın özgüven puanı (%{ozguven}), geliştirilmesi gerek.")

                # metrikler
                c1, c2, c3 = st.columns(3)
                c1.metric("Özgüven Puanı", f"%{ozguven}")
                c2.metric("İletişim Puanı", f"%{iletisim}")
                c3.metric("Yeterlilik", "Olumlu" if ozguven >= 70 else "Olumsuz")
                st.markdown("---")

                # 2. GRAFİK BÖLÜMÜ 
                st.subheader("🗠 Yetkinlik Analiz Grafiği")
            
                # Radar Chart Oluşturma
                categories = ['Özgüven', 'İletişim', 'Akıcılık', 'İkna Kabiliyeti', 'Profesyonel Dil']
                fig = go.Figure()

                fig.add_trace(go.Scatterpolar(
                    r=[ ozguven, iletisim, akicilik, ikna, (ozguven+iletisim)/2],
                    theta=categories,
                    fill='toself',
                    name='Aday Performansı',
                    line_color="#2a529b" 
                ))

                fig.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, 100])
                    ),
                    showlegend=False,
                    template="plotly_dark" 
                )

                st.plotly_chart(fig, use_container_width=True)

                # DETAYLI ANALİZ
                st.markdown("---")
                st.markdown("### Yapay Zeka Analiz Raporu")
                st.info(sonuc.get('ozet_yorum', 'Yorum oluşturulamadı.'))

                # İŞLEMİ TAMAMLA BUTONU
                if st.button('✔ İşlemi Tamamla ve Kaydet'):
                    with st.spinner('Veriler sisteme işleniyor...'):
                        time.sleep(1)
                    st.success('Kayıt başarılı!')

    