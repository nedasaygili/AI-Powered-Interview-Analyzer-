import io
import os
from fpdf import FPDF
import plotly.graph_objects as go

def pdf_rapor_olustur(ozguven, iletisim, akicilik, ikna, yorum, transkript):
    """
    Windows sistem fontunu kullanarak Türkçe karakterli ve grafikli PDF raporu üretir.
    """
    pdf = FPDF()
    pdf.add_page()
    
    # 1. Windows Sistemindeki Orijinal Arial Fontlarını Tanımlıyoruz
    # Bu yöntem internet gerektirmez ve Türkçe karakterleri kusursuz basar kanka.
    font_path = r"C:\Windows\Fonts\arial.ttf"
    font_bold_path = r"C:\Windows\Fonts\arialbd.ttf"
    font_italic_path = r"C:\Windows\Fonts\ariali.ttf"
    
    # Eğer bir şekilde Linux/Mac veya farklı bir ortamda çalışırsa diye yedek kontrolü
    if os.path.exists(font_path):
        pdf.add_font("ArialTR", "", font_path, uni=True)
        pdf.add_font("ArialTR", "B", font_bold_path, uni=True)
        pdf.add_font("ArialTR", "I", font_italic_path, uni=True)
        aktif_font = "ArialTR"
    else:
        # Fallback (Sistem fontu bulunamazsa kütüphanenin standardına dön)
        aktif_font = "Helvetica"
    
    # Başlık Stil Ayarları
    pdf.set_font(aktif_font, "B", 14)
    pdf.cell(190, 10, "RECRUITVISION - AI MÜLAKAT ANALİZ RAPORU", ln=True, align="C")
    pdf.ln(5)
    
    # 1. Bölüm: Puanlar ve Metrikler
    pdf.set_font(aktif_font, "B", 11)
    pdf.cell(190, 8, "1. ADAY YETKİNLİK SKORLARI", ln=True, align="L")
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)
    
    pdf.set_font(aktif_font, "", 10)
    pdf.cell(95, 8, f"Özgüven Puanı: %{ozguven}", ln=False)
    pdf.cell(95, 8, f"İletişim Puanı: %{iletisim}", ln=True)
    pdf.cell(95, 8, f"Akıcılık Puanı: %{akicilik}", ln=False)
    pdf.cell(95, 8, f"İkna Kabiliyeti: %{ikna}", ln=True)
    
    karar = "OLUMLU (Baraj Geçildi)" if ozguven >= 70 else "GELİŞTİRİLMELI"
    pdf.cell(190, 8, f"Genel Yeterlilik Durumu: {karar}", ln=True)
    pdf.ln(5)
    
    # 2. Bölüm: Grafik Alanı
    pdf.set_font(aktif_font, "B", 11)
    pdf.cell(190, 8, "2. YETKİNLİK ANALİZ GRAFİĞİ", ln=True, align="L")
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)
    
    # Radar grafiği oluşturup byte imaja çevirme
    categories = ['Özgüven', 'İletişim', 'Akıcılık', 'İkna Kabiliyeti', 'Profesyonel Dil']
    prof_dil = int((ozguven + iletisim) / 2)
    
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=[ozguven, iletisim, akicilik, ikna, prof_dil],
        theta=categories,
        fill='toself',
        line_color="#2a529b"
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        width=400,
        height=300,
        margin=dict(l=40, r=40, t=20, b=20)
    )
    
    img_bytes = fig.to_image(format="png")
    img_io = io.BytesIO(img_bytes)
    
    # Grafiği rapora göm
    pdf.image(img_io, x=55, y=pdf.get_y(), w=100)
    pdf.ln(65)
    
    # 3. Bölüm: Değerlendirme Raporu
    pdf.set_font(aktif_font, "B", 11)
    pdf.cell(190, 8, "3. YAPAY ZEKA DEĞERLENDİRME RAPORU", ln=True, align="L")
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)
    
    pdf.set_font(aktif_font, "", 10)
    pdf.multi_cell(190, 6, yorum)
    pdf.ln(5)
    
    # 4. Bölüm: Transkript
    pdf.set_font(aktif_font, "B", 11)
    pdf.cell(190, 8, "4. MÜLAKAT TRANSKRİPTİ", ln=True, align="L")
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)
    
    pdf.set_font(aktif_font, "I", 9)
    pdf.multi_cell(190, 5, transkript)
    
    return bytes(pdf.output(dest='S'))