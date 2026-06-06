import io
import os
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from fpdf import FPDF


def _radar_png(ozguven, iletisim, akicilik, ikna, prof_dil):
    kategoriler = ["Özgüven", "İletişim", "Akıcılık", "İkna\nKabiliyeti", "Profesyonel\nDil"]
    degerler = [ozguven, iletisim, akicilik, ikna, prof_dil]

    N = len(kategoriler)
    angles = [n / float(N) * 2 * math.pi for n in range(N)]
    angles += angles[:1]
    degerler_closed = degerler + degerler[:1]

    fig, ax = plt.subplots(figsize=(3.0, 3.0), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    ax.plot(angles, degerler_closed, color="#2a529b", linewidth=2)
    ax.fill(angles, degerler_closed, color="#2a529b", alpha=0.35)

    font_path = r"C:\Windows\Fonts\arial.ttf"
    if os.path.exists(font_path):
        prop = fm.FontProperties(fname=font_path, size=7)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(kategoriler, fontproperties=prop, color="white")
    else:
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(kategoriler, color="white", fontsize=7)

    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], color="#888888", fontsize=6)
    ax.grid(color="#333333", linewidth=0.5)
    ax.spines["polar"].set_color("#333333")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=100, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def pdf_rapor_olustur(ozguven, iletisim, akicilik, ikna, yorum, transkript, prof_dil=None):
    if prof_dil is None:
        prof_dil = int((ozguven + iletisim) / 2)

    pdf = FPDF()
    pdf.add_page()

    font_path        = r"C:\Windows\Fonts\arial.ttf"
    font_bold_path   = r"C:\Windows\Fonts\arialbd.ttf"
    font_italic_path = r"C:\Windows\Fonts\ariali.ttf"

    if os.path.exists(font_path):
        pdf.add_font("ArialTR", "",  font_path,         uni=True)
        pdf.add_font("ArialTR", "B", font_bold_path,    uni=True)
        pdf.add_font("ArialTR", "I", font_italic_path,  uni=True)
        f = "ArialTR"
    else:
        f = "Helvetica"

    # Başlık
    pdf.set_font(f, "B", 14)
    pdf.cell(190, 10, "RECRUITVISION - AI MÜLAKAT ANALİZ RAPORU", ln=True, align="C")
    pdf.ln(4)

    # Bölüm 1: Skorlar
    pdf.set_font(f, "B", 11)
    pdf.cell(190, 8, "1. ADAY YETKİNLİK SKORLARI", ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)
    pdf.set_font(f, "", 10)
    pdf.cell(95, 7, f"Özgüven Puanı: %{ozguven}",    ln=False)
    pdf.cell(95, 7, f"İletişim Puanı: %{iletisim}",  ln=True)
    pdf.cell(95, 7, f"Akıcılık Puanı: %{akicilik}",  ln=False)
    pdf.cell(95, 7, f"İkna Kabiliyeti: %{ikna}",     ln=True)
    pdf.cell(95, 7, f"Profesyonel Dil: %{prof_dil}", ln=True)
    karar = "OLUMLU (Baraj Geçildi)" if ozguven >= 70 else "GELİŞTİRİLMELİ"
    pdf.cell(190, 7, f"Genel Yeterlilik Durumu: {karar}", ln=True)
    pdf.ln(4)

    # Bölüm 2: Grafik
    pdf.set_font(f, "B", 11)
    pdf.cell(190, 8, "2. YETKİNLİK ANALİZ GRAFİĞİ", ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    GRAFIK_W = 80   # mm — PDF genişliğinde
    GRAFIK_H = 80   # mm — figsize(3,3) @ dpi=100 → ~300px → ~80mm
    grafik_y = pdf.get_y()
    img_buf = _radar_png(ozguven, iletisim, akicilik, ikna, prof_dil)
    pdf.image(img_buf, x=65, y=grafik_y, w=GRAFIK_W, h=GRAFIK_H)
    pdf.set_y(grafik_y + GRAFIK_H + 6)   # grafiğin altına tam konumlan

    # Bölüm 3: Gemini yorumu
    pdf.set_font(f, "B", 11)
    pdf.cell(190, 8, "3. YAPAY ZEKA DEĞERLENDİRME RAPORU", ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)
    pdf.set_font(f, "", 10)
    pdf.multi_cell(190, 6, yorum)
    pdf.ln(4)

    # Bölüm 4: Transkript
    pdf.set_font(f, "B", 11)
    pdf.cell(190, 8, "4. MÜLAKAT TRANSKRİPTİ", ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)
    pdf.set_font(f, "I", 9)
    pdf.multi_cell(190, 5, transkript)

    return bytes(pdf.output(dest="S"))