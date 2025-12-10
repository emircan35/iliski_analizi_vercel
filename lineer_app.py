import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from sklearn.linear_model import LogisticRegression

# Sayfa Ayarları
st.set_page_config(page_title="İlişki Dinamikleri Analizi", layout="wide", initial_sidebar_state="expanded")

# --- 0. SORU LİSTESİ (Gottman / Yöntem Ölçeği - 54 Soru) ---
QUESTIONS = [
    "1. Tartışmalarımız kötüye gittiğinde birimiz özür dilerse konu kapanır.",
    "2. Zor zamanlarda bile farklılıklarımızı görmezden gelebileceğimizi biliyorum.",
    "3. Gerektiğinde tartışmalarımızı baştan alıp düzeltebiliriz.",
    "4. Eşimle bir konuyu tartışırken ona ulaşmak (iletişim kurmak) eninde sonunda işe yarar.",
    "5. Eşimle geçirdiğim zaman benim için özeldir.",
    "6. Evde partner olarak baş başa vaktimiz olmaz. (Ters)",
    "7. Biz bir aileden ziyade, aynı evi paylaşan iki yabancı gibiyiz. (Ters)",
    "8. Tatillerimizi eşimle geçirmekten keyif alırım.",
    "9. Eşimle seyahat etmekten keyif alırım.",
    "10. Çoğu hedefimiz eşimle ortaktır.",
    "11. Geleceğe baktığımda, eşimle uyum içinde olduğumuzu görüyorum.",
    "12. Eşimle kişisel özgürlük konusunda benzer değerlere sahibiz.",
    "13. Eşimle benzer eğlence anlayışına sahibiz.",
    "14. İnsanlar (çocuklar, arkadaşlar vb.) hakkındaki hedeflerimizin çoğu aynıdır.",
    "15. Eşimle hayallerimiz benzer ve uyumludur.",
    "16. Sevginin ne olması gerektiği konusunda eşimle uyumluyuz.",
    "17. Eşimle hayatta mutlu olmakla ilgili aynı görüşleri paylaşırız.",
    "18. Evliliğin nasıl olması gerektiği konusunda benzer fikirlere sahibiz.",
    "19. Evlilikte rollerin nasıl olması gerektiği konusunda benzer fikirlere sahibiz.",
    "20. Güven konusunda benzer değerlere sahibiz.",
    "21. Eşimin tam olarak nelerden hoşlandığını bilirim.",
    "22. Eşim hasta olduğunda nasıl ilgilenilmek istediğini bilirim.",
    "23. Eşimin en sevdiği yemeği bilirim.",
    "24. Eşimin hayatında ne tür streslerle karşı karşıya olduğunu söyleyebilirim.",
    "25. Eşimin iç dünyası hakkında bilgi sahibiyim.",
    "26. Eşimin temel kaygılarını bilirim.",
    "27. Eşimin şu anki stres kaynaklarının neler olduğunu biliyorum.",
    "28. Eşimin umutlarını ve dileklerini biliyorum.",
    "29. Eşimi çok iyi tanırım.",
    "30. Eşimin arkadaşlarını ve sosyal ilişkilerini bilirim.",
    "31. Eşimle tartışırken kendimi agresif hissederim.",
    "32. Tartışırken genellikle 'sen hep böylesin' veya 'sen asla yapmazsın' gibi ifadeler kullanırım.",
    "33. Tartışmalarımız sırasında olumsuz ifadeler kullanabilirim.",
    "34. Tartışmalarımız sırasında kırıcı ifadeler kullanabilirim.",
    "35. Tartışırken hakaret edebilirim.",
    "36. Tartışırken aşağılayıcı olabilirim.",
    "37. Eşimle tartışmalarımız sakin geçmez.",
    "38. Eşimin konuları açma tarzından nefret ederim.",
    "39. Kavgalar genellikle aniden patlak verir.",
    "40. Daha ne olduğunu anlamadan kavgaya başlarız.",
    "41. Eşimle bir şey hakkında konuşurken sakinliğim aniden bozulur.",
    "42. Tartışırken sadece ortamdan çıkar giderim ve tek kelime etmem.",
    "43. Genellikle ortamı biraz sakinleştirmek için sessiz kalırım.",
    "44. Bazen evden bir süreliğine ayrılmanın iyi olacağını düşünürüm.",
    "45. Eşimle tartışmaktansa sessiz kalmayı tercih ederim.",
    "46. Tartışmada haklı olsam bile karşı tarafı üzmemek için susarım.",
    "47. Tartışırken öfkemi kontrol edememekten korktuğum için sessiz kalırım.",
    "48. Tartışmalarımızda kendimi haklı hissederim.",
    "49. Suçlandığım şeylerle hiçbir ilgim yok.",
    "50. Aslında suçlandığım konularda suçlu olan ben değilim.",
    "51. Evdeki sorunlarda hatalı olan ben değilim.",
    "52. Eşime yetersizliğini söylemekten çekinmem.",
    "53. Tartışırken eşime yetersiz olduğu konuları hatırlatırım.",
    "54. Eşime beceriksizliğini söylemekten korkmam."
]

# --- 1. VERİ SETİ YÜKLEME VE EĞİTİM (ARKA PLAN) ---
@st.cache_resource
def load_and_train_weights():
    """Veri setini yükler ve her grubun ağırlığını Lojistik Regresyon ile hesaplar."""
    try:
        try:
            df = pd.read_excel("divorce_data excel.xltx")
        except:
            df = pd.read_csv("divorce_data.csv", sep=";")
        
        X = df.iloc[:, 0:54].values
        y = df.iloc[:, -1].values
        
        model = LogisticRegression(max_iter=1000)
        model.fit(X, y)
        
        weights = np.abs(model.coef_[0])
        return weights
        
    except Exception as e:
        # Veri seti yoksa varsayılan eşit ağırlıklar (Fallback)
        return np.ones(54) * 0.5

weights = load_and_train_weights()

# --- 2. GRUPLARI TANIMLA (Python Indexing 0-based) ---
# A: İletişim (Q10-Q20) -> Index 9-19
# B: Duygusal Kopukluk (Q5-Q9) -> Index 4-8
# C: Çatışma (Q21-Q30) -> Index 20-29
# D: Ortak Paylaşım (Q1-Q4) -> Index 0-3
# E: Saygısızlık (Q31-Q41) -> Index 30-40
# F: Güvensizlik (Q42-Q47) -> Index 41-46
# G: Gelecek Kaygısı (Q48-Q54) -> Index 47-53

groups_idx = {
    'A': list(range(9, 20)), 'B': list(range(4, 9)), 'C': list(range(20, 30)),
    'D': list(range(0, 4)),  'E': list(range(30, 41)), 'F': list(range(41, 47)),
    'G': list(range(47, 54))
}

# Grup Ağırlık Ortalamalarını Hesapla ve Normalize Et
group_weights = {}
for key, idxs in groups_idx.items():
    group_weights[key] = np.mean(weights[idxs])

w_total = sum(group_weights.values())
for key in group_weights:
    group_weights[key] /= w_total

# --- 3. ARAYÜZ TASARIMI ---
st.title("🔬 İkili İlişki Dinamikleri Analiz Sistemi")
st.markdown("""
Lütfen aşağıdaki soruları **0 (Asla)** ile **4 (Her Zaman)** arasında puanlayın.
Sistem, verdiğiniz cevaplara göre ilişkinizin matematiksel modelini çıkaracaktır.
""")

with st.sidebar:
    st.header("Anket")
    if st.button("🎲 Rastgele Doldur (Test)"):
        user_answers = np.random.randint(0, 5, 54)
    else:
        user_answers = np.zeros(54)

    # Soruları Gruplayarak Göster
    with st.expander("Bölüm 1: Çatışma Çözümü ve Uyum (Q1-Q9)", expanded=True):
        for i in range(9):
            user_answers[i] = st.slider(QUESTIONS[i], 0, 4, int(user_answers[i]), key=f"q{i}")
            
    with st.expander("Bölüm 2: Ortak Hedefler ve Değerler (Q10-Q20)"):
        for i in range(9, 20):
            user_answers[i] = st.slider(QUESTIONS[i], 0, 4, int(user_answers[i]), key=f"q{i}")
            
    with st.expander("Bölüm 3: Partnerini Tanıma (Q21-Q30)"):
        for i in range(20, 30):
            user_answers[i] = st.slider(QUESTIONS[i], 0, 4, int(user_answers[i]), key=f"q{i}")

    with st.expander("Bölüm 4: Çatışma ve Negatiflik (Q31-Q41)"):
        for i in range(30, 41):
            user_answers[i] = st.slider(QUESTIONS[i], 0, 4, int(user_answers[i]), key=f"q{i}")

    with st.expander("Bölüm 5: Kaçınma ve Savunma (Q42-Q54)"):
        for i in range(41, 54):
            user_answers[i] = st.slider(QUESTIONS[i], 0, 4, int(user_answers[i]), key=f"q{i}")

    analyze_btn = st.button("🚀 Analizi Başlat", type="primary")

# --- 4. ANALİZ MOTORU ---
if analyze_btn:
    st.divider()
    
    # 1. Normalizasyon
    Qn = user_answers / 4.0
    
    # 2. Grup Skorları
    scores = {}
    for key, idxs in groups_idx.items():
        scores[key] = np.mean(Qn[idxs])
        
    An, Bn, Cn = scores['A'], scores['B'], scores['C']
    Dn, En, Fn, Gn = scores['D'], scores['E'], scores['F'], scores['G']
    
    # 3. Parametre Hesabı
    w = group_weights
    sum_neg_w = w['E'] + w['F'] + w['G'] + w['C']
    Score_Neg = (w['E']*En + w['F']*Fn + w['G']*Gn + w['C']*Cn) / sum_neg_w
    
    sum_pos_w = w['A'] + w['B'] + w['D']
    Score_Pos = (w['A']*An + w['B']*Bn + w['D']*Dn) / sum_pos_w
    
    Net_Sentiment = Score_Pos - Score_Neg
    
    # Zeta ve Omega
    zeta = 0.6 + (0.7 * Net_Sentiment)
    zeta = max(0.1, min(zeta, 1.5))
    
    wn = 1.5 + (2.5 * Score_Neg)
    wn = max(0.5, min(wn, 4.0))
    
    # 4. Transfer Fonksiyonu
    num_core = [wn**2]
    den_core = [1, 2*zeta*wn, wn**2]
    
    pA_loc = 2 + (3 * An)
    pB_loc = 3 + (3 * Bn)
    
    # Unstable Pole Check
    is_unstable = False
    if Gn > 0.8:
        den_G = [1, -0.5] # RHP
        is_unstable = True
    else:
        den_G = [0.1, 1] # LHP
        
    den_slow = np.convolve([1/pA_loc, 1], [1/pB_loc, 1])
    den_slow = np.convolve(den_slow, den_G)
    
    # RHP Zero Check
    has_rhp_zero = False
    if Cn > 0.6:
        z_loc = 1.5 / Cn
        num_zero = [-1/z_loc, 1] # RHP Zero
        has_rhp_zero = True
    else:
        num_zero = [0.5, 1]
        
    num_final = np.convolve(num_core, num_zero)
    den_final = np.convolve(den_core, den_slow)
    
    # Steady State Scaling
    dc_gain = num_final[-1] / den_final[-1]
    y_ss_target = Score_Pos - (0.5 * Score_Neg)
    y_ss_target = max(0.1, y_ss_target)
    
    if abs(dc_gain) < 1e-6: dc_gain = 1.0
    scaling_factor = y_ss_target / dc_gain
    
    num_final = num_final * scaling_factor
    system_scaled = signal.TransferFunction(num_final, den_final)
    
    # --- 5. SONUÇ GÖSTERİMİ ---
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Duygusal Denge (Zeta)", f"{zeta:.2f}")
    col2.metric("Tepki Hızı (Wn)", f"{wn:.2f}")
    col3.metric("Kararlılık Durumu", "KARARSIZ" if is_unstable else "KARARLI", 
                delta="-Riskli" if is_unstable else "+Güvenli")
    col4.metric("Tahmini Mutluluk", f"{y_ss_target:.2f}/1.0")

    # Yorum
    st.subheader("📋 Analiz Raporu")
    commentary = ""
    if is_unstable:
        commentary += "⚠️ **KRİTİK:** Gelecek kaygısı ve savunmacılık nedeniyle sistemde kararsızlık (unstable pole) tespit edildi. Bu durum, kontrolsüz bırakılırsa ayrılık riskini artırır. "
    elif zeta < 0.4:
        commentary += "İlişki **'Underdamped' (Düşük Sönümlemeli)** yapıda. Tartışmalar hızla büyüyor ve durulması zaman alıyor. Çok tutkulu ama yorucu bir dinamik. "
    elif zeta > 0.9:
        commentary += "İlişki **'Overdamped' (Aşırı Sönümlü)** yapıda. Çok güvenli ama heyecan eksikliği veya sorunları halı altına süpürme (tepkisizlik) riski var. "
    else:
        commentary += "İlişki **'Dengeli'** bir yapıda. Sorunlara verilen tepkiler sağlıklı bir sürede sönümleniyor. "
        
    if has_rhp_zero:
        commentary += "Ayrıca **'Ters Tepki' (Non-Minimum Phase)** davranışı gözlendi. Bir sorun olduğunda ilk tepkiler genelde savunmacı/negatif oluyor, ancak zamanla doğru noktaya geliniyor."
        
    st.info(commentary)

    # Grafikler
    tab1, tab2, tab3 = st.tabs(["Zaman Cevabı (Step)", "Kutup-Sıfır Haritası", "Frekans Cevabı (Bode)"])
    
    with tab1:
        t, y = signal.step(system_scaled, N=1000)
        fig, ax = plt.subplots()
        ax.plot(t, y, linewidth=2)
        ax.axhline(y_ss_target, color='r', linestyle='--', label='Hedef')
        ax.set_title("Step Response (Olaylara Tepki)")
        ax.set_xlabel("Zaman (birim)")
        ax.set_ylabel("İlişki Tatmini")
        ax.grid(True)
        ax.legend()
        st.pyplot(fig)
        
    with tab2:
        poles = system_scaled.poles
        zeros = system_scaled.zeros
        fig, ax = plt.subplots()
        ax.scatter(np.real(poles), np.imag(poles), marker='x', color='r', s=100, label='Kutuplar')
        ax.scatter(np.real(zeros), np.imag(zeros), marker='o', color='b', s=100, label='Sıfırlar')
        ax.axvline(0, color='k', linestyle='--')
        ax.axhline(0, color='k', linestyle='--')
        if is_unstable:
            ax.axvspan(0, max(np.real(poles))+1, alpha=0.2, color='red', label='Kararsız Bölge')
        ax.set_title("Pole-Zero Map")
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)
        
    with tab3:
        w, mag, phase = signal.bode(system_scaled)
        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
        ax1.semilogx(w, mag)
        ax1.set_title("Bode Diyagramı")
        ax1.set_ylabel("Genlik (dB)")
        ax1.grid(True)
        ax2.semilogx(w, phase)
        ax2.set_ylabel("Faz (derece)")
        ax2.set_xlabel("Frekans (rad/s)")
        ax2.grid(True)
        st.pyplot(fig)