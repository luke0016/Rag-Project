import os
import ollama
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from pypdf import PdfReader 

# --- SENİN VAR OLAN DOSYANDAN ÇEKİYORUZ ---
# preprocess_stem.py dosyanın aynı klasörde olduğundan emin ol!
try:
    from preprocess_stem import metni_temizle_stem
    print(">> BAŞARILI: 'preprocess_stem.py' bulundu ve entegre edildi.")
except ImportError:
    print("UYARI: 'preprocess_stem.py' bulunamadı! Lütfen dosya adını kontrol et.")
    # Dosya yoksa kod patlamasın diye basit bir yedek fonksiyon:
    metni_temizle_stem = lambda x: x.lower()

class RAGAsistan:
    def __init__(self, model_adi):
        self.llm_model = model_adi
        print(f"--- SİSTEM BAŞLATILIYOR ({model_adi}) ---")
        
        # 1. Embedding Modeli
        print("1. Embedding Modeli Yükleniyor... (Multilingual MiniLM)")
        self.embed_model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
        
        # 2. FAISS (Vektör Veritabanı)
        self.dimension = 384
        self.index = faiss.IndexFlatL2(self.dimension)
        self.dokumanlar = [] 

    def pdf_yukle(self, pdf_yolu):
        """PDF dosyasını okur, SENİN FONKSİYONUNLA temizler ve ekler."""
        if not os.path.exists(pdf_yolu):
            print(f"HATA: '{pdf_yolu}' dosyası bulunamadı!")
            return False

        print(f"2. PDF Okunuyor: {pdf_yolu}")
        
        try:
            reader = PdfReader(pdf_yolu)
            ham_metin = ""
            for sayfa in reader.pages:
                text = sayfa.extract_text()
                if text:
                    ham_metin += text + "\n"
        except Exception as e:
            print(f"PDF okuma hatası: {e}")
            return False

        # Chunking (Parçalama)
        chunks = ham_metin.split('\n\n') 
        if len(chunks) < 2: 
             chunks = [ham_metin[i:i+500] for i in range(0, len(ham_metin), 500)]

        print(f"   -> Toplam {len(chunks)} parça çıkarıldı. İşleniyor...")

        eklenen_sayisi = 0
        for chunk in chunks:
            chunk = chunk.strip()
            if len(chunk) < 30: continue 

            # Burada preprocess_stem.py dosyamızdan Stemming uyguluyoruz.
            temiz_metin_listesi = metni_temizle_stem(chunk)

            if isinstance(temiz_metin_listesi, list):
                temiz_metin_string = " ".join(temiz_metin_listesi)
            else:
                temiz_metin_string = temiz_metin_listesi
            
            # Temizlenmiş halini vektöre çevir
            vector = self.embed_model.encode(temiz_metin_string)
            
            self.index.add(np.array([vector], dtype='float32'))
            self.dokumanlar.append(chunk) # Orijinalini sakla (Cevap için)
            eklenen_sayisi += 1
            
        print(f"   -> {eklenen_sayisi} parça işlendi ve veritabanına eklendi.\n")
        return True

    def retrieve(self, soru, k=3):
        """Soruyu da senin fonksiyonunla temizleyip arar."""
        
        # Soruyu temizle (Eşleşme artsın diye)
        temiz_soru_listesi = metni_temizle_stem(soru)
        
        if isinstance(temiz_soru_listesi, list):
            temiz_soru_string = " ".join(temiz_soru_listesi)
        else:
            temiz_soru_string = temiz_soru_listesi
            
        soru_vektor = self.embed_model.encode(temiz_soru_string)
        soru_vektor = np.array([soru_vektor], dtype='float32')
        
        distances, indices = self.index.search(soru_vektor, k)
        
        bulunanlar = [self.dokumanlar[i] for i in indices[0] if i < len(self.dokumanlar)]
        return bulunanlar

    def cevap_uret(self, soru, baglam, prompt_tipi):
        # SİSTEM MESAJI (Koruma Kalkanı Ekledik)
        system_msg = """
        Sen profesyonel bir akademik asistansın.
        Görevin: SADECE aşağıda verilen [GERÇEK_VERİ] etiketli metni kullanarak soruyu cevaplamaktır.
        
        KURALLAR:
        1. Asla [ÖRNEKLER] kısmındaki bilgileri cevaba taşıma. O sadece formatı göstermek içindir.
        2. Kendi bilgini katma. Cevap metinde yoksa "Bu bilgi dokümanda yer almıyor" de.
        3. Asla halüsinasyon görme, metne sadık kal.
        """
        
        # 1. ZERO-SHOT (En Güvenli Liman)
        if prompt_tipi == "1":
            prompt = f"""
            [GERÇEK_VERİ]
            {baglam}
            [/GERÇEK_VERİ]
            
            Soru: {soru}
            Cevap:"""

        # 2. ONE-SHOT (Format: Kısa ve Öz)
        elif prompt_tipi == "2":
            prompt = f"""
            [ÖRNEKLER]
            Soru: Çorba ne kadar kaynatılmalı?
            Cevap: Metne göre çorba kısık ateşte 20 dakika kaynatılmalıdır.
            [/ÖRNEKLER]
            
            [GERÇEK_VERİ]
            {baglam}
            [/GERÇEK_VERİ]
            
            Soru: {soru}
            Cevap:"""

        # 3. FEW-SHOT (Konu Karışmasın Diye Alakasız Örnekler)
        elif prompt_tipi == "3":
            prompt = f"""
            [ÖRNEKLER]
            Soru: Malzemeler nelerdir?
            Cevap: Dokümana göre gerekli malzemeler; un, tuz, su ve mayadır.
            
            Soru: Hamur mayalanmazsa ne yapılır?
            Cevap: Metinde belirtildiği üzere, ortam sıcaklığı artırılmalı ve 10 dakika daha beklenmelidir.
            
            Soru: Fırın kaç derece olmalı?
            Cevap: Belgede önerilen sıcaklık 180 derecedir.
            [/ÖRNEKLER]
            
            [GERÇEK_VERİ]
            {baglam}
            [/GERÇEK_VERİ]
            
            Soru: {soru}
            Cevap:"""
        
        else:
            prompt = f"Bağlam: {baglam}\nSoru: {soru}\nCevap:"

        # OLLAMA İSTEĞİ
        try:
            # Temperature'ı 0.1 veya 0.2 yaparsan model robotlaşır ama hata yapmaz.
            response = ollama.chat(model=self.llm_model, messages=[
                {'role': 'system', 'content': system_msg},
                {'role': 'user', 'content': prompt},
            ],
            options={
                'temperature': 0.2, # Halüsinasyonu en aza indirmek için iyice kıstım.
                'num_predict': 300, 
            })
            return response['message']['content']
        except Exception as e:
            return f"Ollama Hatası: {str(e)}"

def main():
    os.system('cls' if os.name == 'nt' else 'clear')
    MODEL_ADI = 'gemma3:4b' # Model adın doğru mu kontrol et!
    bot = RAGAsistan(MODEL_ADI)
    
    while True:
        # Tırnakları ve boşlukları temizleyen düzeltilmiş input
        pdf_path = input("PDF dosyasını terminale sürükleyin: ").replace("'", "").replace('"', "").strip()
        if bot.pdf_yukle(pdf_path): break
        print("Hata, tekrar dene.")

    while True:
        soru = input("\nSORU (Çıkış: q): ")
        if soru.lower() == 'q': break
            
        ilgili_belgeler = bot.retrieve(soru)
        baglam = "\n".join(ilgili_belgeler)
        
        if not baglam:
            print(">> Bilgi bulunamadı.")
            continue
            
        print(f"\n[SİSTEM] {len(baglam)} karakter bağlam bulundu.")
        secim = input("1.Zero | 2.One | 3.Few : ")
        print(f"\nCEVAP:\n{bot.cevap_uret(soru, baglam, secim)}")

if __name__ == "__main__":
    main()