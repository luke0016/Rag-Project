from nltk.util import ngrams
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.util import ngrams
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

def ngram_olustur(kelime_listesi, n=2): 
    try:
        gramlar = list(ngrams(kelime_listesi, n)) 
        return gramlar
    except Exception as e:
        return [f"Hata: {e}"]


def tfidf_ile_arama(sorgu, dokumanlar):
    
    tum_metinler = dokumanlar + [sorgu]
    
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(tum_metinler)
    
    sorgu_vektoru = tfidf_matrix[-1]
    dokuman_vektorleri = tfidf_matrix[:-1]
    
    benzerlikler = cosine_similarity(sorgu_vektoru, dokuman_vektorleri)
    
    sonuc_listesi = []
    for i, skor in enumerate(benzerlikler[0]):
        sonuc_listesi.append({
            "Doküman Index": i,
            "Metin": dokumanlar[i],
            "Benzerlik Skoru": f"{skor:.4f}" 
        })
        
    return pd.DataFrame(sonuc_listesi).sort_values(by="Benzerlik Skoru", ascending=False)

if __name__ == "__main__":
    print("\n" + "="*40)
    print("--- 1. BÖLÜM: KLASİK NLP TESTLERİ BAŞLIYOR ---")
    print("="*40 + "\n")
    
    test_dokumanlar = [
        "Yapay zeka geleceği şekillendiriyor.",
        "Derin öğrenme modelleri veri ile beslenir.",
        "RAG mimarisi halüsinasyonu önler."
    ]
    test_sorgu = "Derin öğrenme nedir?"
    
    print(f"SORGU: {test_sorgu}")
    print("-" * 30)
    
    print(">> N-Gram (Bigram) Sonuçları:")
    kelimeler = test_sorgu.split()
    print(ngram_olustur(kelimeler, n=2))
    
    print("\n" + "-" * 30)
    
    print(">> TF-IDF Arama Sonuçları:")
    sonuc = tfidf_ile_arama(test_sorgu, test_dokumanlar)
    print(sonuc)
    print("\n--- TEST BİTTİ ---")