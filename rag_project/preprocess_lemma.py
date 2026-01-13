import string
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import zeyrek

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')

analyzer = zeyrek.MorphAnalyzer()

def metni_temizle_lemma(metin):
    """
    YÖNTEM: LEMMATIZATION (Kök Bulma)
    Hız: Yavaş (Dilbilgisi analizi yapar)
    Sonuç: Gerçek sözlük kökünü bulur (Teslimat -> Teslimat)
    """
    metin = metin.lower()
    kelimeler = word_tokenize(metin)
    
    tr_stop_words = set(stopwords.words('turkish'))
    
    temiz_kelimeler = [
        w for w in kelimeler 
        if w not in string.punctuation and w not in tr_stop_words
    ]
            
    sonuc = []
    for kelime in temiz_kelimeler:
        try:
            analizler = analyzer.analyze(kelime)
            if analizler:
                kok = analizler[0][0].lemma 
                sonuc.append(kok)
            else:
                sonuc.append(kelime)
        except:
            sonuc.append(kelime)
            
    return sonuc

    