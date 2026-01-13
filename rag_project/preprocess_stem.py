import string
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from TurkishStemmer import TurkishStemmer

try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')

def metni_temizle_stem(metin):
    """
    YÖNTEM: STEMMING (Gövdeleme)
    Hız: Çok Hızlı
    Sonuç: Kelime köküne iner ama bazen anlam bozulabilir (Teslim -> Tesl)
    """
    metin = metin.lower()
    kelimeler = word_tokenize(metin)
    
    tr_stop_words = set(stopwords.words('turkish'))
    
    temiz_kelimeler = [
        w for w in kelimeler 
        if w not in string.punctuation and w not in tr_stop_words
    ]
            
    stemmer = TurkishStemmer()
    sonuc = [stemmer.stem(w) for w in temiz_kelimeler]
    
    return sonuc