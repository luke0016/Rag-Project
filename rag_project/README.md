# Local RAG & NLP Analysis Assistant

Bu proje, Yerel Büyük Dil Modelleri (Local LLMs) ve RAG (Retrieval-Augmented Generation) mimarisini kullanarak PDF dokümanları üzerinden soru-cevap yapabilen bir asistan uygulamasıdır. Ayrıca TF-IDF ve N-Gram gibi klasik NLP yöntemleri ile metin analizi yapabilen modüller içerir.

## Proje Hakkında

Uygulama iki temel amaç için geliştirilmiştir:
1.  **RAG Tabanlı Soru-Cevap:** Kullanıcının yüklediği PDF dosyasını vektörel veritabanına (FAISS) işleyerek, Ollama üzerinden çalışan yerel bir LLM ile dokümana dayalı cevaplar üretir.
2.  **Prompt Mühendisliği Deneyleri:** Zero-Shot, One-Shot ve Few-Shot (Domain Separation tekniği ile) prompt stratejilerinin model üzerindeki etkisini test etmeye olanak tanır.

## Özellikler

* **Vektör Arama:** `sentence-transformers` (paraphrase-multilingual-MiniLM-L12-v2) ve FAISS kullanarak anlamsal arama yapar.
* **Halüsinasyon Önleme:** Few-Shot modunda, modelin bağlam dışı bilgi üretmesini engellemek için "Domain Separation" (Alan Ayrıştırma) tekniği uygulanmıştır.
* **Türkçe Doğal Dil İşleme:** `TurkishStemmer` kullanılarak kelime kökleri üzerinden eşleşme başarısı artırılmıştır.
* **Klasik NLP Analizi:** Metinlerin TF-IDF skorlarını ve N-Gram (Bigram/Trigram) yapılarını analiz eden harici modül.

## Gereksinimler

* Python 3.8 veya üzeri
* [Ollama](https://ollama.com/) uygulaması (Kurulu ve çalışır durumda olmalı)
* Projede kullanılan LLM modeli: `gemma3:4b`

## Kurulum

1.  Projeyi klonlayın veya indirin.
2.  Gerekli kütüphaneleri yükleyin:

```bash
pip install -r requirements.txt