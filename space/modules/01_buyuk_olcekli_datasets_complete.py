"""
BÜYÜK ÖLÇEKLİ DATASETS - İLERİ SEVİYE HUGGING FACE
=================================================
Network bağımsız versiyon - Sentetik ve lokal örneklerle

Bu modülde öğrenecekleriniz:
1. Streaming simülasyonu ve büyük veri prensipleri
2. Dataset sharding ve chunk'lama
3. Memory-efficient preprocessing
4. Batch processing optimizasyonu
5. Cache yönetimi
"""

from datasets import Dataset, DatasetDict, IterableDataset
from datasets import concatenate_datasets
import numpy as np
from typing import Iterator, Dict, List
import time
from functools import partial
import sys

print("="*60)
print("1. STREAMING DATASET SİMÜLASYONU")
print("="*60)

# Büyük bir dataset simülasyonu
def generate_large_dataset(num_samples=100000):
    """
    Büyük dataset simülasyonu - Generator pattern kullanarak
    Bu, gerçek streaming dataset'lerin çalışma prensibidir
    """
    def gen():
        for i in range(num_samples):
            yield {
                "id": i,
                "text": f"Bu {i}. örnek metindir. " * np.random.randint(10, 100),
                "label": np.random.randint(0, 5),
                "metadata": {
                    "source": f"source_{i % 10}",
                    "timestamp": i * 1000
                }
            }
    
    return gen

# Iterable Dataset oluştur (streaming gibi çalışır)
print("\n📚 Büyük Dataset (100K örnekli) - Generator Pattern")
print("Normal yükleme = Tüm veri RAM'de")
print("Streaming/Generator = Sadece işlenen kısım RAM'de\n")

streaming_dataset = Dataset.from_generator(
    generate_large_dataset(10000),
    cache_dir=None
)

print(f"Dataset boyutu: {len(streaming_dataset)} örnek")
print(f"Bellek kullanımı: Minimal (generator pattern)")

# İlk 3 örneği al
print("\nİlk 3 örnek:")
for i in range(3):
    example = streaming_dataset[i]
    print(f"\n{i+1}. Örnek:")
    print(f"  ID: {example['id']}")
    print(f"  Text uzunluğu: {len(example['text'])} karakter")
    print(f"  Label: {example['label']}")
    print(f"  İlk 80 karakter: {example['text'][:80]}...")


print("\n" + "="*60)
print("2. DATASET SHARDING VE PARALEL İŞLEME")
print("="*60)

print("\n🔀 Dataset Sharding - Distributed Training için")

# Dataset'i parçalara böl
num_shards = 4
dataset_size = len(streaming_dataset)
shard_size = dataset_size // num_shards

print(f"\nToplam dataset: {dataset_size} örnek")
print(f"Shard sayısı: {num_shards}")
print(f"Her shard: ~{shard_size} örnek")

for shard_id in range(num_shards):
    start_idx = shard_id * shard_size
    end_idx = start_idx + shard_size if shard_id < num_shards - 1 else dataset_size
    
    shard = streaming_dataset.select(range(start_idx, end_idx))
    
    print(f"\n  Shard {shard_id}:")
    print(f"    - İndeksler: {start_idx} - {end_idx}")
    print(f"    - Boyut: {len(shard)} örnek")
    print(f"    - İlk örnek ID: {shard[0]['id']}")
    print(f"    - Use case: GPU {shard_id} için")


print("\n" + "="*60)
print("3. BATCH PROCESSING - VERİMLİ PREPROCESSING")
print("="*60)

print("\n⚡ Batch vs Single Processing Karşılaştırması")

# Test dataset'i
test_dataset = streaming_dataset.select(range(1000))

# YÖNTEM 1: Tek tek işleme (YAVAŞ)
print("\n1️⃣ TEK TEK İŞLEME:")
start = time.time()

def process_single(example):
    """Her örneği tek tek işle"""
    example['text_length'] = len(example['text'])
    example['word_count'] = len(example['text'].split())
    example['label_squared'] = example['label'] ** 2
    return example

processed_single = test_dataset.map(
    process_single,
    desc="Single processing"
)
time_single = time.time() - start
print(f"   Süre: {time_single:.3f}s")
print(f"   İşlem hızı: {len(test_dataset)/time_single:.0f} örnek/saniye")

# YÖNTEM 2: Batch processing (HIZLI)
print("\n2️⃣ BATCH İŞLEME:")
start = time.time()

def process_batch(examples):
    """Batch'i bir arada işle - VECTORIZED!"""
    examples['text_length'] = [len(text) for text in examples['text']]
    examples['word_count'] = [len(text.split()) for text in examples['text']]
    examples['label_squared'] = [label ** 2 for label in examples['label']]
    return examples

processed_batch = test_dataset.map(
    process_batch,
    batched=True,
    batch_size=100,  # 100 örneği birlikte işle
    desc="Batch processing"
)
time_batch = time.time() - start
print(f"   Süre: {time_batch:.3f}s")
print(f"   İşlem hızı: {len(test_dataset)/time_batch:.0f} örnek/saniye")
print(f"\n   ⚡ HIZ ARTIŞI: {time_single/time_batch:.1f}x DAHA HIZLI!")

# Sonuçları kontrol et
print("\n✅ Sonuç kontrolü:")
print(f"   İlk örnek - text_length: {processed_batch[0]['text_length']}")
print(f"   İlk örnek - word_count: {processed_batch[0]['word_count']}")


print("\n" + "="*60)
print("4. MEMORY-EFFICIENT FILTERING")
print("="*60)

print("\n🔍 Büyük Dataset'te Filtreleme")

# Farklı filtre stratejileri
print("\n📊 Orijinal dataset:")
print(f"   Toplam: {len(streaming_dataset)} örnek")

# Filtre 1: Kısa metinleri çıkar
filtered_1 = streaming_dataset.filter(
    lambda x: len(x['text']) > 500,
    desc="Filtering short texts"
)
print(f"\n1️⃣ Uzun metinler (>500 char): {len(filtered_1)} örnek")

# Filtre 2: Belirli label'ları al
filtered_2 = streaming_dataset.filter(
    lambda x: x['label'] in [0, 1],
    desc="Filtering by label"
)
print(f"2️⃣ Label 0 veya 1: {len(filtered_2)} örnek")

# Filtre 3: Kompleks filtre - BATCH ile daha hızlı
def complex_filter(examples):
    """
    Batch filtering - çok daha hızlı!
    """
    return [
        len(text) > 300 and len(text) < 1000 and label < 3
        for text, label in zip(examples['text'], examples['label'])
    ]

start = time.time()
filtered_3 = streaming_dataset.filter(
    complex_filter,
    batched=True,
    batch_size=1000,
    desc="Complex batch filtering"
)
filter_time = time.time() - start
print(f"3️⃣ Kompleks filtre (300-1000 char, label<3): {len(filtered_3)} örnek")
print(f"   Filtreleme süresi: {filter_time:.3f}s")


print("\n" + "="*60)
print("5. CHUNK-BASED PROCESSING")
print("="*60)

print("\n📦 Chunk Tabanlı İşleme - Çok Büyük Datasets için")

def process_in_chunks(dataset, chunk_size=2000, num_chunks=5):
    """
    Dataset'i chunk'lar halinde işle
    Her chunk işlendikten sonra sonuçlar kaydedilir, bellek temizlenir
    """
    chunk_results = []
    total_size = len(dataset)
    
    print(f"\nToplam: {total_size} örnek")
    print(f"Chunk boyutu: {chunk_size}")
    print(f"İşlenecek chunk: {num_chunks}")
    
    for chunk_id in range(num_chunks):
        start_idx = chunk_id * chunk_size
        end_idx = min(start_idx + chunk_size, total_size)
        
        if start_idx >= total_size:
            break
            
        print(f"\n  Chunk {chunk_id + 1}/{num_chunks} işleniyor...")
        
        # Bir chunk al
        chunk = dataset.select(range(start_idx, end_idx))
        
        # İstatistikleri hesapla
        lengths = [len(ex['text']) for ex in chunk]
        labels = [ex['label'] for ex in chunk]
        
        chunk_results.append({
            'chunk_id': chunk_id,
            'size': len(chunk),
            'avg_length': np.mean(lengths),
            'max_length': np.max(lengths),
            'min_length': np.min(lengths),
            'label_dist': {i: labels.count(i) for i in range(5)}
        })
        
        # Chunk işlendi, bellek temizleniyor
        del chunk
        
    return chunk_results

# Dataset'i chunk'lar halinde işle
results = process_in_chunks(streaming_dataset, chunk_size=2000, num_chunks=5)

print("\n📊 Chunk İstatistikleri:")
for result in results:
    print(f"\n  Chunk {result['chunk_id']}:")
    print(f"    Boyut: {result['size']:,} örnek")
    print(f"    Ortalama uzunluk: {result['avg_length']:.0f} karakter")
    print(f"    Min/Max: {result['min_length']:.0f} / {result['max_length']:.0f}")
    print(f"    Label dağılımı: {result['label_dist']}")


print("\n" + "="*60)
print("6. DATASET BİRLEŞTİRME VE KARMAŞIK İŞLEMLER")
print("="*60)

print("\n🔄 Birden Fazla Dataset'i Birleştirme")

# Farklı kaynaklardan dataset'ler oluştur
def create_dataset(name, size, label_shift=0):
    def gen():
        for i in range(size):
            yield {
                "text": f"Dataset {name}: Örnek {i}. " * np.random.randint(5, 20),
                "label": (i % 3) + label_shift,
                "source": name
            }
    return Dataset.from_generator(gen)

dataset_a = create_dataset("A", 1000, label_shift=0)
dataset_b = create_dataset("B", 1500, label_shift=2)
dataset_c = create_dataset("C", 800, label_shift=4)

print(f"Dataset A: {len(dataset_a)} örnek")
print(f"Dataset B: {len(dataset_b)} örnek")
print(f"Dataset C: {len(dataset_c)} örnek")

# Datasets'leri birleştir
combined = concatenate_datasets([dataset_a, dataset_b, dataset_c])
print(f"\n✅ Birleştirilmiş: {len(combined)} örnek")

# Her kaynaktan örnek sayıları
sources = [ex['source'] for ex in combined.select(range(min(100, len(combined))))]
print("\nİlk 100 örnekte kaynak dağılımı:")
for source in ['A', 'B', 'C']:
    count = sources.count(source)
    print(f"  {source}: {count} örnek")


print("\n" + "="*60)
print("7. CACHE YÖNETİMİ VE OPTIMIZATION")
print("="*60)

print("\n💾 Cache Kullanımı - İşlem Hızlandırma")

# Ağır bir preprocessing işlemi simüle et
def heavy_preprocessing(examples):
    """
    Ağır işlem simülasyonu
    """
    time.sleep(0.0001)  # Yapay gecikme
    return {
        'processed_text': [text.lower()[:100] for text in examples['text']],
        'features': [[len(text), len(text.split())] for text in examples['text']]
    }

test_set = streaming_dataset.select(range(1000))

# İlk işleme - cache oluştur
print("\n1️⃣ İlk işleme (cache oluşturuluyor):")
start = time.time()
processed_1 = test_set.map(
    heavy_preprocessing,
    batched=True,
    batch_size=100,
    desc="Processing with cache"
)
first_time = time.time() - start
print(f"   Süre: {first_time:.3f}s")

# İkinci işleme - cache'den oku (aynı fonksiyon)
print("\n2️⃣ İkinci işleme (cache kullanılıyor):")
start = time.time()
processed_2 = test_set.map(
    heavy_preprocessing,
    batched=True,
    batch_size=100,
    desc="Using cache"
)
second_time = time.time() - start
print(f"   Süre: {second_time:.3f}s")

if first_time > second_time:
    speedup = first_time / second_time
    print(f"\n   ⚡ CACHE HIZ ARTIŞI: {speedup:.1f}x daha hızlı!")


print("\n" + "="*60)
print("8. MULTI-PROCESS PROCESSING")
print("="*60)

print("\n🚀 Paralel İşleme - Tüm CPU Çekirdeklerini Kullan")

import multiprocessing
num_cores = multiprocessing.cpu_count()

print(f"\nSistem CPU çekirdek sayısı: {num_cores}")

# CPU-intensive işlem
def cpu_intensive_processing(examples):
    """
    CPU-yoğun işlem simülasyonu
    """
    results = []
    for text in examples['text']:
        # Basit ama CPU kullanan işlem
        result = sum(ord(c) for c in text[:1000])
        results.append(result)
    return {'computed_hash': results}

test_parallel = streaming_dataset.select(range(5000))

# Tek işlem
print("\n1️⃣ Tek işlem (num_proc=1):")
start = time.time()
processed_single_proc = test_parallel.map(
    cpu_intensive_processing,
    batched=True,
    batch_size=100,
    num_proc=1,
    desc="Single process"
)
time_single_proc = time.time() - start
print(f"   Süre: {time_single_proc:.3f}s")

# Çoklu işlem (mümkünse)
if num_cores > 1:
    num_proc = min(4, num_cores)
    print(f"\n2️⃣ Çoklu işlem (num_proc={num_proc}):")
    start = time.time()
    processed_multi_proc = test_parallel.map(
        cpu_intensive_processing,
        batched=True,
        batch_size=100,
        num_proc=num_proc,
        desc="Multi process"
    )
    time_multi_proc = time.time() - start
    print(f"   Süre: {time_multi_proc:.3f}s")
    
    if time_multi_proc < time_single_proc:
        speedup = time_single_proc / time_multi_proc
        print(f"\n   ⚡ PARALEL HIZ ARTIŞI: {speedup:.1f}x daha hızlı!")


print("\n" + "="*60)
print("9. DATASET İSTATİSTİKLERİ - BÜYÜK VERİDE")
print("="*60)

print("\n📊 Comprehensive Dataset Analysis")

def compute_comprehensive_stats(dataset, sample_size=None):
    """
    Dataset için detaylı istatistikler
    """
    if sample_size and len(dataset) > sample_size:
        print(f"   Dataset çok büyük, {sample_size} örnek üzerinden analiz...")
        dataset = dataset.select(range(sample_size))
    
    # Text uzunlukları
    lengths = [len(ex['text']) for ex in dataset]
    word_counts = [len(ex['text'].split()) for ex in dataset]
    labels = [ex['label'] for ex in dataset]
    
    return {
        'num_examples': len(dataset),
        'text_length': {
            'mean': np.mean(lengths),
            'median': np.median(lengths),
            'std': np.std(lengths),
            'min': np.min(lengths),
            'max': np.max(lengths),
            'percentile_25': np.percentile(lengths, 25),
            'percentile_75': np.percentile(lengths, 75),
        },
        'word_count': {
            'mean': np.mean(word_counts),
            'median': np.median(word_counts),
        },
        'label_distribution': {
            label: labels.count(label) 
            for label in set(labels)
        }
    }

stats = compute_comprehensive_stats(streaming_dataset, sample_size=5000)

print("\n📈 Dataset İstatistikleri (5000 örnek üzerinden):")
print(f"\n  Toplam örnek: {stats['num_examples']:,}")

print("\n  📝 Text Uzunluğu:")
for key, value in stats['text_length'].items():
    print(f"    {key}: {value:.1f} karakter")

print("\n  📚 Kelime Sayısı:")
for key, value in stats['word_count'].items():
    print(f"    {key}: {value:.1f} kelime")

print("\n  🏷️  Label Dağılımı:")
total = sum(stats['label_distribution'].values())
for label, count in sorted(stats['label_distribution'].items()):
    pct = (count / total) * 100
    print(f"    Label {label}: {count:,} ({pct:.1f}%)")


print("\n" + "="*60)
print("10. ADVANCED PATTERNS VE BEST PRACTICES")
print("="*60)

print("\n🎯 Memory-Efficient Data Pipeline")

class DataPipeline:
    """
    Production-ready data pipeline
    """
    def __init__(self, dataset, batch_size=32):
        self.dataset = dataset
        self.batch_size = batch_size
        self.processed = None
        
    def preprocess(self, keep_columns=None):
        """Step 1: Preprocessing"""
        def process(examples):
            return {
                'text_clean': [text.lower().strip() for text in examples['text']],
                'length': [len(text) for text in examples['text']]
            }
        
        self.processed = self.dataset.map(
            process,
            batched=True,
            batch_size=self.batch_size,
            remove_columns=['metadata'] if keep_columns is None else None
        )
        return self
    
    def filter_valid(self, min_length=100):
        """Step 2: Filtering"""
        self.processed = self.processed.filter(
            lambda x: x['length'] >= min_length,
            batched=False
        )
        return self
    
    def get_stats(self):
        """Step 3: Get statistics"""
        lengths = [ex['length'] for ex in self.processed.select(range(min(1000, len(self.processed))))]
        return {
            'count': len(self.processed),
            'avg_length': np.mean(lengths),
            'median_length': np.median(lengths)
        }

# Pipeline kullanımı
print("\n🔧 Pipeline Örneği:")
pipeline = DataPipeline(streaming_dataset.select(range(5000)), batch_size=100)

print("\n  Step 1: Preprocessing...")
pipeline.preprocess()

print("  Step 2: Filtering (min_length=400)...")
pipeline.filter_valid(min_length=400)

print("  Step 3: İstatistikler...")
stats = pipeline.get_stats()

print(f"\n  ✅ Sonuçlar:")
print(f"    Kalan örnek: {stats['count']:,}")
print(f"    Ortalama uzunluk: {stats['avg_length']:.0f}")
print(f"    Median uzunluk: {stats['median_length']:.0f}")


print("\n" + "="*60)
print("📚 ÖNEMLİ NOTLAR VE BEST PRACTICES")
print("="*60)

print("""
✅ STREAMING / GENERATOR PATTERN:
   - Dataset > 10GB → Streaming kullan
   - Generator pattern ile memory efficient
   - İterasyon sırasında veri üretilir
   - Disk I/O'yu minimize et

✅ BATCH PROCESSING:
   - DAIMA batched=True kullan!
   - Batch size: 32-1000 arası optimal
   - List comprehension kullan (hızlı)
   - Vectorization mümkünse tercih et

✅ MULTI-PROCESSING:
   - CPU-bound işlemler için num_proc kullan
   - num_proc = min(8, cpu_count) genelde optimal
   - I/O-bound işlemlerde fayda sağlamaz
   - Batch size ile beraber ayarla

✅ MEMORY YÖNETİMİ:
   - Gereksiz kolonları erken remove_columns ile kaldır
   - Chunk-based processing büyük veri için
   - Cache stratejisi belirle (load_from_disk/save_to_disk)
   - Generator pattern kullan

✅ FILTERING:
   - Filtreyi erken uygula (veri pipeline'ın başında)
   - Batch filtering daha hızlı
   - Kompleks filtreler için lambda yerine fonksiyon
   - Filter chain'i yerine tek complex filter

✅ PERFORMANCE İPUÇLARI:
   - map() > iterate (her zaman)
   - batched=True > batched=False (10x-100x hızlı)
   - num_proc kullan ama oversubscribe etme
   - Cache akıllıca kullan
   - Arrow format (.arrow) kullan, pickle yerine

✅ PRODUCTION PATTERNS:
   - Pipeline pattern kullan (clean code)
   - Error handling ekle
   - Progress bars kullan (desc parameter)
   - Logging ekle
   - Validation adımları ekle
   - Reproducibility için seed kullan

✅ BENCHMARK VE PROFILE:
   - time.time() ile zamanla
   - memory_profiler kullan
   - Farklı batch size'ları test et
   - Farklı num_proc değerleri test et
   - Optimal değerleri belirle
""")

print("\n" + "="*60)
print("✅ BÖLÜM 1 TAMAMLANDI!")
print("="*60)
print(f"""
Bu bölümde öğrendikleriniz:
✓ Streaming/Generator pattern ile büyük veri
✓ Memory-efficient preprocessing
✓ Batch processing {time_single/time_batch:.1f}x hız artışı
✓ Dataset sharding ve parallelization
✓ Cache yönetimi
✓ Chunk-based processing
✓ Multi-process processing
✓ Comprehensive statistics
✓ Production-ready pipeline pattern

📊 PERFORMANS KAZANIMLARI:
   - Batch processing: {time_single/time_batch:.1f}x hızlandırma
   - Multi-processing: {num_cores}x CPU çekirdeği
   - Memory: Generator pattern ile minimal kullanım

📚 SONRAKI BÖLÜM: Domain-Specific Datasets
   - Bilimsel makaleler (arXiv, PubMed)
   - Kod datasets (The Stack)
   - Finansal veri
   - Tıbbi datasets
   - Özel domain adaptasyonu
""")

print("\n🚀 Harika! İlk bölümü tamamladık!")
print("Sonraki bölüme geçelim mi? (Evet yazın)")
