"""
İLERİ TEKNİKLER - HUGGING FACE DATASETS
========================================

Bu modülde öğrenecekleriniz:
1. Custom Data Collators
2. Advanced Feature Extraction & Transformation
3. Dataset Preprocessing Pipelines
4. Data Augmentation Strategies
5. Advanced Filtering & Sampling
6. Dynamic Batching
7. Feature Engineering
"""

from datasets import Dataset, DatasetDict
import numpy as np
from typing import Dict, List, Any, Callable
import time
from collections import defaultdict
import random

print("="*70)
print("🚀 İLERİ TEKNİKLER - ADVANCED HUGGING FACE DATASETS")
print("="*70)


print("\n" + "="*70)
print("1. CUSTOM DATA COLLATORS")
print("="*70)

print("\n📦 Data Collator Nedir?")
print("""
Data Collator: Batch'teki örnekleri işleyip model input'una çevirir
- Padding ekler
- Tensor'lara çevirir
- Batch oluşturur
- Dynamic behavior
""")

# Örnek dataset
def create_sample_dataset(num_samples=100):
    def gen():
        for i in range(num_samples):
            yield {
                'text': f"Sample text {i} " * np.random.randint(5, 20),
                'label': np.random.randint(0, 3),
                'length': np.random.randint(10, 100),
                'metadata': {'id': i, 'score': np.random.random()}
            }
    return Dataset.from_generator(gen)

dataset = create_sample_dataset(200)
print(f"\n✅ Dataset: {len(dataset)} örnek")
print(f"Örnek: {dataset[0]}")


print("\n1️⃣ Basit Collator - Text + Label:")

class SimpleCollator:
    """
    En basit collator - sadece text ve label'ı işler
    """
    def __init__(self, max_length=50):
        self.max_length = max_length
    
    def __call__(self, batch: List[Dict]) -> Dict[str, List]:
        """
        Batch'i işle
        """
        # Text'leri al ve truncate et
        texts = []
        for example in batch:
            text = example['text']
            words = text.split()[:self.max_length]
            texts.append(' '.join(words))
        
        # Label'ları al
        labels = [example['label'] for example in batch]
        
        # Length'leri hesapla
        lengths = [len(text.split()) for text in texts]
        
        return {
            'texts': texts,
            'labels': labels,
            'lengths': lengths
        }

# Test
simple_collator = SimpleCollator(max_length=30)
batch = [dataset[i] for i in range(4)]

collated = simple_collator(batch)
print(f"\n✅ Collated batch:")
print(f"  Texts: {len(collated['texts'])} samples")
print(f"  Labels: {collated['labels']}")
print(f"  Lengths: {collated['lengths']}")
print(f"\n  İlk text: {collated['texts'][0][:80]}...")


print("\n2️⃣ Padding Collator - Dynamic Padding:")

class PaddingCollator:
    """
    Dynamic padding - batch içindeki max uzunluğa göre padding
    """
    def __init__(self, pad_token='[PAD]', max_length=None):
        self.pad_token = pad_token
        self.max_length = max_length
    
    def __call__(self, batch: List[Dict]) -> Dict[str, Any]:
        # Tokenize (basit - space split)
        tokenized = []
        for example in batch:
            tokens = example['text'].split()
            if self.max_length:
                tokens = tokens[:self.max_length]
            tokenized.append(tokens)
        
        # Batch içindeki max length'i bul
        max_len = max(len(tokens) for tokens in tokenized)
        
        # Padding ekle
        padded = []
        attention_masks = []
        
        for tokens in tokenized:
            # Padding
            padding_length = max_len - len(tokens)
            padded_tokens = tokens + [self.pad_token] * padding_length
            
            # Attention mask (1 = real token, 0 = padding)
            mask = [1] * len(tokens) + [0] * padding_length
            
            padded.append(padded_tokens)
            attention_masks.append(mask)
        
        labels = [ex['label'] for ex in batch]
        
        return {
            'input_tokens': padded,
            'attention_mask': attention_masks,
            'labels': labels,
            'original_lengths': [len(tokens) for tokens in tokenized]
        }

# Test
padding_collator = PaddingCollator(max_length=20)
batch = [dataset[i] for i in range(4)]

padded_batch = padding_collator(batch)
print(f"\n✅ Padded batch:")
print(f"  Batch size: {len(padded_batch['input_tokens'])}")
print(f"  Max length: {len(padded_batch['input_tokens'][0])}")
print(f"  Original lengths: {padded_batch['original_lengths']}")
print(f"\n  İlk örnek tokens: {padded_batch['input_tokens'][0][:15]}")
print(f"  İlk örnek mask: {padded_batch['attention_mask'][0][:15]}")


print("\n3️⃣ Advanced Collator - Multiple Features:")

class AdvancedCollator:
    """
    Çoklu feature'ları handle eden advanced collator
    """
    def __init__(self, 
                 pad_token='[PAD]',
                 max_length=50,
                 include_metadata=True,
                 normalize_scores=True):
        self.pad_token = pad_token
        self.max_length = max_length
        self.include_metadata = include_metadata
        self.normalize_scores = normalize_scores
    
    def tokenize_and_pad(self, texts):
        """Tokenize ve pad"""
        tokenized = [text.split()[:self.max_length] for text in texts]
        max_len = max(len(tokens) for tokens in tokenized)
        
        padded = []
        masks = []
        for tokens in tokenized:
            pad_len = max_len - len(tokens)
            padded.append(tokens + [self.pad_token] * pad_len)
            masks.append([1] * len(tokens) + [0] * pad_len)
        
        return padded, masks
    
    def __call__(self, batch: List[Dict]) -> Dict[str, Any]:
        texts = [ex['text'] for ex in batch]
        labels = [ex['label'] for ex in batch]
        lengths = [ex['length'] for ex in batch]
        
        # Tokenize and pad
        padded_tokens, attention_masks = self.tokenize_and_pad(texts)
        
        result = {
            'input_tokens': padded_tokens,
            'attention_mask': attention_masks,
            'labels': labels,
            'lengths': lengths
        }
        
        # Metadata ekle
        if self.include_metadata:
            ids = [ex['metadata']['id'] for ex in batch]
            scores = [ex['metadata']['score'] for ex in batch]
            
            if self.normalize_scores:
                # Min-max normalization
                min_score = min(scores)
                max_score = max(scores)
                if max_score > min_score:
                    scores = [(s - min_score) / (max_score - min_score) 
                             for s in scores]
            
            result['ids'] = ids
            result['scores'] = scores
        
        # Batch statistics
        result['batch_stats'] = {
            'size': len(batch),
            'avg_length': np.mean(lengths),
            'max_length': max(lengths),
            'label_distribution': {
                label: labels.count(label) for label in set(labels)
            }
        }
        
        return result

# Test
advanced_collator = AdvancedCollator(
    max_length=25,
    include_metadata=True,
    normalize_scores=True
)

batch = [dataset[i] for i in range(8)]
advanced_batch = advanced_collator(batch)

print(f"\n✅ Advanced collated batch:")
print(f"  Input tokens shape: {len(advanced_batch['input_tokens'])} x {len(advanced_batch['input_tokens'][0])}")
print(f"  Labels: {advanced_batch['labels']}")
print(f"  Normalized scores: {[f'{s:.3f}' for s in advanced_batch['scores']]}")
print(f"  Batch stats: {advanced_batch['batch_stats']}")


print("\n" + "="*70)
print("2. ADVANCED FEATURE EXTRACTION & TRANSFORMATION")
print("="*70)

print("\n🔧 Feature Engineering Pipeline:")

class FeatureExtractor:
    """
    Comprehensive feature extraction
    """
    def __init__(self):
        self.features = []
    
    def extract_text_features(self, text: str) -> Dict[str, Any]:
        """Text'ten çeşitli feature'lar çıkar"""
        words = text.split()
        
        return {
            # Basic features
            'word_count': len(words),
            'char_count': len(text),
            'avg_word_length': np.mean([len(w) for w in words]) if words else 0,
            
            # Complexity features
            'unique_words': len(set(words)),
            'vocabulary_richness': len(set(words)) / len(words) if words else 0,
            
            # Statistical features
            'word_length_std': np.std([len(w) for w in words]) if words else 0,
            'max_word_length': max([len(w) for w in words]) if words else 0,
            
            # Pattern features
            'has_numbers': any(char.isdigit() for char in text),
            'uppercase_ratio': sum(1 for c in text if c.isupper()) / len(text) if text else 0,
            'punctuation_count': sum(1 for c in text if c in '.,!?;:')
        }
    
    def extract_all_features(self, example: Dict) -> Dict:
        """Tüm feature'ları çıkar"""
        text_features = self.extract_text_features(example['text'])
        
        # Mevcut feature'ları koru
        result = {**example}
        
        # Yeni feature'ları ekle
        for key, value in text_features.items():
            result[f'feat_{key}'] = value
        
        return result

# Test feature extraction
print("\n1️⃣ Basic Feature Extraction:")
extractor = FeatureExtractor()

sample_text = "This is a sample text for feature extraction! It has 123 numbers."
features = extractor.extract_text_features(sample_text)

print(f"  Text: {sample_text}")
print(f"\n  Extracted features:")
for key, value in features.items():
    print(f"    {key}: {value:.3f}" if isinstance(value, float) else f"    {key}: {value}")

# Dataset'e uygula
print("\n2️⃣ Applying to Dataset:")
featured_dataset = dataset.map(
    extractor.extract_all_features,
    desc="Extracting features"
)

print(f"\n✅ Featured dataset:")
print(f"  Original columns: {dataset.column_names}")
print(f"  New columns: {featured_dataset.column_names}")
print(f"  Total columns: {len(featured_dataset.column_names)}")

# Feature istatistikleri
print(f"\n📊 Feature Statistics:")
for col in ['feat_word_count', 'feat_vocabulary_richness', 'feat_punctuation_count']:
    values = [ex[col] for ex in featured_dataset.select(range(100))]
    print(f"  {col}:")
    print(f"    Mean: {np.mean(values):.2f}")
    print(f"    Std: {np.std(values):.2f}")
    print(f"    Min/Max: {np.min(values):.2f} / {np.max(values):.2f}")


print("\n3️⃣ Advanced Transformations:")

class AdvancedTransformer:
    """
    Complex transformations
    """
    def __init__(self):
        self.scaler_params = {}
    
    def fit_scaler(self, dataset, columns):
        """Scaling parameters'ı hesapla"""
        print("  Fitting scaler...")
        for col in columns:
            values = [ex[col] for ex in dataset]
            self.scaler_params[col] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values)
            }
    
    def normalize(self, example, columns, method='minmax'):
        """Feature normalization"""
        result = {**example}
        
        for col in columns:
            value = example[col]
            params = self.scaler_params.get(col, {})
            
            if method == 'minmax':
                # Min-max scaling [0, 1]
                min_val = params.get('min', 0)
                max_val = params.get('max', 1)
                if max_val > min_val:
                    normalized = (value - min_val) / (max_val - min_val)
                else:
                    normalized = 0
            elif method == 'zscore':
                # Z-score normalization
                mean = params.get('mean', 0)
                std = params.get('std', 1)
                if std > 0:
                    normalized = (value - mean) / std
                else:
                    normalized = 0
            else:
                normalized = value
            
            result[f'{col}_normalized'] = normalized
        
        return result
    
    def create_interaction_features(self, example):
        """Interaction features oluştur"""
        result = {**example}
        
        # Örnek: word_count * vocabulary_richness
        if 'feat_word_count' in example and 'feat_vocabulary_richness' in example:
            result['interaction_wc_vr'] = (
                example['feat_word_count'] * example['feat_vocabulary_richness']
            )
        
        # Örnek: char_count / word_count (avg word length)
        if 'feat_char_count' in example and 'feat_word_count' in example:
            if example['feat_word_count'] > 0:
                result['interaction_char_per_word'] = (
                    example['feat_char_count'] / example['feat_word_count']
                )
            else:
                result['interaction_char_per_word'] = 0
        
        return result

# Test transformations
transformer = AdvancedTransformer()

# Scaler fit et
numeric_features = ['feat_word_count', 'feat_char_count', 'feat_vocabulary_richness']
transformer.fit_scaler(featured_dataset, numeric_features)

print("\n  Scaler parameters:")
for col, params in transformer.scaler_params.items():
    print(f"    {col}: μ={params['mean']:.2f}, σ={params['std']:.2f}")

# Normalize et
print("\n  Normalizing features...")
normalized_dataset = featured_dataset.map(
    lambda x: transformer.normalize(x, numeric_features, method='minmax'),
    desc="Normalizing"
)

print(f"\n✅ Normalized dataset: {len(normalized_dataset)} examples")
print(f"  New columns added: {[c for c in normalized_dataset.column_names if 'normalized' in c]}")

# Örnek normalized values
print(f"\n  Sample normalized values:")
sample = normalized_dataset[0]
for col in numeric_features:
    print(f"    {col}: {sample[col]:.2f} → {sample[f'{col}_normalized']:.3f}")

# Interaction features
print("\n  Creating interaction features...")
interaction_dataset = normalized_dataset.map(
    transformer.create_interaction_features,
    desc="Creating interactions"
)

print(f"\n✅ Interaction features added:")
print(f"  interaction_wc_vr: {interaction_dataset[0]['interaction_wc_vr']:.3f}")
print(f"  interaction_char_per_word: {interaction_dataset[0]['interaction_char_per_word']:.3f}")


print("\n" + "="*70)
print("3. DATASET PREPROCESSING PIPELINES")
print("="*70)

print("\n🔄 End-to-End Pipeline:")

class DataPipeline:
    """
    Modular preprocessing pipeline
    """
    def __init__(self, name="pipeline"):
        self.name = name
        self.steps = []
        self.statistics = {}
    
    def add_step(self, name: str, func: Callable, **kwargs):
        """Pipeline'a step ekle"""
        self.steps.append({
            'name': name,
            'func': func,
            'kwargs': kwargs
        })
        return self
    
    def run(self, dataset: Dataset, verbose=True) -> Dataset:
        """Pipeline'ı çalıştır"""
        if verbose:
            print(f"\n🚀 Running pipeline: {self.name}")
            print(f"  Input: {len(dataset)} examples, {len(dataset.column_names)} columns")
        
        result = dataset
        
        for i, step in enumerate(self.steps):
            if verbose:
                print(f"\n  Step {i+1}/{len(self.steps)}: {step['name']}")
            
            start_time = time.time()
            
            # Step'i çalıştır
            result = step['func'](result, **step['kwargs'])
            
            elapsed = time.time() - start_time
            
            if verbose:
                print(f"    ✓ Completed in {elapsed:.3f}s")
                print(f"    Output: {len(result)} examples, {len(result.column_names)} columns")
            
            # İstatistikleri kaydet
            self.statistics[step['name']] = {
                'elapsed_time': elapsed,
                'output_size': len(result),
                'output_columns': len(result.column_names)
            }
        
        if verbose:
            print(f"\n✅ Pipeline completed!")
            print(f"   Total time: {sum(s['elapsed_time'] for s in self.statistics.values()):.3f}s")
        
        return result
    
    def get_statistics(self):
        """Pipeline istatistiklerini al"""
        return self.statistics


# Pipeline step'leri tanımla
def step_clean_text(dataset, min_length=10):
    """Text temizleme step"""
    def clean(example):
        text = example['text'].strip()
        text = ' '.join(text.split())  # Fazla boşlukları temizle
        example['text_clean'] = text
        return example
    
    return dataset.map(clean, desc="Cleaning text")

def step_filter_short(dataset, min_words=5):
    """Kısa metinleri filtrele"""
    return dataset.filter(
        lambda x: len(x['text'].split()) >= min_words,
        desc="Filtering short texts"
    )

def step_extract_features(dataset):
    """Feature extraction"""
    extractor = FeatureExtractor()
    return dataset.map(
        extractor.extract_all_features,
        desc="Extracting features"
    )

def step_normalize_features(dataset, columns):
    """Feature normalization"""
    transformer = AdvancedTransformer()
    transformer.fit_scaler(dataset, columns)
    
    return dataset.map(
        lambda x: transformer.normalize(x, columns, method='minmax'),
        desc="Normalizing features"
    )

# Pipeline oluştur ve çalıştır
print("\n1️⃣ Creating Pipeline:")
pipeline = DataPipeline(name="Text Processing Pipeline")

pipeline.add_step("clean_text", step_clean_text, min_length=10)
pipeline.add_step("filter_short", step_filter_short, min_words=5)
pipeline.add_step("extract_features", step_extract_features)
pipeline.add_step("normalize_features", step_normalize_features, 
                 columns=['feat_word_count', 'feat_char_count'])

# Yeni bir dataset oluştur
raw_dataset = create_sample_dataset(500)

# Pipeline'ı çalıştır
processed_dataset = pipeline.run(raw_dataset, verbose=True)

# Sonuçları göster
print(f"\n📊 Pipeline Results:")
print(f"  Input examples: {len(raw_dataset)}")
print(f"  Output examples: {len(processed_dataset)}")
print(f"  Columns added: {len(processed_dataset.column_names) - len(raw_dataset.column_names)}")

# İstatistikler
print(f"\n📈 Step Statistics:")
for step_name, stats in pipeline.get_statistics().items():
    print(f"  {step_name}:")
    print(f"    Time: {stats['elapsed_time']:.3f}s")
    print(f"    Output size: {stats['output_size']}")


print("\n2️⃣ Reusable Pipeline Template:")

class PipelineTemplate:
    """
    Re-usable pipeline templates
    """
    @staticmethod
    def basic_nlp_pipeline():
        """Basic NLP preprocessing"""
        pipeline = DataPipeline("Basic NLP")
        pipeline.add_step("clean", step_clean_text)
        pipeline.add_step("filter", step_filter_short, min_words=3)
        return pipeline
    
    @staticmethod
    def feature_engineering_pipeline():
        """Feature engineering pipeline"""
        pipeline = DataPipeline("Feature Engineering")
        pipeline.add_step("clean", step_clean_text)
        pipeline.add_step("features", step_extract_features)
        pipeline.add_step("normalize", step_normalize_features,
                         columns=['feat_word_count', 'feat_char_count', 
                                 'feat_vocabulary_richness'])
        return pipeline
    
    @staticmethod
    def full_pipeline():
        """Complete preprocessing pipeline"""
        pipeline = DataPipeline("Full Pipeline")
        pipeline.add_step("clean", step_clean_text, min_length=10)
        pipeline.add_step("filter", step_filter_short, min_words=5)
        pipeline.add_step("features", step_extract_features)
        pipeline.add_step("normalize", step_normalize_features,
                         columns=['feat_word_count', 'feat_char_count'])
        return pipeline

# Template kullanımı
print("\n  Using pipeline template:")
template_pipeline = PipelineTemplate.feature_engineering_pipeline()
print(f"    Pipeline: {template_pipeline.name}")
print(f"    Steps: {[s['name'] for s in template_pipeline.steps]}")


print("\n" + "="*70)
print("4. DATA AUGMENTATION STRATEGIES")
print("="*70)

print("\n🎲 Data Augmentation Teknikleri:")

class DataAugmenter:
    """
    Data augmentation methods
    """
    def __init__(self, augmentation_prob=0.3):
        self.augmentation_prob = augmentation_prob
    
    def random_word_deletion(self, text: str, p=0.1) -> str:
        """Random kelime silme"""
        words = text.split()
        if len(words) <= 2:
            return text
        
        new_words = [w for w in words if random.random() > p]
        
        # En az 1 kelime kalsın
        if len(new_words) == 0:
            new_words = [random.choice(words)]
        
        return ' '.join(new_words)
    
    def random_word_swap(self, text: str, n=1) -> str:
        """Random kelime yer değiştirme"""
        words = text.split()
        if len(words) < 2:
            return text
        
        for _ in range(n):
            idx1, idx2 = random.sample(range(len(words)), 2)
            words[idx1], words[idx2] = words[idx2], words[idx1]
        
        return ' '.join(words)
    
    def synonym_replacement(self, text: str, p=0.1) -> str:
        """
        Synonym replacement (basitleştirilmiş)
        Gerçek uygulamada WordNet veya embedding kullanılır
        """
        synonyms = {
            'good': ['great', 'excellent', 'nice'],
            'bad': ['poor', 'terrible', 'awful'],
            'big': ['large', 'huge', 'enormous'],
            'small': ['tiny', 'little', 'mini']
        }
        
        words = text.split()
        new_words = []
        
        for word in words:
            if word.lower() in synonyms and random.random() < p:
                new_words.append(random.choice(synonyms[word.lower()]))
            else:
                new_words.append(word)
        
        return ' '.join(new_words)
    
    def augment_example(self, example: Dict) -> Dict:
        """Tek bir örneği augment et"""
        if random.random() > self.augmentation_prob:
            return example
        
        text = example['text']
        
        # Random augmentation seç
        aug_method = random.choice([
            self.random_word_deletion,
            self.random_word_swap,
            self.synonym_replacement
        ])
        
        augmented_text = aug_method(text)
        
        return {
            **example,
            'text_augmented': augmented_text,
            'is_augmented': True
        }
    
    def augment_dataset(self, dataset: Dataset, num_augmentations=1) -> Dataset:
        """Dataset'i augment et"""
        augmented_examples = []
        
        for example in dataset:
            # Original örneği ekle
            augmented_examples.append({
                **example,
                'is_augmented': False,
                'text_augmented': example['text']
            })
            
            # Augmented versiyonları ekle
            for _ in range(num_augmentations):
                aug_example = self.augment_example(example)
                augmented_examples.append(aug_example)
        
        # Dict of lists'e çevir
        dict_data = defaultdict(list)
        for example in augmented_examples:
            for key, value in example.items():
                dict_data[key].append(value)
        
        return Dataset.from_dict(dict(dict_data))


print("\n1️⃣ Augmentation Examples:")
augmenter = DataAugmenter(augmentation_prob=1.0)  # Her zaman augment et

test_texts = [
    "This is a good example of text augmentation",
    "The big dog ran fast in the park",
    "Data augmentation is important for ML"
]

for i, text in enumerate(test_texts):
    print(f"\n  Original {i+1}: {text}")
    print(f"    Deletion: {augmenter.random_word_deletion(text, p=0.2)}")
    print(f"    Swap: {augmenter.random_word_swap(text, n=2)}")
    print(f"    Synonym: {augmenter.synonym_replacement(text, p=0.3)}")


print("\n2️⃣ Augmenting Dataset:")
small_dataset = create_sample_dataset(50)

print(f"  Original dataset: {len(small_dataset)} examples")

# Augment et (her örnek için 2 augmented versiyon)
augmented_dataset = augmenter.augment_dataset(small_dataset, num_augmentations=2)

print(f"  Augmented dataset: {len(augmented_dataset)} examples")
print(f"  Augmented ratio: {len(augmented_dataset) / len(small_dataset):.1f}x")

# Augmented örnekleri göster
print(f"\n  Sample augmentations:")
for i in range(3):
    original_idx = i * 3  # Original
    aug_idx = i * 3 + 1  # First augmentation
    
    orig = augmented_dataset[original_idx]
    aug = augmented_dataset[aug_idx]
    
    print(f"\n  Example {i+1}:")
    print(f"    Original: {orig['text'][:60]}...")
    print(f"    Augmented: {aug['text_augmented'][:60]}...")
    print(f"    Is augmented: {aug['is_augmented']}")


print("\n3️⃣ Smart Augmentation - Class Balancing:")

def smart_augment_for_balance(dataset, label_column='label', target_per_class=100):
    """
    Class'ları balance etmek için smart augmentation
    """
    augmenter = DataAugmenter(augmentation_prob=1.0)
    
    # Label distribution'ı hesapla
    labels = [ex[label_column] for ex in dataset]
    label_counts = {label: labels.count(label) for label in set(labels)}
    
    print(f"\n  Original distribution:")
    for label, count in sorted(label_counts.items()):
        print(f"    Label {label}: {count} examples")
    
    # Balanced dataset oluştur
    balanced_examples = []
    
    for label in set(labels):
        # Bu label'a ait örnekleri al
        label_examples = [ex for ex in dataset if ex[label_column] == label]
        current_count = len(label_examples)
        
        # Original örnekleri ekle
        for ex in label_examples:
            balanced_examples.append({
                **ex,
                'is_augmented': False,
                'text_augmented': ex['text']
            })
        
        # Eksik kısmı augmentation ile doldur
        if current_count < target_per_class:
            needed = target_per_class - current_count
            
            for i in range(needed):
                # Cycle through examples
                source_ex = label_examples[i % len(label_examples)]
                aug_ex = augmenter.augment_example(source_ex)
                balanced_examples.append(aug_ex)
    
    # Dataset'e çevir
    dict_data = defaultdict(list)
    for example in balanced_examples:
        for key, value in example.items():
            dict_data[key].append(value)
    
    return Dataset.from_dict(dict(dict_data))

# Test smart augmentation
print("\n  Applying smart augmentation for balance:")
balanced_dataset = smart_augment_for_balance(small_dataset, target_per_class=60)

print(f"\n  Balanced distribution:")
balanced_labels = [ex['label'] for ex in balanced_dataset]
balanced_counts = {label: balanced_labels.count(label) for label in set(balanced_labels)}
for label, count in sorted(balanced_counts.items()):
    print(f"    Label {label}: {count} examples")

print(f"\n  Total examples: {len(small_dataset)} → {len(balanced_dataset)}")


print("\n" + "="*70)
print("✅ BÖLÜM 3 TAMAMLANDI! (Devam ediyor...)")
print("="*70)

print("""
Bu bölümde öğrendikleriniz (1. Kısım):
✓ Custom Data Collators (3 tip)
✓ Advanced Feature Extraction
✓ Feature Transformation & Normalization
✓ Preprocessing Pipelines
✓ Data Augmentation Strategies
✓ Smart Class Balancing

📚 SONRAKI: Advanced Filtering & Sampling
   - Complex filtering strategies
   - Stratified sampling
   - Active learning sampling
   - Diversity sampling
""")

print("\n▶️  Devam ediyoruz...")
time.sleep(1)
