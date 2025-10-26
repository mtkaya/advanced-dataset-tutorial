"""
ÖZEL GÖREVLER İÇİN DATASETS - İLERİ SEVİYE
==========================================

Bu modülde öğrenecekleriniz:
1. Question Answering (QA) Datasets
2. Summarization Datasets
3. Named Entity Recognition (NER)
4. Sentiment Analysis
5. Text Classification
6. Multi-Task Learning Datasets
"""

from datasets import Dataset, DatasetDict
import numpy as np
from typing import Dict, List, Any
import random
from collections import Counter, defaultdict
import json

print("="*70)
print("📚 ÖZEL GÖREVLER İÇİN DATASETS")
print("="*70)


print("\n" + "="*70)
print("1. QUESTION ANSWERING (QA) DATASETS")
print("="*70)

print("\n❓ Question Answering Dataset Yapısı:")

class QADatasetCreator:
    """
    Question Answering dataset oluşturucu
    """
    @staticmethod
    def create_extractive_qa_dataset(num_samples=200):
        """
        Extractive QA (SQuAD-style)
        Cevap context'in içinden extract edilir
        """
        contexts = [
            "The Amazon rainforest, also known as Amazonia, is a moist broadleaf tropical rainforest. "
            "It covers most of the Amazon basin of South America. The basin covers 7 million square kilometers. "
            "The rainforest contains approximately 390 billion individual trees.",
            
            "Python is a high-level programming language. It was created by Guido van Rossum in 1991. "
            "Python emphasizes code readability with significant indentation. It supports multiple programming paradigms "
            "including structured, object-oriented and functional programming.",
            
            "The Eiffel Tower is a wrought-iron lattice tower located in Paris, France. "
            "It was designed by Gustave Eiffel and completed in 1889. Standing 330 meters tall, "
            "it was the world's tallest man-made structure until 1930.",
            
            "Artificial Intelligence is the simulation of human intelligence by machines. "
            "AI research began in 1956 at Dartmouth College. Modern AI techniques include "
            "machine learning, deep learning, and natural language processing."
        ]
        
        qa_pairs = [
            ("What is the Amazon rainforest?", "a moist broadleaf tropical rainforest", 0),
            ("How many square kilometers does the Amazon basin cover?", "7 million square kilometers", 0),
            ("Who created Python?", "Guido van Rossum", 1),
            ("When was Python created?", "1991", 1),
            ("Where is the Eiffel Tower located?", "Paris, France", 2),
            ("How tall is the Eiffel Tower?", "330 meters", 2),
            ("When did AI research begin?", "1956", 3),
            ("Where did AI research begin?", "Dartmouth College", 3),
        ]
        
        def gen():
            for i in range(num_samples):
                context_idx = i % len(contexts)
                qa_idx = i % len(qa_pairs)
                
                context = contexts[context_idx]
                question, answer, expected_ctx = qa_pairs[qa_idx]
                
                # Answer span'i bul
                answer_start = context.find(answer) if context_idx == expected_ctx else -1
                
                yield {
                    'id': f'qa_{i}',
                    'context': context,
                    'question': question,
                    'answers': {
                        'text': [answer],
                        'answer_start': [answer_start] if answer_start >= 0 else [-1]
                    },
                    'is_impossible': answer_start < 0
                }
        
        return Dataset.from_generator(gen)
    
    @staticmethod
    def create_multiple_choice_qa(num_samples=100):
        """
        Multiple Choice QA
        """
        questions = [
            {
                'question': 'What is the capital of France?',
                'choices': ['London', 'Berlin', 'Paris', 'Madrid'],
                'answer': 2
            },
            {
                'question': 'Which planet is known as the Red Planet?',
                'choices': ['Venus', 'Mars', 'Jupiter', 'Saturn'],
                'answer': 1
            },
            {
                'question': 'Who wrote Romeo and Juliet?',
                'choices': ['Charles Dickens', 'William Shakespeare', 'Jane Austen', 'Mark Twain'],
                'answer': 1
            }
        ]
        
        def gen():
            for i in range(num_samples):
                q = questions[i % len(questions)]
                yield {
                    'id': f'mcqa_{i}',
                    'question': q['question'],
                    'choices': q['choices'],
                    'answer': q['answer'],
                    'answer_text': q['choices'][q['answer']]
                }
        
        return Dataset.from_generator(gen)

print("\n1️⃣ Extractive QA Dataset (SQuAD-style):")
qa_dataset = QADatasetCreator.create_extractive_qa_dataset(200)

print(f"✅ Dataset: {len(qa_dataset)} QA pairs")
print(f"\nÖrnek QA:")
sample = qa_dataset[0]
print(f"  Context: {sample['context'][:100]}...")
print(f"  Question: {sample['question']}")
print(f"  Answer: {sample['answers']['text'][0]}")
print(f"  Answer start: {sample['answers']['answer_start'][0]}")
print(f"  Is impossible: {sample['is_impossible']}")

# İstatistikler
print(f"\n📊 QA Statistics:")
impossible_count = sum([1 for ex in qa_dataset if ex['is_impossible']])
print(f"  Total questions: {len(qa_dataset)}")
print(f"  Answerable: {len(qa_dataset) - impossible_count}")
print(f"  Impossible: {impossible_count}")

# Answer length distribution
answerable = [ex for ex in qa_dataset if not ex['is_impossible']]
answer_lengths = [len(ex['answers']['text'][0].split()) for ex in answerable]
print(f"  Avg answer length: {np.mean(answer_lengths):.1f} words")


print("\n2️⃣ Multiple Choice QA:")
mcqa_dataset = QADatasetCreator.create_multiple_choice_qa(100)

print(f"✅ Dataset: {len(mcqa_dataset)} questions")
print(f"\nÖrnek:")
sample = mcqa_dataset[0]
print(f"  Question: {sample['question']}")
print(f"  Choices:")
for i, choice in enumerate(sample['choices']):
    marker = "✓" if i == sample['answer'] else " "
    print(f"    {marker} {i}. {choice}")
print(f"  Correct answer: {sample['answer_text']}")


print("\n3️⃣ QA Preprocessing Pipeline:")

class QAPreprocessor:
    """
    QA-specific preprocessing
    """
    @staticmethod
    def validate_qa_example(example):
        """
        QA örneğini validate et
        """
        if example['is_impossible']:
            return True
        
        answer = example['answers']['text'][0]
        answer_start = example['answers']['answer_start'][0]
        context = example['context']
        
        # Answer context'te var mı?
        if answer_start >= 0:
            extracted = context[answer_start:answer_start + len(answer)]
            return extracted == answer
        return False
    
    @staticmethod
    def add_qa_features(example):
        """
        QA feature'ları ekle
        """
        result = {**example}
        
        # Question type
        question_lower = example['question'].lower()
        if question_lower.startswith('what'):
            q_type = 'what'
        elif question_lower.startswith('who'):
            q_type = 'who'
        elif question_lower.startswith('when'):
            q_type = 'when'
        elif question_lower.startswith('where'):
            q_type = 'where'
        elif question_lower.startswith('how'):
            q_type = 'how'
        elif question_lower.startswith('why'):
            q_type = 'why'
        else:
            q_type = 'other'
        
        result['question_type'] = q_type
        result['context_length'] = len(example['context'].split())
        result['question_length'] = len(example['question'].split())
        
        if not example['is_impossible']:
            answer = example['answers']['text'][0]
            result['answer_length'] = len(answer.split())
        else:
            result['answer_length'] = 0
        
        return result

# Preprocessing uygula
print("\n  Applying QA preprocessing:")
qa_processed = qa_dataset.map(
    QAPreprocessor.add_qa_features,
    desc="Adding QA features"
)

print(f"✅ Processed: {len(qa_processed)} examples")
print(f"  New columns: {[c for c in qa_processed.column_names if c not in qa_dataset.column_names]}")

# Question type distribution
q_types = [ex['question_type'] for ex in qa_processed]
type_dist = Counter(q_types)
print(f"\n  Question type distribution:")
for qtype, count in type_dist.most_common():
    print(f"    {qtype}: {count}")


print("\n" + "="*70)
print("2. SUMMARIZATION DATASETS")
print("="*70)

print("\n📝 Summarization Dataset Yapısı:")

class SummarizationDatasetCreator:
    """
    Summarization dataset oluşturucu
    """
    @staticmethod
    def create_news_summarization(num_samples=100):
        """
        News summarization (CNN/DailyMail style)
        """
        article_templates = [
            {
                'article': "Scientists have made a breakthrough discovery in renewable energy. "
                          "Researchers at MIT developed a new solar panel technology that increases "
                          "efficiency by 40%. The innovation uses advanced nanomaterials. "
                          "This could revolutionize the solar energy industry. "
                          "The team published their findings in Nature Energy journal. "
                          "Commercial applications are expected within 5 years.",
                'summary': "MIT researchers developed solar panels with 40% higher efficiency using nanomaterials."
            },
            {
                'article': "The global tech conference concluded yesterday with major announcements. "
                          "Leading companies unveiled new AI technologies and products. "
                          "Attendance reached record numbers with over 50,000 participants. "
                          "Industry experts discussed future trends in artificial intelligence. "
                          "The conference featured 200 speakers from 30 countries.",
                'summary': "Global tech conference featured AI announcements with record 50,000 attendees."
            },
            {
                'article': "Climate change continues to impact global weather patterns. "
                          "Recent studies show increasing temperatures worldwide. "
                          "Scientists warn of more frequent extreme weather events. "
                          "International cooperation is needed to address the crisis. "
                          "Many countries are implementing new environmental policies.",
                'summary': "Studies reveal climate change effects and call for international action."
            }
        ]
        
        def gen():
            for i in range(num_samples):
                template = article_templates[i % len(article_templates)]
                
                yield {
                    'id': f'summ_{i}',
                    'article': template['article'],
                    'summary': template['summary'],
                    'article_length': len(template['article'].split()),
                    'summary_length': len(template['summary'].split()),
                    'compression_ratio': len(template['summary']) / len(template['article'])
                }
        
        return Dataset.from_generator(gen)
    
    @staticmethod
    def create_abstractive_summarization(num_samples=100):
        """
        Abstractive summarization - yeni kelimeler içeren özetler
        """
        def gen():
            for i in range(num_samples):
                article_length = np.random.randint(100, 500)
                summary_length = np.random.randint(20, 50)
                
                yield {
                    'id': f'abs_summ_{i}',
                    'article': f"Long article about topic {i}. " * (article_length // 5),
                    'summary': f"Brief summary of article {i}. " * (summary_length // 5),
                    'summary_type': 'abstractive',
                    'article_length': article_length,
                    'summary_length': summary_length
                }
        
        return Dataset.from_generator(gen)

print("\n1️⃣ News Summarization Dataset:")
summ_dataset = SummarizationDatasetCreator.create_news_summarization(100)

print(f"✅ Dataset: {len(summ_dataset)} article-summary pairs")
print(f"\nÖrnek:")
sample = summ_dataset[0]
print(f"  Article ({sample['article_length']} words):")
print(f"    {sample['article'][:150]}...")
print(f"  Summary ({sample['summary_length']} words):")
print(f"    {sample['summary']}")
print(f"  Compression ratio: {sample['compression_ratio']:.2%}")

# Summarization statistics
print(f"\n📊 Summarization Statistics:")
avg_article_len = np.mean([ex['article_length'] for ex in summ_dataset])
avg_summary_len = np.mean([ex['summary_length'] for ex in summ_dataset])
avg_compression = np.mean([ex['compression_ratio'] for ex in summ_dataset])

print(f"  Avg article length: {avg_article_len:.1f} words")
print(f"  Avg summary length: {avg_summary_len:.1f} words")
print(f"  Avg compression ratio: {avg_compression:.2%}")


print("\n2️⃣ Summarization Quality Metrics:")

class SummarizationMetrics:
    """
    Summarization için quality metrics
    """
    @staticmethod
    def calculate_rouge_proxy(article, summary):
        """
        Basitleştirilmiş ROUGE-like metric
        Gerçek ROUGE için rouge-score library kullanılır
        """
        article_words = set(article.lower().split())
        summary_words = set(summary.lower().split())
        
        # Overlap
        overlap = len(article_words & summary_words)
        
        # Precision, Recall, F1
        precision = overlap / len(summary_words) if summary_words else 0
        recall = overlap / len(article_words) if article_words else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    @staticmethod
    def add_quality_metrics(example):
        """
        Quality metrics ekle
        """
        metrics = SummarizationMetrics.calculate_rouge_proxy(
            example['article'],
            example['summary']
        )
        
        return {
            **example,
            'rouge_precision': metrics['precision'],
            'rouge_recall': metrics['recall'],
            'rouge_f1': metrics['f1']
        }

# Metrics ekle
print("\n  Adding quality metrics:")
summ_with_metrics = summ_dataset.map(
    SummarizationMetrics.add_quality_metrics,
    desc="Calculating metrics"
)

print(f"✅ Metrics added")
print(f"\nSample metrics:")
sample = summ_with_metrics[0]
print(f"  ROUGE Precision: {sample['rouge_precision']:.3f}")
print(f"  ROUGE Recall: {sample['rouge_recall']:.3f}")
print(f"  ROUGE F1: {sample['rouge_f1']:.3f}")


print("\n" + "="*70)
print("3. NAMED ENTITY RECOGNITION (NER)")
print("="*70)

print("\n🏷️ NER Dataset Yapısı:")

class NERDatasetCreator:
    """
    Named Entity Recognition dataset oluşturucu
    """
    @staticmethod
    def create_ner_dataset(num_samples=100):
        """
        NER dataset (CoNLL format)
        """
        templates = [
            {
                'tokens': ['John', 'Smith', 'works', 'at', 'Google', 'in', 'New', 'York'],
                'ner_tags': ['B-PER', 'I-PER', 'O', 'O', 'B-ORG', 'O', 'B-LOC', 'I-LOC']
            },
            {
                'tokens': ['Apple', 'announced', 'new', 'products', 'in', 'California'],
                'ner_tags': ['B-ORG', 'O', 'O', 'O', 'O', 'B-LOC']
            },
            {
                'tokens': ['Dr.', 'Jane', 'Brown', 'visited', 'Paris', 'last', 'Monday'],
                'ner_tags': ['O', 'B-PER', 'I-PER', 'O', 'B-LOC', 'O', 'B-DATE']
            }
        ]
        
        # Tag to ID mapping
        tag2id = {
            'O': 0,
            'B-PER': 1, 'I-PER': 2,
            'B-ORG': 3, 'I-ORG': 4,
            'B-LOC': 5, 'I-LOC': 6,
            'B-DATE': 7, 'I-DATE': 8
        }
        
        def gen():
            for i in range(num_samples):
                template = templates[i % len(templates)]
                
                yield {
                    'id': f'ner_{i}',
                    'tokens': template['tokens'],
                    'ner_tags': template['ner_tags'],
                    'ner_tag_ids': [tag2id[tag] for tag in template['ner_tags']],
                    'sentence': ' '.join(template['tokens'])
                }
        
        return Dataset.from_generator(gen), tag2id

print("\n1️⃣ NER Dataset:")
ner_dataset, tag2id = NERDatasetCreator.create_ner_dataset(100)

print(f"✅ Dataset: {len(ner_dataset)} sentences")
print(f"  Tag vocabulary: {len(tag2id)} tags")
print(f"  Tags: {list(tag2id.keys())}")

print(f"\nÖrnek:")
sample = ner_dataset[0]
print(f"  Sentence: {sample['sentence']}")
print(f"  Tokens: {sample['tokens']}")
print(f"  NER tags: {sample['ner_tags']}")
print(f"\n  Token-Tag pairs:")
for token, tag in zip(sample['tokens'], sample['ner_tags']):
    if tag != 'O':
        print(f"    {token}: {tag}")


print("\n2️⃣ NER Statistics:")

class NERAnalyzer:
    """
    NER dataset analizi
    """
    @staticmethod
    def analyze_entities(dataset):
        """
        Entity statistics
        """
        all_tags = []
        entity_counts = defaultdict(int)
        
        for ex in dataset:
            tags = ex['ner_tags']
            all_tags.extend(tags)
            
            # Entity'leri say
            for tag in tags:
                if tag.startswith('B-'):
                    entity_type = tag.split('-')[1]
                    entity_counts[entity_type] += 1
        
        tag_dist = Counter(all_tags)
        
        return {
            'tag_distribution': dict(tag_dist),
            'entity_counts': dict(entity_counts),
            'total_tokens': len(all_tags),
            'entity_tokens': len([t for t in all_tags if t != 'O'])
        }

analyzer = NERAnalyzer()
ner_stats = analyzer.analyze_entities(ner_dataset)

print(f"\n  Total tokens: {ner_stats['total_tokens']}")
print(f"  Entity tokens: {ner_stats['entity_tokens']} "
      f"({ner_stats['entity_tokens']/ner_stats['total_tokens']*100:.1f}%)")

print(f"\n  Entity type distribution:")
for entity_type, count in sorted(ner_stats['entity_counts'].items()):
    print(f"    {entity_type}: {count} entities")

print(f"\n  Tag distribution:")
for tag, count in sorted(ner_stats['tag_distribution'].items(), key=lambda x: -x[1])[:5]:
    print(f"    {tag}: {count}")


print("\n3️⃣ NER Data Augmentation:")

class NERAugmenter:
    """
    NER için data augmentation
    """
    @staticmethod
    def swap_entities(example, entity_bank):
        """
        Entity'leri farklı entity'lerle değiştir
        """
        tokens = example['tokens'].copy()
        ner_tags = example['ner_tags'].copy()
        
        # B-tags'i bul
        for i, tag in enumerate(ner_tags):
            if tag.startswith('B-'):
                entity_type = tag.split('-')[1]
                if entity_type in entity_bank and entity_bank[entity_type]:
                    # Random entity seç
                    new_entity = random.choice(entity_bank[entity_type])
                    tokens[i] = new_entity
        
        return {
            **example,
            'tokens': tokens,
            'sentence': ' '.join(tokens),
            'is_augmented': True
        }

# Entity bank oluştur
entity_bank = {
    'PER': ['Alice', 'Bob', 'Charlie', 'Diana'],
    'ORG': ['Microsoft', 'Amazon', 'Tesla', 'IBM'],
    'LOC': ['London', 'Tokyo', 'Berlin', 'Sydney']
}

augmenter = NERAugmenter()
print("\n  Entity swapping örneği:")
original = ner_dataset[0]
augmented = augmenter.swap_entities(original, entity_bank)

print(f"    Original: {original['sentence']}")
print(f"    Augmented: {augmented['sentence']}")


print("\n" + "="*70)
print("4. SENTIMENT ANALYSIS")
print("="*70)

print("\n😊 Sentiment Analysis Dataset Yapısı:")

class SentimentDatasetCreator:
    """
    Sentiment analysis dataset oluşturucu
    """
    @staticmethod
    def create_sentiment_dataset(num_samples=200):
        """
        Binary/Multi-class sentiment classification
        """
        positive_texts = [
            "This product is amazing! Highly recommended.",
            "Excellent service and great quality.",
            "I love this! Best purchase ever.",
            "Fantastic experience, will buy again.",
            "Outstanding quality and fast delivery."
        ]
        
        negative_texts = [
            "Terrible product, waste of money.",
            "Very disappointed with the quality.",
            "Poor customer service, never again.",
            "Worst purchase I've ever made.",
            "Completely unsatisfied with this."
        ]
        
        neutral_texts = [
            "It's okay, nothing special.",
            "Average product, meets basic needs.",
            "Neither good nor bad, just acceptable.",
            "Standard quality for the price.",
            "It works as described."
        ]
        
        def gen():
            for i in range(num_samples):
                sentiment_choice = i % 3
                
                if sentiment_choice == 0:
                    text = positive_texts[i % len(positive_texts)]
                    label = 2  # Positive
                    label_text = 'positive'
                elif sentiment_choice == 1:
                    text = negative_texts[i % len(negative_texts)]
                    label = 0  # Negative
                    label_text = 'negative'
                else:
                    text = neutral_texts[i % len(neutral_texts)]
                    label = 1  # Neutral
                    label_text = 'neutral'
                
                # Simulated confidence score
                confidence = np.random.uniform(0.7, 1.0)
                
                yield {
                    'id': f'sent_{i}',
                    'text': text,
                    'label': label,
                    'label_text': label_text,
                    'confidence': confidence,
                    'text_length': len(text.split())
                }
        
        return Dataset.from_generator(gen)
    
    @staticmethod
    def create_aspect_based_sentiment(num_samples=100):
        """
        Aspect-based sentiment analysis
        Farklı aspect'ler için farklı sentiment'ler
        """
        def gen():
            aspects = ['quality', 'price', 'service', 'delivery']
            
            for i in range(num_samples):
                aspect_sentiments = {
                    aspect: {
                        'sentiment': random.choice(['positive', 'negative', 'neutral']),
                        'score': np.random.uniform(0, 1)
                    }
                    for aspect in aspects
                }
                
                yield {
                    'id': f'aspect_sent_{i}',
                    'text': f"Review text {i} discussing various aspects.",
                    'aspect_sentiments': aspect_sentiments
                }
        
        return Dataset.from_generator(gen)

print("\n1️⃣ Sentiment Classification Dataset:")
sentiment_dataset = SentimentDatasetCreator.create_sentiment_dataset(300)

print(f"✅ Dataset: {len(sentiment_dataset)} reviews")

# Label distribution
labels = [ex['label_text'] for ex in sentiment_dataset]
label_dist = Counter(labels)
print(f"\n📊 Label distribution:")
for label, count in label_dist.items():
    pct = count / len(sentiment_dataset) * 100
    print(f"  {label}: {count} ({pct:.1f}%)")

# Örnekler
print(f"\nÖrnekler:")
for label in ['positive', 'negative', 'neutral']:
    example = [ex for ex in sentiment_dataset if ex['label_text'] == label][0]
    print(f"\n  {label.capitalize()}:")
    print(f"    Text: {example['text']}")
    print(f"    Confidence: {example['confidence']:.2f}")


print("\n2️⃣ Aspect-Based Sentiment:")
aspect_dataset = SentimentDatasetCreator.create_aspect_based_sentiment(50)

print(f"✅ Dataset: {len(aspect_dataset)} reviews")
print(f"\nÖrnek aspect-based analysis:")
sample = aspect_dataset[0]
print(f"  Text: {sample['text']}")
print(f"  Aspect sentiments:")
for aspect, sentiment_info in sample['aspect_sentiments'].items():
    print(f"    {aspect}: {sentiment_info['sentiment']} (score: {sentiment_info['score']:.2f})")


print("\n3️⃣ Sentiment Feature Engineering:")

class SentimentFeatureEngineer:
    """
    Sentiment için feature engineering
    """
    @staticmethod
    def extract_sentiment_features(example):
        """
        Sentiment-specific features
        """
        text = example['text'].lower()
        
        # Sentiment keywords (simplified)
        positive_words = ['great', 'excellent', 'amazing', 'love', 'best', 'fantastic']
        negative_words = ['terrible', 'worst', 'poor', 'bad', 'disappointed', 'waste']
        
        pos_count = sum([1 for word in positive_words if word in text])
        neg_count = sum([1 for word in negative_words if word in text])
        
        # Punctuation features
        exclamation_count = text.count('!')
        question_count = text.count('?')
        
        # Capitalization
        upper_count = sum([1 for c in example['text'] if c.isupper()])
        
        return {
            **example,
            'positive_word_count': pos_count,
            'negative_word_count': neg_count,
            'exclamation_count': exclamation_count,
            'question_count': question_count,
            'upper_case_count': upper_count,
            'sentiment_score': pos_count - neg_count  # Simple score
        }

feature_engineer = SentimentFeatureEngineer()
sentiment_featured = sentiment_dataset.map(
    feature_engineer.extract_sentiment_features,
    desc="Extracting sentiment features"
)

print(f"\n  Feature extraction completed")
print(f"  New features: positive_word_count, negative_word_count, sentiment_score, etc.")

print(f"\n  Feature correlation with labels:")
for label_text in ['positive', 'negative', 'neutral']:
    subset = [ex for ex in sentiment_featured if ex['label_text'] == label_text]
    avg_score = np.mean([ex['sentiment_score'] for ex in subset])
    avg_pos = np.mean([ex['positive_word_count'] for ex in subset])
    avg_neg = np.mean([ex['negative_word_count'] for ex in subset])
    
    print(f"\n  {label_text.capitalize()}:")
    print(f"    Avg sentiment score: {avg_score:.2f}")
    print(f"    Avg positive words: {avg_pos:.2f}")
    print(f"    Avg negative words: {avg_neg:.2f}")


print("\n" + "="*70)
print("5. TEXT CLASSIFICATION")
print("="*70)

print("\n📊 General Text Classification:")

class TextClassificationDataset:
    """
    Multi-class text classification
    """
    @staticmethod
    def create_topic_classification(num_samples=200):
        """
        Topic/Category classification
        """
        topics = {
            'sports': [
                "The team won the championship with a final score of 3-1.",
                "Athletes trained hard for the upcoming Olympic games.",
                "The basketball match was exciting until the last minute."
            ],
            'technology': [
                "The new smartphone features advanced AI capabilities.",
                "Software update improves system performance significantly.",
                "Researchers developed a breakthrough algorithm for data processing."
            ],
            'politics': [
                "The parliament voted on the new legislation today.",
                "Government announces policy changes affecting citizens.",
                "Election results show close competition between candidates."
            ],
            'entertainment': [
                "The movie premiere attracted thousands of fans.",
                "New album breaks streaming records in first week.",
                "Award ceremony celebrates best performances of the year."
            ]
        }
        
        topic_to_id = {topic: i for i, topic in enumerate(topics.keys())}
        
        def gen():
            for i in range(num_samples):
                topic = list(topics.keys())[i % len(topics)]
                text = topics[topic][i % len(topics[topic])]
                
                yield {
                    'id': f'topic_{i}',
                    'text': text,
                    'label': topic_to_id[topic],
                    'label_text': topic
                }
        
        return Dataset.from_generator(gen), topic_to_id

print("\n1️⃣ Topic Classification Dataset:")
topic_dataset, topic_to_id = TextClassificationDataset.create_topic_classification(200)

print(f"✅ Dataset: {len(topic_dataset)} documents")
print(f"  Topics: {list(topic_to_id.keys())}")

# Topic distribution
topics = [ex['label_text'] for ex in topic_dataset]
topic_dist = Counter(topics)
print(f"\n📊 Topic distribution:")
for topic, count in topic_dist.items():
    print(f"  {topic}: {count}")

# Örnekler
print(f"\nÖrnekler:")
for topic in list(topic_to_id.keys())[:3]:
    example = [ex for ex in topic_dataset if ex['label_text'] == topic][0]
    print(f"\n  {topic.capitalize()}:")
    print(f"    {example['text']}")


print("\n" + "="*70)
print("6. MULTI-TASK LEARNING DATASETS")
print("="*70)

print("\n🎯 Multi-Task Dataset Yapısı:")

class MultiTaskDatasetCreator:
    """
    Birden fazla task için unified dataset
    """
    @staticmethod
    def create_multitask_dataset(num_samples=100):
        """
        Aynı text için multiple task annotations
        """
        def gen():
            for i in range(num_samples):
                text = f"Sample text {i} with multiple annotations for various tasks."
                
                yield {
                    'id': f'multi_{i}',
                    'text': text,
                    
                    # Task 1: Sentiment
                    'sentiment': random.choice(['positive', 'negative', 'neutral']),
                    'sentiment_score': np.random.random(),
                    
                    # Task 2: Topic
                    'topic': random.choice(['sports', 'tech', 'politics']),
                    'topic_confidence': np.random.random(),
                    
                    # Task 3: Language quality
                    'grammar_score': np.random.uniform(0.5, 1.0),
                    'readability_score': np.random.uniform(0.5, 1.0),
                    
                    # Metadata
                    'text_length': len(text.split())
                }
        
        return Dataset.from_generator(gen)

print("\n1️⃣ Multi-Task Dataset:")
multitask_dataset = MultiTaskDatasetCreator.create_multitask_dataset(100)

print(f"✅ Dataset: {len(multitask_dataset)} examples")
print(f"  Tasks: sentiment, topic, grammar, readability")

print(f"\nÖrnek multi-task annotation:")
sample = multitask_dataset[0]
print(f"  Text: {sample['text']}")
print(f"\n  Task Annotations:")
print(f"    Sentiment: {sample['sentiment']} (score: {sample['sentiment_score']:.2f})")
print(f"    Topic: {sample['topic']} (confidence: {sample['topic_confidence']:.2f})")
print(f"    Grammar score: {sample['grammar_score']:.2f}")
print(f"    Readability: {sample['readability_score']:.2f}")


print("\n2️⃣ Task-Specific Data Loaders:")

class MultiTaskLoader:
    """
    Multi-task dataset'i task-specific olarak yükle
    """
    def __init__(self, dataset):
        self.dataset = dataset
    
    def get_task_dataset(self, task_name, task_columns):
        """
        Belirli bir task için dataset al
        """
        def extract_task_data(example):
            result = {
                'text': example['text'],
                'id': example['id']
            }
            for col in task_columns:
                result[col] = example[col]
            return result
        
        return self.dataset.map(
            extract_task_data,
            remove_columns=[c for c in self.dataset.column_names 
                          if c not in ['text', 'id'] + task_columns],
            desc=f"Loading {task_name} task"
        )

loader = MultiTaskLoader(multitask_dataset)

# Task-specific datasets
print("\n  Creating task-specific datasets:")

sentiment_task = loader.get_task_dataset(
    'sentiment',
    ['sentiment', 'sentiment_score']
)
print(f"    Sentiment task: {len(sentiment_task)} examples, columns: {sentiment_task.column_names}")

topic_task = loader.get_task_dataset(
    'topic',
    ['topic', 'topic_confidence']
)
print(f"    Topic task: {len(topic_task)} examples, columns: {topic_task.column_names}")


print("\n" + "="*70)
print("📚 BEST PRACTICES - TASK-SPECIFIC DATASETS")
print("="*70)

print("""
✅ QUESTION ANSWERING:
   - SQuAD format: context, question, answer, answer_start
   - Validate answer spans
   - Handle impossible questions
   - Question type classification
   - Context length management

✅ SUMMARIZATION:
   - Multiple reference summaries
   - Compression ratio tracking
   - ROUGE scores for validation
   - Abstractive vs Extractive
   - Length constraints

✅ NAMED ENTITY RECOGNITION:
   - BIO/BIOES tagging scheme
   - Entity type taxonomy
   - Nested entities handling
   - Cross-sentence entities
   - Entity linking (optional)

✅ SENTIMENT ANALYSIS:
   - Multi-level granularity (binary/3-class/5-class)
   - Aspect-based sentiment
   - Confidence scores
   - Domain-specific lexicons
   - Emotion detection

✅ TEXT CLASSIFICATION:
   - Balanced classes
   - Hierarchical categories
   - Multi-label support
   - Confidence calibration
   - Class imbalance handling

✅ MULTI-TASK LEARNING:
   - Consistent text preprocessing
   - Task-specific heads
   - Shared representations
   - Task weighting strategies
   - Auxiliary tasks

🎯 GENERAL PRINCIPLES:
   - Clear annotation guidelines
   - Inter-annotator agreement
   - Quality control checks
   - Regular dataset updates
   - Version control
   - Documentation
""")


print("\n" + "="*70)
print("✅ BÖLÜM 4 TAMAMLANDI!")
print("="*70)

print(f"""
Bu bölümde öğrendikleriniz:
✓ Question Answering datasets (Extractive & Multiple Choice)
✓ Summarization datasets (News & Abstractive)
✓ Named Entity Recognition (BIO tagging)
✓ Sentiment Analysis (Binary, Multi-class, Aspect-based)
✓ Text Classification (Topic classification)
✓ Multi-Task Learning datasets

📊 ÜRETİLEN DATASETS:
   - QA: 200 extractive + 100 multiple choice
   - Summarization: 100 news articles
   - NER: 100 annotated sentences
   - Sentiment: 300 reviews + 50 aspect-based
   - Topic: 200 documents
   - Multi-task: 100 multi-annotated examples

🎯 KEY LEARNINGS:
   - Her task farklı data format gerektirir
   - Quality metrics task-specific
   - Preprocessing task'a göre özelleştirilmeli
   - Multi-task learning verimli öğrenme sağlar
   - Annotation quality critical

📚 SERİ TAMAMLANDI!
   Tüm modüller başarıyla tamamlandı:
   ✅ Bölüm 1: Büyük Ölçekli Datasets
   ✅ Bölüm 2: Domain-Specific Datasets
   ✅ Bölüm 3: İleri Teknikler
   ✅ Bölüm 4: Özel Görevler İçin Datasets
""")

print("\n🎉 Tebrikler! Tüm modülleri tamamladınız!")
print("Şimdi bu bilgileri kendi projelerinizde kullanabilirsiniz! 🚀")
