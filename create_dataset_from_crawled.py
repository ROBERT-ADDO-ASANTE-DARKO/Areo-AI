import os
import json
import random
import re
from typing import List, Dict, Tuple
from collections import defaultdict
from sentence_transformers import SentenceTransformer
import numpy as np
from tqdm import tqdm

class CrawledDatasetGenerator:
    """Generate training and evaluation datasets from crawled disease text files"""
    
    def __init__(
        self,
        crawled_dir: str = "./crawled_diseases",
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ):
        self.crawled_dir = crawled_dir
        self.embedding_model = SentenceTransformer(embedding_model_name)
        
        print(f"📂 Crawled data directory: {crawled_dir}")
        print(f"🔵 Embedding model: {embedding_model_name}")
    
    def load_disease_files(self) -> Dict[str, str]:
        """
        Load all disease .txt files from the crawled directory.
        
        Returns:
            Dict mapping disease_name -> full_text_content
        """
        print(f"\n📥 Loading disease files from {self.crawled_dir}...")
        
        disease_docs = {}
        
        if not os.path.exists(self.crawled_dir):
            print(f"❌ Directory not found: {self.crawled_dir}")
            return disease_docs
        
        txt_files = [f for f in os.listdir(self.crawled_dir) if f.endswith('.txt')]
        
        for filename in tqdm(txt_files, desc="Loading files"):
            # Extract disease name from filename
            disease_name = filename.replace('.txt', '').replace('_', ' ').title()
            
            filepath = os.path.join(self.crawled_dir, filename)
            
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Skip if content is too short
                if len(content.strip()) < 200:
                    print(f"⚠️  Skipped {filename}: content too short")
                    continue
                
                disease_docs[disease_name] = content
                
            except Exception as e:
                print(f"❌ Error loading {filename}: {e}")
                continue
        
        print(f"✓ Loaded {len(disease_docs)} disease documents")
        return disease_docs
    
    def chunk_document(self, text: str, chunk_size: int = 500) -> List[str]:
        """
        Split document into manageable chunks while preserving context.
        
        Args:
            text: Full document text
            chunk_size: Target number of words per chunk
        
        Returns:
            List of text chunks
        """
        # Split by paragraphs first
        paragraphs = re.split(r'\n\n+', text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            words = para.split()
            para_length = len(words)
            
            # If adding this paragraph exceeds chunk_size, save current chunk
            if current_length + para_length > chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = []
                current_length = 0
            
            current_chunk.append(para)
            current_length += para_length
        
        # Add remaining chunk
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    def extract_sections(self, text: str) -> Dict[str, str]:
        """
        Extract structured sections from crawled content.
        
        Returns:
            Dict with sections like 'symptoms', 'causes', 'treatment', etc.
        """
        sections = {
            'symptoms': [],
            'causes': [],
            'treatment': [],
            'prevention': [],
            'general': []
        }
        
        # Section markers
        section_patterns = {
            'symptoms': r'(?:symptoms?|signs?)[:\s]+(.*?)(?=\n\n|\n#|cause|treatment|prevention|$)',
            'causes': r'(?:causes?|causal agent|pathogen)[:\s]+(.*?)(?=\n\n|\n#|symptom|treatment|prevention|$)',
            'treatment': r'(?:treatment|control|management)[:\s]+(.*?)(?=\n\n|\n#|cause|symptom|prevention|$)',
            'prevention': r'(?:prevention|preventive measures)[:\s]+(.*?)(?=\n\n|\n#|cause|symptom|treatment|$)'
        }
        
        for section_name, pattern in section_patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)
            for match in matches:
                cleaned = match.strip()
                if len(cleaned) > 50:
                    sections[section_name].append(cleaned[:1000])  # Limit length
        
        return sections
    
    def generate_queries(self, disease_name: str, sections: Dict[str, str]) -> List[Dict]:
        """
        Generate diverse queries for a disease based on available sections.
        
        Returns:
            List of query dicts with 'query', 'disease', and 'focus' keys
        """
        queries = []
        
        # Base query templates
        base_templates = [
            f"What causes {disease_name}?",
            f"What are the symptoms of {disease_name}?",
            f"How to treat {disease_name}?",
            f"How to prevent {disease_name}?",
            f"Tell me about {disease_name}",
            f"What is {disease_name}?",
        ]
        
        # Add base queries
        for template in base_templates:
            queries.append({
                'query': template,
                'disease': disease_name,
                'focus': 'general'
            })
        
        # Section-specific queries
        if sections['symptoms']:
            queries.extend([
                {
                    'query': f"How do I identify {disease_name}?",
                    'disease': disease_name,
                    'focus': 'symptoms'
                },
                {
                    'query': f"What are the signs of {disease_name} infection?",
                    'disease': disease_name,
                    'focus': 'symptoms'
                }
            ])
        
        if sections['causes']:
            queries.extend([
                {
                    'query': f"What pathogen causes {disease_name}?",
                    'disease': disease_name,
                    'focus': 'causes'
                },
                {
                    'query': f"What conditions favor {disease_name} development?",
                    'disease': disease_name,
                    'focus': 'causes'
                }
            ])
        
        if sections['treatment']:
            queries.extend([
                {
                    'query': f"What are the best treatments for {disease_name}?",
                    'disease': disease_name,
                    'focus': 'treatment'
                },
                {
                    'query': f"How can I control {disease_name}?",
                    'disease': disease_name,
                    'focus': 'treatment'
                }
            ])
        
        if sections['prevention']:
            queries.extend([
                {
                    'query': f"How can I prevent {disease_name}?",
                    'disease': disease_name,
                    'focus': 'prevention'
                },
                {
                    'query': f"What are preventive measures for {disease_name}?",
                    'disease': disease_name,
                    'focus': 'prevention'
                }
            ])
        
        return queries
    
    def create_training_pairs(
        self,
        disease_docs: Dict[str, str],
        queries_per_disease: int = 5,
        negative_ratio: float = 2.0
    ) -> List[Dict]:
        """
        Create training pairs with positives and negatives.
        
        Args:
            disease_docs: Dict of disease_name -> document_text
            queries_per_disease: Number of queries to generate per disease
            negative_ratio: Ratio of negatives to positives (e.g., 2.0 = 2 negatives per positive)
        
        Returns:
            List of training examples with query, passage, and label
        """
        print(f"\n🔨 Creating training pairs...")
        print(f"   Queries per disease: {queries_per_disease}")
        print(f"   Negative ratio: {negative_ratio}")
        
        training_pairs = []
        
        # Create corpus of all chunks
        all_chunks = {}  # disease_name -> list of chunks
        for disease_name, doc_text in disease_docs.items():
            chunks = self.chunk_document(doc_text, chunk_size=400)
            all_chunks[disease_name] = chunks
        
        # Generate training pairs
        for disease_name, doc_text in tqdm(disease_docs.items(), desc="Generating pairs"):
            # Extract sections
            sections = self.extract_sections(doc_text)
            
            # Generate queries
            all_queries = self.generate_queries(disease_name, sections)
            
            # Sample queries
            selected_queries = random.sample(all_queries, min(queries_per_disease, len(all_queries)))
            
            for query_info in selected_queries:
                query_text = query_info['query']
                
                # POSITIVE PAIRS: Query -> Chunk from same disease
                disease_chunks = all_chunks[disease_name]
                
                # Select best matching chunk using embeddings
                query_emb = self.embedding_model.encode(query_text)
                chunk_embs = self.embedding_model.encode(disease_chunks)
                
                similarities = np.dot(chunk_embs, query_emb) / (
                    np.linalg.norm(chunk_embs, axis=1) * np.linalg.norm(query_emb)
                )
                
                best_chunk_idx = np.argmax(similarities)
                best_chunk = disease_chunks[best_chunk_idx]
                
                training_pairs.append({
                    'query': query_text,
                    'passage': best_chunk,
                    'label': 1,
                    'disease': disease_name
                })
                
                # NEGATIVE PAIRS: Query -> Chunks from different diseases
                num_negatives = int(negative_ratio)
                
                # Get other diseases
                other_diseases = [d for d in disease_docs.keys() if d != disease_name]
                
                if other_diseases:
                    # Sample random diseases for negatives
                    for _ in range(num_negatives):
                        random_disease = random.choice(other_diseases)
                        random_chunk = random.choice(all_chunks[random_disease])
                        
                        training_pairs.append({
                            'query': query_text,
                            'passage': random_chunk,
                            'label': 0,
                            'disease': disease_name
                        })
        
        print(f"✓ Generated {len(training_pairs)} training pairs")
        
        # Calculate statistics
        positives = sum(1 for p in training_pairs if p['label'] == 1)
        negatives = len(training_pairs) - positives
        print(f"   Positives: {positives} ({positives/len(training_pairs)*100:.1f}%)")
        print(f"   Negatives: {negatives} ({negatives/len(training_pairs)*100:.1f}%)")
        
        return training_pairs
    
    def create_ir_evaluation_dataset(
        self,
        disease_docs: Dict[str, str],
        queries_per_disease: int = 3
    ) -> Tuple[Dict, Dict, Dict]:
        """
        Create Information Retrieval evaluation dataset.
        
        Returns:
            (queries, corpus, relevant_docs)
        """
        print(f"\n🎯 Creating IR evaluation dataset...")
        print(f"   Queries per disease: {queries_per_disease}")
        
        queries = {}
        corpus = {}
        relevant_docs = {}
        
        query_id = 0
        doc_id = 0
        
        # Build corpus from all disease chunks
        disease_to_doc_ids = defaultdict(list)
        
        for disease_name, doc_text in tqdm(disease_docs.items(), desc="Building corpus"):
            chunks = self.chunk_document(doc_text, chunk_size=400)
            
            for chunk in chunks:
                doc_id_str = f"doc_{doc_id}"
                corpus[doc_id_str] = chunk
                disease_to_doc_ids[disease_name].append(doc_id_str)
                doc_id += 1
        
        # Generate queries and relevant docs
        for disease_name, doc_text in disease_docs.items():
            sections = self.extract_sections(doc_text)
            all_queries = self.generate_queries(disease_name, sections)
            
            # Sample queries
            selected = random.sample(all_queries, min(queries_per_disease, len(all_queries)))
            
            for query_info in selected:
                q_id = f"q_{query_id}"
                queries[q_id] = query_info['query']
                
                # Mark all chunks from this disease as relevant
                relevant_docs[q_id] = disease_to_doc_ids[disease_name]
                
                query_id += 1
        
        print(f"✓ Generated {len(queries)} queries")
        print(f"✓ Corpus size: {len(corpus)} documents")
        print(f"✓ Average relevant docs per query: {sum(len(docs) for docs in relevant_docs.values()) / len(relevant_docs):.2f}")
        
        return queries, corpus, relevant_docs
    
    def balance_dataset(self, training_pairs: List[Dict], target_ratio: float = 0.35) -> List[Dict]:
        """Balance positive/negative ratio in training dataset"""
        
        positives = [p for p in training_pairs if p['label'] == 1]
        negatives = [p for p in training_pairs if p['label'] == 0]
        
        current_ratio = len(positives) / len(training_pairs)
        print(f"\n⚖️  Balancing dataset...")
        print(f"   Current ratio: {current_ratio:.2%} positive")
        print(f"   Target ratio: {target_ratio:.2%} positive")
        
        if current_ratio < target_ratio:
            # Need more positives
            target_positives = int(len(negatives) * target_ratio / (1 - target_ratio))
            extra_needed = target_positives - len(positives)
            positives_oversampled = positives + random.choices(positives, k=extra_needed)
            balanced = positives_oversampled + negatives
        else:
            # Need fewer negatives
            target_negatives = int(len(positives) * (1 - target_ratio) / target_ratio)
            negatives_sampled = random.sample(negatives, min(target_negatives, len(negatives)))
            balanced = positives + negatives_sampled
        
        random.shuffle(balanced)
        
        new_ratio = sum(1 for p in balanced if p['label'] == 1) / len(balanced)
        print(f"✓ Balanced: {len(balanced)} samples ({new_ratio:.2%} positive)")
        
        return balanced


def main():
    """Main execution"""
    
    print("=" * 80)
    print("🌾 FINE-TUNING DATASET GENERATOR FROM CRAWLED DATA")
    print("=" * 80)
    
    # Configuration
    CRAWLED_DIR = "/teamspace/studios/this_studio/Areo-AI/crawled_diseases"
    OUTPUT_DIR = "/teamspace/studios/this_studio/Areo-AI/datasets"
    QUERIES_PER_DISEASE = 5
    NEGATIVE_RATIO = 2.0
    BALANCE_RATIO = 0.35
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Initialize generator
    generator = CrawledDatasetGenerator(crawled_dir=CRAWLED_DIR)
    
    # Load disease documents
    disease_docs = generator.load_disease_files()
    
    if not disease_docs:
        print("❌ No disease documents found!")
        return
    
    print(f"\n📋 Loaded diseases:")
    for i, disease_name in enumerate(list(disease_docs.keys())[:10], 1):
        print(f"   {i}. {disease_name}")
    if len(disease_docs) > 10:
        print(f"   ... and {len(disease_docs) - 10} more")
    
    # Create training dataset
    training_pairs = generator.create_training_pairs(
        disease_docs,
        queries_per_disease=QUERIES_PER_DISEASE,
        negative_ratio=NEGATIVE_RATIO
    )
    
    # Balance dataset
    balanced_training = generator.balance_dataset(training_pairs, target_ratio=BALANCE_RATIO)
    
    # Save training dataset
    train_path = os.path.join(OUTPUT_DIR, "finetune_dataset.json")
    with open(train_path, 'w', encoding='utf-8') as f:
        json.dump(balanced_training, f, indent=2, ensure_ascii=False)
    print(f"\n💾 Saved training dataset: {train_path}")
    
    # Create IR evaluation datasets (train and test splits)
    all_queries, corpus, all_relevant = generator.create_ir_evaluation_dataset(
        disease_docs,
        queries_per_disease=3
    )
    
    # Split queries into train/test (80/20)
    query_ids = list(all_queries.keys())
    random.shuffle(query_ids)
    
    split_idx = int(len(query_ids) * 0.8)
    train_query_ids = query_ids[:split_idx]
    test_query_ids = query_ids[split_idx:]
    
    # Training IR dataset
    ir_train = {
        'queries': {qid: all_queries[qid] for qid in train_query_ids},
        'corpus': corpus,
        'relevant_docs': {qid: all_relevant[qid] for qid in train_query_ids}
    }
    
    ir_train_path = os.path.join(OUTPUT_DIR, "ir_eval_dataset_train.json")
    with open(ir_train_path, 'w', encoding='utf-8') as f:
        json.dump(ir_train, f, indent=2, ensure_ascii=False)
    print(f"💾 Saved IR training eval: {ir_train_path}")
    print(f"   - {len(ir_train['queries'])} queries")
    
    # Test IR dataset
    ir_test = {
        'queries': {qid: all_queries[qid] for qid in test_query_ids},
        'corpus': corpus,
        'relevant_docs': {qid: all_relevant[qid] for qid in test_query_ids}
    }
    
    ir_test_path = os.path.join(OUTPUT_DIR, "ir_eval_dataset_test.json")
    with open(ir_test_path, 'w', encoding='utf-8') as f:
        json.dump(ir_test, f, indent=2, ensure_ascii=False)
    print(f"💾 Saved IR test eval: {ir_test_path}")
    print(f"   - {len(ir_test['queries'])} queries")
    
    # Summary
    print("\n" + "=" * 80)
    print("✅ DATASET GENERATION COMPLETE!")
    print("=" * 80)
    print(f"\n📊 Summary:")
    print(f"   Training pairs: {len(balanced_training)}")
    print(f"   IR train queries: {len(ir_train['queries'])}")
    print(f"   IR test queries: {len(ir_test['queries'])}")
    print(f"   Corpus size: {len(corpus)}")
    print(f"   Diseases covered: {len(disease_docs)}")
    
    print(f"\n🚀 Ready to fine-tune!")
    print(f"\nNext steps:")
    print(f"   python finetune_cli.py \\")
    print(f"     --dataset {train_path} \\")
    print(f"     --eval-dataset {ir_train_path} \\")
    print(f"     --model all-MiniLM-L6-v2 \\")
    print(f"     --epochs 5 \\")
    print(f"     --batch-size 16 \\")
    print(f"     --learning-rate 1e-5 \\")
    print(f"     --matryoshka \\")
    print(f"     --matryoshka-dims 384 256 128 64")


if __name__ == "__main__":
    main()