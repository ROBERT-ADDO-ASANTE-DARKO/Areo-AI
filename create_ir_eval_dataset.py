import json
import random
import re
from typing import List, Dict

def clean_disease_name(name: str) -> str:
    """Remove leading numbering like '3. ' from names."""
    return re.sub(r"^\d+\.\s*", "", name).strip()


def load_disease_documents(path="/teamspace/studios/this_studio/Areo-AI/docs/disease_docs.txt") -> Dict[str, str]:
    """
    Load disease documents and return as a dictionary.
    Returns: {doc_id: full_text}
    """
    documents = {}
    
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    current_disease = None
    buffer = []
    doc_id = 0
    
    for line in lines:
        stripped = line.strip()
        
        # Detect new disease section
        if stripped.startswith("**") and stripped.endswith("**"):
            # Save previous entry if exists
            if current_disease and buffer:
                entry_text = " ".join(buffer).strip()
                documents[f"doc_{doc_id}"] = entry_text
                doc_id += 1
            
            # Start new disease section
            current_disease = stripped.strip("*").strip()
            buffer = []
        else:
            if stripped:
                buffer.append(stripped)
    
    # Handle last disease
    if current_disease and buffer:
        entry_text = " ".join(buffer).strip()
        documents[f"doc_{doc_id}"] = entry_text
    
    return documents


def create_queries_from_documents(
    documents: Dict[str, str],
    queries_per_doc: int = 4
) -> Dict[str, Dict]:
    """
    Generate queries for each document.
    
    Returns:
        {
            "queries": {query_id: query_text},
            "relevant_docs": {query_id: [doc_ids]}
        }
    """
    queries = {}
    relevant_docs = {}
    query_id = 0
    
    for doc_id, doc_text in documents.items():
        # Extract disease name from document (first sentence usually contains it)
        first_sentence = doc_text.split('.')[0]
        
        # Try to extract disease name
        disease_name = None
        for line in doc_text.split('\n'):
            if any(word in line.lower() for word in ['disease', 'blight', 'rot', 'rust', 'wilt', 'mold']):
                # Extract potential disease name
                words = line.split()
                for i, word in enumerate(words):
                    if word.lower() in ['disease', 'blight', 'rot', 'rust', 'wilt', 'mold']:
                        if i > 0:
                            disease_name = ' '.join(words[max(0, i-2):i+1])
                            break
                if disease_name:
                    break
        
        if not disease_name:
            disease_name = f"crop condition in document {doc_id}"
        
        # Generate diverse queries for this document
        query_templates = [
            f"What causes {disease_name}?",
            f"What are the symptoms of {disease_name}?",
            f"How to treat {disease_name}?",
            f"How to prevent {disease_name}?",
            f"What are management practices for {disease_name}?",
            f"How does {disease_name} spread?",
            f"What are signs of {disease_name}?",
            f"Best control methods for {disease_name}?"
        ]
        
        # Select random queries for this doc
        selected_queries = random.sample(query_templates, min(queries_per_doc, len(query_templates)))
        
        for query_text in selected_queries:
            q_id = f"q_{query_id}"
            queries[q_id] = query_text
            relevant_docs[q_id] = [doc_id]
            query_id += 1
    
    return queries, relevant_docs


def create_ir_evaluation_dataset(
    disease_docs_path: str = "/teamspace/studios/this_studio/Areo-AI/docs/disease_docs.txt",
    output_path: str = "./ir_eval_dataset.json",
    queries_per_doc: int = 3,
    train_test_split: float = 0.8
):
    """
    Create an Information Retrieval evaluation dataset.
    
    Args:
        disease_docs_path: Path to disease documents
        output_path: Where to save the evaluation dataset
        queries_per_doc: Number of queries to generate per document
        train_test_split: Fraction to use for training vs evaluation
    """
    
    print(f"📄 Loading disease documents from: {disease_docs_path}")
    
    # Load documents
    documents = load_disease_documents(disease_docs_path)
    print(f"✓ Loaded {len(documents)} disease documents")
    
    # Generate queries
    print(f"🔍 Generating {queries_per_doc} queries per document...")
    queries, relevant_docs = create_queries_from_documents(documents, queries_per_doc)
    print(f"✓ Generated {len(queries)} queries")
    
    # Split into train and eval
    all_query_ids = list(queries.keys())
    random.shuffle(all_query_ids)
    
    split_idx = int(len(all_query_ids) * train_test_split)
    train_query_ids = all_query_ids[:split_idx]
    eval_query_ids = all_query_ids[split_idx:]
    
    # Create training dataset
    train_queries = {qid: queries[qid] for qid in train_query_ids}
    train_relevant = {qid: relevant_docs[qid] for qid in train_query_ids}
    
    train_dataset = {
        "queries": train_queries,
        "corpus": documents,
        "relevant_docs": train_relevant
    }
    
    # Create evaluation dataset
    eval_queries = {qid: queries[qid] for qid in eval_query_ids}
    eval_relevant = {qid: relevant_docs[qid] for qid in eval_query_ids}
    
    eval_dataset = {
        "queries": eval_queries,
        "corpus": documents,
        "relevant_docs": eval_relevant
    }
    
    # Save training IR dataset
    train_path = output_path.replace(".json", "_train.json")
    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train_dataset, f, indent=2)
    print(f"✓ Saved training IR dataset to: {train_path}")
    print(f"  - {len(train_queries)} queries")
    
    # Save evaluation IR dataset
    eval_path = output_path.replace(".json", "_eval.json")
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_dataset, f, indent=2)
    print(f"✓ Saved evaluation IR dataset to: {eval_path}")
    print(f"  - {len(eval_queries)} queries")
    
    # Print statistics
    print(f"\n📊 Dataset Statistics:")
    print(f"   Total documents (corpus): {len(documents)}")
    print(f"   Total queries: {len(queries)}")
    print(f"   Training queries: {len(train_queries)}")
    print(f"   Evaluation queries: {len(eval_queries)}")
    print(f"   Avg relevant docs per query: {sum(len(docs) for docs in relevant_docs.values()) / len(relevant_docs):.2f}")
    
    return train_dataset, eval_dataset


def create_simple_ir_dataset(
    disease_docs_path: str = "/teamspace/studios/this_studio/Areo-AI/docs/disease_docs.txt",
    output_path: str = "./ir_eval_dataset.json",
    num_queries: int = 50
):
    """
    Create a simpler evaluation dataset with hand-crafted query patterns.
    Good for quick testing.
    """
    
    print(f"📄 Loading disease documents from: {disease_docs_path}")
    
    # Load all text
    with open(disease_docs_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    documents = {}
    queries = {}
    relevant_docs = {}
    
    current_disease = None
    buffer = []
    doc_id = 0
    query_id = 0
    
    for line in lines:
        stripped = line.strip()
        
        if stripped.startswith("**") and stripped.endswith("**"):
            # Save previous disease
            if current_disease and buffer:
                entry_text = " ".join(buffer).strip()
                d_id = f"doc_{doc_id}"
                documents[d_id] = entry_text
                
                # Create queries for this disease
                cleaned_name = clean_disease_name(current_disease)
                
                # Generate 3-4 queries per disease
                disease_queries = [
                    (f"What causes {cleaned_name}?", d_id),
                    (f"Symptoms of {cleaned_name}", d_id),
                    (f"How to manage {cleaned_name}?", d_id),
                ]
                
                for query_text, doc_ref in disease_queries:
                    q_id = f"q_{query_id}"
                    queries[q_id] = query_text
                    relevant_docs[q_id] = [doc_ref]
                    query_id += 1
                    
                    if query_id >= num_queries:
                        break
                
                doc_id += 1
            
            if query_id >= num_queries:
                break
                
            current_disease = stripped.strip("*").strip()
            buffer = []
        else:
            if stripped:
                buffer.append(stripped)
    
    # Handle last disease
    if current_disease and buffer and query_id < num_queries:
        entry_text = " ".join(buffer).strip()
        d_id = f"doc_{doc_id}"
        documents[d_id] = entry_text
        
        cleaned_name = clean_disease_name(current_disease)
        disease_queries = [
            (f"What causes {cleaned_name}?", d_id),
            (f"Symptoms of {cleaned_name}", d_id),
            (f"How to manage {cleaned_name}?", d_id),
        ]
        
        for query_text, doc_ref in disease_queries:
            if query_id >= num_queries:
                break
            q_id = f"q_{query_id}"
            queries[q_id] = query_text
            relevant_docs[q_id] = [doc_ref]
            query_id += 1
    
    dataset = {
        "queries": queries,
        "corpus": documents,
        "relevant_docs": relevant_docs
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)
    
    print(f"✓ Saved IR evaluation dataset to: {output_path}")
    print(f"📊 Statistics:")
    print(f"   Queries: {len(queries)}")
    print(f"   Corpus documents: {len(documents)}")
    print(f"   Avg relevant docs per query: {sum(len(docs) for docs in relevant_docs.values()) / len(relevant_docs):.2f}")
    
    return dataset


if __name__ == "__main__":
    # Method 1: Create comprehensive dataset with train/eval split
    print("=" * 70)
    print("Creating comprehensive IR evaluation dataset...")
    print("=" * 70)
    create_ir_evaluation_dataset(
        disease_docs_path="/teamspace/studios/this_studio/Areo-AI/docs/disease_docs.txt",
        output_path="./ir_eval_dataset.json",
        queries_per_doc=3,
        train_test_split=0.8
    )
    
    print("\n" + "=" * 70)
    print("Creating simple IR evaluation dataset for quick testing...")
    print("=" * 70)
    # Method 2: Create simple dataset for quick testing
    create_simple_ir_dataset(
        disease_docs_path="/teamspace/studios/this_studio/Areo-AI/docs/disease_docs.txt",
        output_path="./ir_eval_simple.json",
        num_queries=30
    )
    
    print("\n✅ Done! You now have:")
    print("   1. ir_eval_dataset_train.json - For training with IR evaluation")
    print("   2. ir_eval_dataset_eval.json - For final evaluation")
    print("   3. ir_eval_simple.json - For quick testing")