---
title: Areo AI
emoji: ⚡
colorFrom: pink
colorTo: red
sdk: streamlit
sdk_version: 1.44.0
app_file: app.py
pinned: false
license: mit
short_description: An AI agent for diagnosis diseases in crops
---

# 🌿 Areo AI

**An AI-powered agricultural assistant for crop disease diagnosis, management advice, and knowledge retrieval.**

Areo AI combines computer vision, retrieval-augmented generation (RAG), and domain-fine-tuned embedding models to help farmers and agronomists identify crop diseases, understand their causes, and receive actionable treatment and prevention guidance — with voice output and multilingual support.

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Built%20with-Streamlit-ff4b4b.svg)](https://streamlit.io)
[![HuggingFace Space](https://img.shields.io/badge/🤗-HuggingFace%20Space-yellow)](https://huggingface.co/spaces/Berzelius255/Areo-AI)

---

## Overview

Areo AI is a full-stack agricultural intelligence system built on three pillars:

1. **Visual Detection** — A fine-tuned YOLOv8 model identifies crop diseases from uploaded leaf images across 18 disease classes.
2. **Knowledge Retrieval (RAG)** — Disease information is retrieved from a Qdrant vector store using a domain-fine-tuned sentence embedding model, then synthesised by a Groq-hosted LLM into clear, actionable responses.
3. **Dynamic Knowledge Expansion** — The system can autonomously crawl the web (via Crawl4AI + DuckDuckGo) to enrich its knowledge base with up-to-date agronomic content extracted using an LLM schema pipeline.

Users interact through a Streamlit interface that supports text chat, image upload, text-to-speech output (Kokoro TTS), and real-time translation.

---

## Architecture

```
User Input (image / text)
        │
        ▼
┌───────────────────┐     ┌──────────────────────────┐
│  YOLOv8 Detector  │────▶│  Disease Label + Confidence│
└───────────────────┘     └──────────┬───────────────┘
                                     │
                          ┌──────────▼───────────┐
                          │  Query Construction   │
                          └──────────┬────────────┘
                                     │
                 ┌───────────────────▼────────────────────┐
                 │          Qdrant Vector Store            │
                 │  (fine-tuned SentenceTransformer index) │
                 └───────────────────┬────────────────────┘
                                     │ top-k passages
                          ┌──────────▼───────────┐
                          │    Groq LLM (RAG)     │
                          │  llama3 / mixtral     │
                          └──────────┬────────────┘
                                     │
                 ┌───────────────────▼────────────────────┐
                 │         Response Delivery               │
                 │  Text · Kokoro TTS Audio · Translation  │
                 └────────────────────────────────────────┘
```

---

## Features

| Feature | Description |
|---|---|
| 🔍 **Disease Detection** | YOLOv8 visual classifier for 18 crop disease classes |
| 💬 **RAG Chat** | Context-aware Q&A backed by a curated disease knowledge base |
| 🕸️ **Web Knowledge Expansion** | Autonomous crawling and LLM-structured extraction to grow the knowledge base |
| 🔊 **Voice Output** | Kokoro 82M TTS model for spoken responses |
| 🌍 **Translation** | Google Translate integration for multilingual support |
| 📊 **Ablation Dashboard** | Built-in Plotly visualisations comparing retrieval model performance |
| 🔐 **User Auth** | SQLite-backed registration and login system |
| 🧪 **Evaluation** | RAGAS-based context precision and recall scoring |

---

## Tech Stack

### Application
| Component | Technology |
|---|---|
| UI Framework | [Streamlit](https://streamlit.io) |
| Object Detection | [YOLOv8](https://github.com/ultralytics/ultralytics) |
| LLM Inference | [Groq API](https://groq.com) (Llama 3 / Mixtral) |
| Vector Database | [Qdrant](https://qdrant.tech) (cloud-hosted) |
| Embeddings | [SentenceTransformers](https://www.sbert.net) |
| Text-to-Speech | [Kokoro 82M](https://github.com/hexgrad/kokoro) |
| Web Crawling | [Crawl4AI](https://github.com/unclecode/crawl4ai) |
| Search | [DuckDuckGo Search (ddgs)](https://pypi.org/project/ddgs/) |
| Evaluation | [RAGAS](https://docs.ragas.io) |
| Translation | [googletrans](https://py-googletrans.readthedocs.io) |

### Embedding Fine-tuning Pipeline
| Component | Technology |
|---|---|
| Training | SentenceTransformers `model.fit` + `CosineSimilarityLoss` |
| Regularisation | [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) |
| IR Evaluation | `InformationRetrievalEvaluator` (NDCG@10) |
| Tracking | TensorBoard |

---

## Embedding Fine-tuning Pipeline

The retrieval quality of the RAG system depends directly on how well the embedding model understands agricultural language. A full fine-tuning pipeline is included to adapt general-purpose sentence transformers to the crop disease domain.

### Dataset
- **276 labelled (query, passage, label) pairs** — 96 positive, 180 negative
- Passages are crawled from agronomic extension sources across 18 disease categories
- IR evaluation set: 43 queries against a 307-document corpus

### Training Setup
- **Loss**: `CosineSimilarityLoss` wrapped in `MatryoshkaLoss` for flexible embedding dimensions
- **Epochs**: 5–50 depending on model; best checkpoint saved by NDCG@10
- **Evaluation metric**: NDCG@10 via `InformationRetrievalEvaluator`
- **Hyperparameters**: batch size 16, lr 2e-5, warmup ratio 0.1, seed 42

### Results

| Model | Dims | NDCG@10 Initial | NDCG@10 Best | Improvement |
|---|---|---|---|---|
| `multi-qa-MiniLM-L6-cos-v1` | 384 | 0.7581 | **0.7938** | +4.7% |
| `all-mpnet-base-v2` | 768 | 0.6292 | 0.7593 | +18.0% |
| `all-MiniLM-L6-v2` | 384 | 0.6396 | 0.7231 | +2.9% |

> `multi-qa-MiniLM-L6-cos-v1` achieves the best retrieval performance, likely because it was pre-trained on QA pairs — closely matching this task's query/passage structure.

**Cosine similarity comparison** (`model_compare.py`) also shows that fine-tuned models more cleanly separate relevant from irrelevant passage pairs than the base `all-mpnet-base-v2`.

### Baseline Retrieval Ablation (non-fine-tuned)

| Model | Context Precision | Context Recall |
|---|---|---|
| `msmarco-MiniLM-L6-cos-v5` | 0.3714 | 0.3042 |
| `recobo/agri-sentence-transformer` | 0.3687 | 0.3018 |
| `all-MiniLM-L6-v2` | 0.3672 | 0.3041 |
| `all-mpnet-base-v2` | 0.3668 | 0.2988 |
| `intfloat/e5-small` | 0.3652 | 0.3000 |

---

## Project Structure

```
Areo-AI/
├── app.py                          # Main Streamlit application
├── finetune_cli.py                 # CLI fine-tuning script (Matryoshka, IR eval, TensorBoard)
├── run_embedding_experiments.py    # Multi-model experiment runner with results table
├── create_ir_eval_dataset.py       # Build NDCG@10 evaluation datasets from disease docs
├── create_dataset_from_crawled.py  # Generate fine-tuning pairs from crawled data
├── embedding_finetuning.py         # Simple fine-tuning script (no CLI)
├── embedding_streamlit.py          # Standalone embedding evaluation Streamlit app
├── model_compare.py                # Cosine similarity comparison: base vs fine-tuned
├── upload_docs.py                  # Index disease documents into Qdrant
│
├── docs/
│   └── disease_docs.txt            # Curated crop disease knowledge base
├── crawled_diseases/               # Raw crawled text per disease (18 diseases)
├── embedding_ablation_results/     # Retrieval ablation CSVs (5 baseline models)
├── datasets/                       # Fine-tuning and IR evaluation datasets
│   ├── finetune_dataset.json
│   ├── ir_eval_dataset_train.json
│   └── ir_eval_dataset_test.json
│
├── model/
│   └── plantdoc_model_yolov8.pt    # Fine-tuned YOLOv8 disease classifier
├── Kokoro-82M/                     # Kokoro TTS voice model
├── Dockerfile
└── requirements.txt
```

---

## Setup

### Prerequisites
- Python 3.10+
- A [Qdrant Cloud](https://cloud.qdrant.io) account (or local Qdrant instance)
- A [Groq API](https://console.groq.com) key

### Installation

```bash
git clone https://github.com/ROBERT-ADDO-ASANTE-DARKO/Areo-AI.git
cd Areo-AI
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
QDRANT_API_KEY=your_qdrant_api_key
```

### Index the Knowledge Base

```bash
python upload_docs.py
```

### Run the App

```bash
streamlit run app.py
```

---

## Fine-tuning a Custom Embedding Model

```bash
# Basic run
python finetune_cli.py \
  --dataset datasets/finetune_dataset.json \
  --model multi-qa-MiniLM-L6-cos-v1 \
  --epochs 5 \
  --batch-size 16 \
  --eval-dataset datasets/ir_eval_dataset_train.json \
  --matryoshka \
  --matryoshka-dims 384 256 128 64 \
  --save-best

# Run all model experiments and compare results
python run_embedding_experiments.py --epochs 5

# Print results table from completed experiments
python run_embedding_experiments.py --results-only
```

Available base models: `all-mpnet-base-v2`, `all-MiniLM-L6-v2`, `all-MiniLM-L12-v2`, `multi-qa-mpnet-base-dot-v1`, `multi-qa-MiniLM-L6-cos-v1`, `BAAI/bge-small-en-v1.5`, `BAAI/bge-base-en-v1.5`, `intfloat/e5-small-v2`, `msmarco-distilbert-base-v4`

---

## Supported Crop Diseases

Apple Rust Leaf · Apple Scab · Bell Pepper Leaf Spot · Corn Gray Leaf Spot · Corn Leaf Blight · Corn Rust · Grape Black Rot · Potato Early Blight · Potato Late Blight · Squash Powdery Mildew · Tomato Bacterial Spot · Tomato Early Blight · Tomato Late Blight · Tomato Leaf Mosaic Virus · Tomato Leaf Yellow Virus · Tomato Mold · Tomato Septoria Leaf Spot · Tomato Two-Spotted Spider Mites

---

## License

MIT License — see [LICENSE](LICENSE) for details.
