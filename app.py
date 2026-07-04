import streamlit as st
import numpy as np
import cv2
from PIL import Image
from io import BytesIO
from ultralytics import YOLO
#import ollama
from datetime import datetime
import tempfile
import os
import base64
import bcrypt
import sqlite3
import time
from kokoro import KPipeline
import soundfile as sf
from IPython.display import Audio
import torch
from googletrans import Translator
from sentence_transformers import SentenceTransformer
#from ragas.metrics import AnswerRelevancy, Faithfulness, AnswerCorrectness, ContextPrecision
#from ragas import evaluate
#from ragas.metrics import (
#    answer_relevancy,
#    faithfulness,
#    answer_correctness,
#    context_precision
#)
from datasets import Dataset
import pandas as pd
import random
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from typing import List, Dict
import asyncio
from ragas.embeddings.base import BaseRagasEmbeddings

from dotenv import load_dotenv

from groq import Groq

# Crawl4AI imports
from crawl4ai import AsyncWebCrawler
from crawl4ai.extraction_strategy import LLMExtractionStrategy
from crawl4ai.chunking_strategy import RegexChunking
from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig, LLMConfig
import json
import hashlib
from urllib.parse import urljoin, urlparse
import re

from ddgs import DDGS

# Load environment variables from .env file
load_dotenv()

# Initialize Groq client
groq_client = Groq(api_key=os.environ['GROQ_API_KEY'])

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

# Initialize Qdrant client (local instance)
client = QdrantClient(
    url="https://f8a5b65d-191d-4a67-8536-ffd96c2f49c6.us-east4-0.gcp.cloud.qdrant.io:6333", 
    api_key=os.environ['QDRANT_API_KEY']
)

# Collection name
#collection_name = "crop_disease_embeddings"
collection_name = "disease_docs"

# Check if the collection already exists
existing_collections = client.get_collections()
collection_names = [col.name for col in existing_collections.collections]

if collection_name not in collection_names:
    # Create the collection if it doesn't exist
    client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE)
        #vectors_config=VectorParams(size=768, distance=Distance.COSINE)
    )
    st.write(f"Created new collection: {collection_name}")
else:
    st.write(f"Collection {collection_name} already exists. Skipping creation.")

# Load a pre-trained model (e.g., 'all-MiniLM-L6-v2')
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Check if the collection already exists and has content
existing_collections = client.get_collections()
collection_names = [col.name for col in existing_collections.collections]

if collection_name not in collection_names:
    # Create the collection if it doesn't exist
    client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE)
    )
    st.write(f"Created new collection: {collection_name}")
    
    # Only load the manual file if the collection was just created (empty)
    with open("./docs/disease_docs.txt", "r") as file:
        text = file.read()
    
    sentences = re.split(r'(?<=[.!?]) +', text)
    documents = []
    for idx, chunk in enumerate(sentences):
        documents.append({
            "id": idx + 1,
            "text": chunk.strip(),
            "metadata": {
                "source": "docs/disease_docs.txt",
                "chunk_number": idx + 1
            }
        })
    
    # Generate embeddings and index them
    for doc in documents:
        embedding = embedding_model.encode(doc["text"])
        client.upsert(
            collection_name=collection_name,
            points=[
                {
                    "id": doc["id"],
                    "vector": embedding.tolist(),
                    "payload": {
                        "text": doc["text"],
                        "source": doc["metadata"]["source"],
                        "chunk_number": doc["metadata"]["chunk_number"]
                    }
                }
            ]
        )
else:
    # Collection already exists, likely with crawled content
    st.write(f"Collection {collection_name} already exists with content.")
    
    # Check if we have minimal content and need to add the manual file as fallback
    collection_info = client.get_collection(collection_name)
    if collection_info.points_count < 10:  # Arbitrary threshold
        st.write("Adding fallback knowledge from disease_docs.txt")
        # Load and index the manual file as fallback
        with open("./docs/disease_docs.txt", "r") as file:
            text = file.read()
        
        sentences = re.split(r'(?<=[.!?]) +', text)
        # Start IDs from current max point count to avoid conflicts
        start_id = collection_info.points_count + 1
        
        for idx, chunk in enumerate(sentences):
            doc_id = start_id + idx
            embedding = embedding_model.encode(chunk.strip())
            client.upsert(
                collection_name=collection_name,
                points=[
                    {
                        "id": doc_id,
                        "vector": embedding.tolist(),
                        "payload": {
                            "text": chunk.strip(),
                            "source": "docs/disease_docs.txt",
                            "chunk_number": doc_id
                        }
                    }
                ]
            )

class CropDiseaseKnowledgeExpander:
    def __init__(self, qdrant_client, collection_name, embedding_model):
        self.client = qdrant_client
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.crawled_data_dir = "crawled_data"
        
        # Add error handling for database setup
        try:
            self.setup_storage()
        except Exception as e:
            st.error(f"Failed to setup storage: {e}")
            raise
        
    def setup_storage(self):
        """Set up storage directories and database for crawled data"""
        try:
            os.makedirs(self.crawled_data_dir, exist_ok=True)
            
            # Create database for tracking crawled URLs and content
            self.conn = sqlite3.connect('crawled_knowledge.db', check_same_thread=False)
            self.cursor = self.conn.cursor()
            
            # Create tables with better error handling
            self.cursor.execute('''
                CREATE TABLE IF NOT EXISTS crawled_urls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT UNIQUE,
                    title TEXT,
                    content_hash TEXT,
                    crawl_timestamp DATETIME,
                    source_category TEXT,
                    status TEXT
                )
            ''')
            
            self.cursor.execute('''
                CREATE TABLE IF NOT EXISTS disease_content (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    disease_name TEXT,
                    content_type TEXT,
                    content TEXT,
                    source_url TEXT,
                    confidence_score FLOAT,
                    extraction_timestamp DATETIME
                )
            ''')
            
            self.conn.commit()
        except Exception as e:
            st.error(f"Database setup failed: {e}")
            raise

    def get_target_urls(self, disease_name: str, max_results: int = 10) -> list[str]:
        """
        Dynamically fetch relevant URLs for a given disease using DuckDuckGo search.
        
        Args:
            disease_name (str): The name of the disease to search for.
            max_results (int): The maximum number of URLs to return.

        Returns:
            list[str]: A list of relevant URLs.
        """
        # Clean the disease name BEFORE searching
        disease_name = clean_disease_name(disease_name)
        
        # Refine the search query to get more specific results
        query = f"{disease_name} crop disease symptoms treatment prevention"
        
        urls = []
        try:
            with DDGS() as ddgs:
                # Use the refined query for the search
                results = list(ddgs.text(query, max_results=max_results))
                urls = [r["href"] for r in results if "href" in r]
        except Exception as e:
            # Log the error in case the search fails
            st.warning(f"⚠️ DuckDuckGo search failed for '{query}': {e}")
            return []

        # Display URLs for debugging or user feedback within a Streamlit app
        if urls:
            st.info(f"🔎 DuckDuckGo found {len(urls)} URLs for **{disease_name}**.")
            for u in urls:
                st.write(u)
        else:
            st.warning(f"⚠️ No URLs found for '{query}'.")

        return urls

    async def crawl_disease_information(self, target_diseases=None, progress_callback=None):
        """Crawl comprehensive disease information from multiple sources"""

        if target_diseases is None:
            target_diseases = self.get_existing_diseases()

        else:
            target_diseases = [clean_disease_name(d) for d in target_diseases]

        extraction_strategy = LLMExtractionStrategy(
            llm_config=LLMConfig(
                provider="groq",
                api_token=os.environ['GROQ_API_KEY']
            ),
            schema={
                "type": "object",
                "properties": {
                    "disease_name": {"type": "string"},
                    "pathogen": {"type": "string"},
                    "symptoms": {"type": "string"},
                    "causes": {"type": "string"},
                    "treatment": {"type": "string"},
                    "prevention": {"type": "string"},
                    "affected_crops": {"type": "array", "items": {"type": "string"}},
                    "economic_impact": {"type": "string"},
                    "environmental_conditions": {"type": "string"},
                    "geographical_distribution": {"type": "string"}
                },
                "required": ["disease_name", "symptoms", "treatment"]
            },
            extraction_type="schema",
            instruction=f"""Extract comprehensive information about crop diseases mentioned in this content. 
            Focus on: {', '.join(target_diseases) if target_diseases else 'any crop diseases'}.
            Provide detailed, scientific information suitable for agricultural professionals."""
        )

        async with AsyncWebCrawler(
            headless=True,
            browser_type="chromium",
            verbose=True
        ) as crawler:
            
            all_urls = []
            for disease in target_diseases:
                urls = self.get_target_urls(disease)
                all_urls.extend([(url, disease) for url in urls])

            crawled_count = 0
            total_content = []
            total_urls = len(all_urls)

            for idx, (url, disease) in enumerate(all_urls):
                try:
                    if progress_callback:
                        progress_callback(f"Crawling for {disease}: {url}", idx / max(total_urls, 1))

                    result = await crawler.arun(
                        url=url,
                        extraction_strategy=extraction_strategy,
                        chunking_strategy=RegexChunking(patterns=[r'\n\n', r'\. ']),
                        bypass_cache=False,
                        css_selector="main, article, .content, .disease-info",
                        word_count_threshold=50
                    )

                    if result.success:
                        content_hash = hashlib.md5(result.markdown.encode()).hexdigest()

                        # Avoid duplicates
                        self.cursor.execute(
                            "SELECT id FROM crawled_urls WHERE content_hash = ?", 
                            (content_hash,)
                        )
                        if not self.cursor.fetchone():
                            # Store crawl record
                            self.cursor.execute('''
                                INSERT INTO crawled_urls 
                                (url, title, content_hash, crawl_timestamp, source_category, status)
                                VALUES (?, ?, ?, ?, ?, ?)
                            ''', (
                                url, result.metadata.get('title', ''), 
                                content_hash, datetime.now(), "web_search", 'success'
                            ))

                            # Process structured extraction
                            if result.extracted_content:
                                try:
                                    extracted_diseases = json.loads(result.extracted_content)
                                    if isinstance(extracted_diseases, list):
                                        for disease_info in extracted_diseases:
                                            await self.process_disease_info(disease_info, url)
                                    else:
                                        await self.process_disease_info(extracted_diseases, url)
                                except json.JSONDecodeError:
                                    pass

                            # Chunk content for embeddings
                            chunks = result.markdown.split('\n\n') if result.markdown else []
                            for chunk in chunks:
                                if len(chunk.strip()) > 100:
                                    total_content.append({
                                        "text": chunk.strip(),
                                        "source_url": url,
                                        "source_category": "web_search",
                                        "timestamp": datetime.now().isoformat()
                                    })

                            crawled_count += 1
                            self.conn.commit()

                    time.sleep(2)  # basic rate limit

                except Exception as e:
                    if progress_callback:
                        progress_callback(f"Error crawling {url}: {e}", idx / max(total_urls, 1))
                    continue

            return total_content

    async def process_disease_info(self, disease_info, source_url):
        """Process and store structured disease information"""
        try:
            disease_name = disease_info.get('disease_name', 'Unknown')
            
            content_types = {
                'symptoms': disease_info.get('symptoms', ''),
                'treatment': disease_info.get('treatment', ''),
                'causes': disease_info.get('causes', ''),
                'prevention': disease_info.get('prevention', ''),
                'economic_impact': disease_info.get('economic_impact', ''),
                'environmental_conditions': disease_info.get('environmental_conditions', '')
            }
            
            for content_type, content in content_types.items():
                if content and len(content.strip()) > 20:
                    self.cursor.execute('''
                        INSERT INTO disease_content 
                        (disease_name, content_type, content, source_url, confidence_score, extraction_timestamp)
                        VALUES (?, ?, ?, ?, ?, ?)
                    ''', (
                        disease_name, content_type, content, source_url, 
                        0.8, datetime.now()
                    ))
                    
        except Exception as e:
            pass

    def get_existing_diseases(self):
        """Get disease names from your existing database - CLEANED"""
        try:
            conn = sqlite3.connect('./db/disease_knowledge_base.db')
            c = conn.cursor()
            c.execute("SELECT DISTINCT name FROM diseases")
            # Get raw disease names from database
            raw_diseases = [row[0] for row in c.fetchall()]
            conn.close()
            
            # Clean all disease names
            cleaned_diseases = [clean_disease_name(disease) for disease in raw_diseases]
            
            # Remove duplicates and sort
            unique_diseases = sorted(list(set(cleaned_diseases)))
            
            # Debug: Print what we're getting (remove this after fixing)
            print(f"Raw diseases: {raw_diseases[:5]}")
            print(f"Cleaned diseases: {unique_diseases[:5]}")
            
            return unique_diseases
        except Exception as e:
            print(f"Error getting diseases from database: {e}")
            return [
                "Apple Scab", "Corn Leaf Blight", "Tomato Late Blight", 
                "Potato Early Blight", "Wheat Rust", "Rice Blast",
                "Powdery Mildew", "Bacterial Spot", "Mosaic Virus"
            ]

    async def expand_vector_database(self, crawled_content, progress_callback=None):
        """Add crawled content to your existing vector database"""
        
        if progress_callback:
            progress_callback(f"Adding {len(crawled_content)} chunks to vector database...", 0)
        
        # Get current max ID to avoid conflicts
        try:
            current_points = self.client.scroll(self.collection_name, limit=1)[0]
            max_id = max([point.id for point in current_points]) if current_points else 0
        except:
            max_id = 1000
        
        points_to_upsert = []
        
        for idx, content_item in enumerate(crawled_content):
            try:
                # Generate embedding
                embedding = self.embedding_model.encode(content_item["text"])
                
                point = {
                    "id": max_id + idx + 1,
                    "vector": embedding.tolist(),
                    "payload": {
                        "text": content_item["text"],
                        "source": "crawled_web_content",
                        "source_url": content_item["source_url"],
                        "source_category": content_item["source_category"],
                        "crawl_timestamp": content_item["timestamp"],
                        "chunk_number": idx + 1
                    }
                }
                points_to_upsert.append(point)
                
                # Batch upsert for efficiency
                if len(points_to_upsert) >= 100:
                    self.client.upsert(
                        collection_name=self.collection_name,
                        points=points_to_upsert
                    )
                    points_to_upsert = []
                    
                    if progress_callback:
                        progress_callback(f"Processing chunk {idx + 1}/{len(crawled_content)}", idx / len(crawled_content))
                    
            except Exception as e:
                continue
        
        # Upsert remaining points
        if points_to_upsert:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points_to_upsert
            )
        
        if progress_callback:
            progress_callback(f"Successfully added {len(crawled_content)} chunks to vector database", 1.0)

    def get_knowledge_base_stats(self):
        """Get statistics about your expanded knowledge base"""
        stats = {
            "total_chunks": 0,
            "crawled_urls": 0,
            "diseases_covered": 0,
            "source_breakdown": {}
        }
        
        try:
            # Vector database stats
            collection_info = self.client.get_collection(self.collection_name)
            stats["total_chunks"] = collection_info.points_count
        except Exception as e:
            st.warning(f"Could not get vector database stats: {e}")
        
        try:
            # Crawled content stats
            self.cursor.execute("SELECT COUNT(*) FROM crawled_urls WHERE status = 'success'")
            result = self.cursor.fetchone()
            if result:
                stats["crawled_urls"] = result[0]
            
            self.cursor.execute("SELECT COUNT(DISTINCT disease_name) FROM disease_content")
            result = self.cursor.fetchone()
            if result:
                stats["diseases_covered"] = result[0]
            
            self.cursor.execute("SELECT source_category, COUNT(*) FROM crawled_urls GROUP BY source_category")
            stats["source_breakdown"] = dict(self.cursor.fetchall())
            
        except Exception as e:
            st.warning(f"Could not get database stats: {e}")
        
        return stats

# Initialize the knowledge expander in session state
def initialize_knowledge_expander():
    """Initialize the knowledge expander in session state"""
    if 'knowledge_expander' not in st.session_state:
        st.session_state.knowledge_expander = CropDiseaseKnowledgeExpander(
            client, collection_name, embedding_model
        )

# Add knowledge expansion section to sidebar
def add_knowledge_expansion_sidebar():
    """Add knowledge expansion controls to sidebar"""
    # Initialize knowledge expander with proper error handling
    if 'knowledge_expander' not in st.session_state:
        try:
            st.session_state.knowledge_expander = CropDiseaseKnowledgeExpander(
                client, collection_name, embedding_model
            )
        except Exception as e:
            st.sidebar.error(f"Failed to initialize knowledge expander: {e}")
            return
    
    st.sidebar.markdown("---")
    st.sidebar.header("🌐 Knowledge Base Expansion")
    
    expander = st.session_state.knowledge_expander
    
    # Show current stats with error handling
    if st.sidebar.button("📊 Show KB Stats"):
        try:
            stats = expander.get_knowledge_base_stats()
            st.sidebar.metric("Total Chunks", stats['total_chunks'])
            st.sidebar.metric("Crawled URLs", stats['crawled_urls'])
            st.sidebar.metric("Diseases Covered", stats['diseases_covered'])
            
            if stats['source_breakdown']:
                st.sidebar.write("**Sources:**")
                for source, count in stats['source_breakdown'].items():
                    st.sidebar.write(f"- {source}: {count}")
        except Exception as e:
            st.sidebar.error(f"Error getting stats: {e}")
    
    # Crawl new content
    if st.sidebar.button("🕷️ Expand Knowledge Base"):
        st.session_state['show_expansion_page'] = True

def render_knowledge_expansion_page():
    if 'knowledge_expander' not in st.session_state:
        try:
            st.session_state.knowledge_expander = CropDiseaseKnowledgeExpander(
                client, collection_name, embedding_model
            )
        except Exception as e:
            st.sidebar.error(f"Failed to initialize knowledge expander: {e}")
            return
    
    # Get the knowledge expander
    expander = st.session_state.knowledge_expander
    
    # Get cleaned disease list
    all_diseases = expander.get_existing_diseases()  # Already returns cleaned names
    
    col1, col2 = st.columns(2)
    with col1:
        target_diseases = st.multiselect(
            "Select diseases to focus on (optional):",
            options=all_diseases,  # Now using cleaned disease names
            default=[],
            help="Leave empty to crawl information about all diseases"
        )
    
    with col2:
        max_sources = st.number_input(
            "Max sources to crawl", 
            min_value=3, 
            max_value=20, 
            value=10,
            help="More sources = more comprehensive data but longer processing time"
        )
    
    # Warning about crawling
    st.warning("""
    ⚠️ **Important Notes:**
    - Web crawling can take 5-15 minutes depending on the number of sources
    - This process requires a stable internet connection
    - Some sources may be temporarily unavailable
    - The system will skip duplicate content automatically
    """)
    
    if st.button("🚀 Start Knowledge Expansion", type="primary"):
        # Create progress containers
        progress_bar = st.progress(0)
        status_text = st.empty()
        results_container = st.empty()
        
        try:
            # Progress callback function
            def update_progress(message, progress):
                status_text.text(message)
                progress_bar.progress(min(progress, 1.0))
            
            # Start crawling
            update_progress("Starting web crawler...", 0.1)
            
            # Run the crawling process
            crawled_content = asyncio.run(
                expander.crawl_disease_information(
                    target_diseases if target_diseases else None,
                    progress_callback=update_progress
                )
            )
            
            update_progress("Processing crawled content...", 0.7)
            
            if crawled_content:
                # Expand vector database
                asyncio.run(expander.expand_vector_database(
                    crawled_content, 
                    progress_callback=update_progress
                ))
                
                progress_bar.progress(1.0)
                status_text.text("Knowledge base expansion completed!")
                
                # Show results
                with results_container.container():
                    st.success(f"✅ Successfully expanded knowledge base!")

                    # --- Summary metrics ---
                    updated_stats = expander.get_knowledge_base_stats()
                    col1, col2, col3 = st.columns(3)
                    col1.metric("New Chunks Added", len(crawled_content))
                    col2.metric("Total Chunks", updated_stats['total_chunks'])
                    col3.metric("Diseases Covered", updated_stats['diseases_covered'])

                    # --- Sources breakdown chart ---
                    if updated_stats['source_breakdown']:
                        st.subheader("📊 Sources Breakdown")
                        src_df = pd.DataFrame(
                            list(updated_stats['source_breakdown'].items()),
                            columns=['Source Category', 'URLs Crawled']
                        )
                        st.bar_chart(src_df.set_index("Source Category"))

                    # --- Crawled content preview ---
                    # --- Crawled content preview ---
                    st.subheader("📝 Preview of Crawled Chunks")
                    preview_df = pd.DataFrame(crawled_content)
                    st.dataframe(preview_df[["text", "source_url", "timestamp"]], use_container_width=True)

                    # --- Search & filter ---
                    st.subheader("🔍 Search Inside Crawled Content")
                    search_term = st.text_input("Enter keyword to filter crawled chunks:")
                    if search_term:
                        filtered_content = [c for c in crawled_content if search_term.lower() in c["text"].lower()]
                        st.info(f"Found {len(filtered_content)} matching chunks")
                    else:
                        filtered_content = crawled_content

                    # --- Expanders for detailed view ---
                    st.subheader("📂 Detailed Crawled Content")
                    for entry in filtered_content[:20]:  # limit to 20 to avoid huge UI
                        with st.expander(f"📄 {entry['source_url']}"):
                            st.write(entry["text"])
                            st.caption(f"Source: {entry['source_url']} | Time: {entry['timestamp']}")

                    # --- Disease explorer ---
                    st.subheader("🔎 Explore Disease Knowledge Base")
                    conn = sqlite3.connect('crawled_knowledge.db')
                    c = conn.cursor()
                    c.execute("SELECT DISTINCT disease_name FROM disease_content")
                    diseases = [row[0] for row in c.fetchall()]
                    conn.close()

                    if diseases:
                        selected = st.selectbox("Select a disease:", diseases)
                        if selected:
                            conn = sqlite3.connect('crawled_knowledge.db')
                            c = conn.cursor()
                            c.execute("""
                                SELECT content_type, content, source_url
                                FROM disease_content
                                WHERE disease_name = ?
                            """, (selected,))
                            rows = c.fetchall()
                            conn.close()

                            for content_type, content, source_url in rows:
                                with st.expander(content_type.capitalize()):
                                    st.write(content)
                                    st.caption(f"Source: {source_url}")

            else:
                st.warning("No new content was found to add to the knowledge base.")
                
        except Exception as e:
            st.error(f"❌ Error during knowledge expansion: {str(e)}")
            st.exception(e)
        
        finally:
            # Option to return to main app
            if st.button("← Back to Main App"):
                st.session_state['show_expansion_page'] = False
                st.rerun()

class SentenceTransformerEmbeddings(BaseRagasEmbeddings):
    """
    A wrapper class to adapt SentenceTransformer to the BaseRagasEmbeddings interface.
    This class implements both synchronous and asynchronous embedding methods.
    """
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query (text) using SentenceTransformer (synchronous).
        """
        return self.model.encode(text).tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of documents (texts) using SentenceTransformer (synchronous).
        """
        return [self.model.encode(text).tolist() for text in texts]

    async def aembed_query(self, text: str) -> List[float]:
        """
        Embed a single query (text) using SentenceTransformer (asynchronous).
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.embed_query, text)

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of documents (texts) using SentenceTransformer (asynchronous).
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.embed_documents, texts)

class RAGSystemVariants:
    def __init__(self):
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
    async def baseline_rag(self, query, top_k=3):
        """Your current full RAG system"""
        chunks = retrieve_relevant_documents(query, [], top_k)
        context = "\n".join([chunk["text"] for chunk in chunks])
        response = await generate_groq_response(f"Context: {context}\n\nQuestion: {query}")
        return response, context
    
    async def no_retrieval(self, query):
        """Generation only - no retrieval"""
        response = await generate_groq_response(query)
        return response, ""
    
    async def random_retrieval(self, query, top_k=3):
        """Random document selection instead of semantic retrieval"""
        try:
            all_docs = client.scroll(collection_name=collection_name, limit=100)[0]
            if len(all_docs) > 0:
                random_chunks = random.sample(all_docs, min(top_k, len(all_docs)))
                context = "\n".join([chunk.payload["text"] for chunk in random_chunks])
            else:
                context = ""
            response = await generate_groq_response(f"Context: {context}\n\nQuestion: {query}")
            return response, context
        except Exception as e:
            st.error(f"Error in random retrieval: {e}")
            return "Error in random retrieval", ""
    
    async def different_top_k(self, query, top_k):
        """Test different top-k values"""
        chunks = retrieve_relevant_documents(query, [], top_k)
        context = "\n".join([chunk["text"] for chunk in chunks])
        response = await generate_groq_response(f"Context: {context}\n\nQuestion: {query}")
        return response, context

import re

def clean_disease_name(name: str) -> str:
    """
    Cleans disease names by removing leading numbering or punctuation.
    Handles formats like:
      '3. Tomato Leaf Curl'
      '12) Rice Blast'
      '(7) Pepper Blight'
      '8 - Squash Powdery Mildew'
    """
    if not name:
        return name
    cleaned = re.sub(r"^[\s\(\[]*\d+[\.\)\]\-:]*\s*", "", name)
    return cleaned.strip()

import random

def create_test_dataset(limit=100, difficulty="normal"):
    """
    Create test dataset with optional harder paraphrased queries.
    difficulty: "normal" | "hard"
    """
    base_questions = []
    hard_questions = []

    with open("./docs/disease_docs.txt", "r", encoding="utf-8") as f:
        lines = f.readlines()

    current_disease, buffer = None, []
    for line in lines:
        stripped = line.strip()

        # Detect new disease section (e.g., **3. Tomato Leaf Curl**)
        if stripped.startswith("**") and stripped.endswith("**"):
            # Save previous entry if exists
            if current_disease and buffer:
                entry_text = " ".join(buffer).strip()
                cleaned_disease = clean_disease_name(current_disease)

                base_questions.extend([
                    {"question": f"What causes {cleaned_disease}?", "ground_truth": entry_text},
                    {"question": f"What are the symptoms of {cleaned_disease}?", "ground_truth": entry_text},
                    {"question": f"How can {cleaned_disease} be treated or prevented?", "ground_truth": entry_text},
                    {"question": f"What are the best practices to manage {cleaned_disease}?", "ground_truth": entry_text}
                ])

                # Harder paraphrased variants (semantic variations)
                clean_first_word = cleaned_disease.split()[0].lower()
                hard_questions.extend([
                    {"question": f"Why do {clean_first_word} leaves show lesions during wet seasons?", "ground_truth": entry_text},
                    {"question": f"Which organism is responsible for {cleaned_disease.lower()} infection?", "ground_truth": entry_text},
                    {"question": f"How can farmers stop {cleaned_disease.lower()} from spreading?", "ground_truth": entry_text}
                ])

            # Start new disease section
            current_disease = stripped.strip("*").strip()
            buffer = []
        else:
            if stripped:
                buffer.append(stripped)

    # Handle last disease in file (if not followed by another ** section)
    if current_disease and buffer:
        entry_text = " ".join(buffer).strip()
        cleaned_disease = clean_disease_name(current_disease)
        base_questions.extend([
            {"question": f"What causes {cleaned_disease}?", "ground_truth": entry_text},
            {"question": f"What are the symptoms of {cleaned_disease}?", "ground_truth": entry_text},
            {"question": f"How can {cleaned_disease} be treated or prevented?", "ground_truth": entry_text},
            {"question": f"What are the best practices to manage {cleaned_disease}?", "ground_truth": entry_text}
        ])
        clean_first_word = cleaned_disease.split()[0].lower()
        hard_questions.extend([
            {"question": f"Why do {clean_first_word} leaves show lesions during wet seasons?", "ground_truth": entry_text},
            {"question": f"Which organism is responsible for {cleaned_disease.lower()} infection?", "ground_truth": entry_text},
            {"question": f"How can farmers stop {cleaned_disease.lower()} from spreading?", "ground_truth": entry_text}
        ])

    # Select dataset based on difficulty
    all_questions = base_questions if difficulty == "normal" else base_questions + hard_questions

    random.shuffle(all_questions)
    return all_questions[:limit]

def clean_collection_name(model_name: str) -> str:
    """Convert model name into a Qdrant-safe suffix"""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", model_name)

def load_embedding_model(model_name: str):
    """Load a SentenceTransformer model and get embedding dim"""
    model = SentenceTransformer(model_name)
    try:
        dim = model.get_sentence_embedding_dimension()
    except:
        dim = len(model.encode("test"))
    return model, dim

def recreate_qdrant_collection(qdrant_client, collection_name: str, vector_size: int):
    """Recreate collection for a specific model"""
    qdrant_client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
    )

def upsert_documents_to_qdrant(qdrant_client, collection_name: str, docs: list, embedding_model, batch_size=128, start_id: int = 0):
    """Insert embeddings into Qdrant"""
    points = []
    next_id = start_id
    for i in range(0, len(docs), batch_size):
        batch = docs[i:i+batch_size]
        texts = [d['text'] for d in batch]
        embeddings = embedding_model.encode(texts, show_progress_bar=False)
        for j, emb in enumerate(embeddings):
            doc = batch[j]
            next_id += 1
            payload = doc.get('metadata', {})
            payload['text'] = doc['text']
            points.append({
                "id": next_id,
                "vector": emb.tolist() if hasattr(emb, "tolist") else list(emb),
                "payload": payload
            })
        qdrant_client.upsert(collection_name=collection_name, points=points)
        points = []
    return next_id

async def evaluate_embedding_models(
    qdrant_client,
    base_collection: str,
    models_to_test: list,
    documents: list,
    test_cases: list,
    output_dir: str = "embedding_ablation_results",
    difficulty: str = "normal"
):
    """
    For each embedding model:
      - Recreate a Qdrant collection
      - Index documents
      - Run retrieval-only experiments
      - Export CSV with raw per-question results
    """
    os.makedirs(output_dir, exist_ok=True)
    results = []

    for model_name in models_to_test:
        print(f"\n🚀 Testing embedding model: {model_name}")
        model, dim = load_embedding_model(model_name)
        coll = f"{base_collection}__{clean_collection_name(model_name)}"

        # 1) recreate & reindex
        recreate_qdrant_collection(qdrant_client, coll, dim)
        upsert_documents_to_qdrant(qdrant_client, coll, documents, model, batch_size=128)

        # 2) set retriever to use this collection
        rag_variants = RAGSystemVariants()

        retrieval_experiments = {
            "Full_RAG_k3": lambda q: rag_variants.baseline_rag(q, top_k=3),
            "RAG_k1": lambda q: rag_variants.different_top_k(q, top_k=1),
            "RAG_k5": lambda q: rag_variants.different_top_k(q, top_k=5),
            "Random_Retrieval": lambda q: rag_variants.random_retrieval(q, top_k=3),
            "No_Retrieval": lambda q: rag_variants.no_retrieval(q),
        }

        evaluator = LocalMetricsEvaluator()
        retrieval_results = []

        # 3) run retrieval experiments
        for exp_name, exp_func in retrieval_experiments.items():
            for test_case in test_cases:
                answer, context = await exp_func(test_case["question"])
                retrieval_results.append({
                    "embedding_model": model_name,
                    "experiment": exp_name,
                    "question": test_case["question"],
                    "context_precision": evaluator.evaluate_context_precision(test_case["question"], context),
                    "context_recall": evaluator.evaluate_context_recall(test_case["question"], context, test_case["ground_truth"]),
                    "ground_truth": test_case["ground_truth"],
                    "context": context
                })

        df = pd.DataFrame(retrieval_results)
        out_path = os.path.join(
            output_dir,
            f"retrieval_ablation_{clean_collection_name(model_name)}_{difficulty}.csv"  # <--- difficulty in filename
        )
        df.to_csv(out_path, index=False)
        print(f"✅ Saved results to {out_path}")

        results.append((model_name, df))

    return results

import tempfile
import zipfile

def render_embedding_ablation_section(qdrant_client, documents):
    st.subheader("🔬 Embedding Model Ablation Study")

    default_models = [
        "recobo/agri-sentence-transformer",
        #"asanwari/agriculture-sentence-transformer",
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-mpnet-base-v2",
        "sentence-transformers/msmarco-MiniLM-L6-cos-v5",
        "intfloat/e5-small"
    ]

    models_to_test = st.multiselect(
        "Select embedding models to evaluate:",
        default_models,
        default=default_models[:2]
    )

    difficulty = st.radio(
        "Select dataset difficulty:",
        ["normal", "hard"],
        horizontal=True,
        help="Normal = direct factual questions. Hard = paraphrased and contextually varied."
    )

    num_questions = st.slider(
        "Number of test questions",
        min_value=10,
        max_value=100,
        value=30,
        step=10
    )

    output_dir = "embedding_ablation_results"
    os.makedirs(output_dir, exist_ok=True)

    if st.button("Run Embedding Ablation Study"):
        progress_bar = st.progress(0)
        status_text = st.empty()

        # Generate dataset dynamically
        test_cases = create_test_dataset(limit=num_questions, difficulty=difficulty)
        st.info(f"Generated {len(test_cases)} {difficulty}-difficulty questions.")

        async def run_eval():
            results = []
            total = len(models_to_test)
            for idx, model_name in enumerate(models_to_test, start=1):
                status_text.text(f"Evaluating: {model_name} ({idx}/{total})")
                res = await evaluate_embedding_models(
                    qdrant_client=qdrant_client,
                    base_collection="crop_disease_embeddings",
                    models_to_test=[model_name],
                    documents=documents,
                    test_cases=test_cases,
                    output_dir=output_dir,
                    difficulty=difficulty
                )
                results.extend(res)
                progress_bar.progress(idx / total)
            return results

        results = asyncio.run(run_eval())
        status_text.text("✅ Embedding ablation completed!")

        for model_name, df in results:
            st.markdown(f"### Results for `{model_name}` ({difficulty.capitalize()} Dataset)")
            summary = df.groupby("experiment")[["context_precision", "context_recall"]].mean().round(3)
            st.dataframe(summary, use_container_width=True)

            # Try to locate the correct file (with difficulty tag)
            base_name = f"retrieval_ablation_{clean_collection_name(model_name)}"
            csv_path = os.path.join(output_dir, f"{base_name}_{difficulty}.csv")

            # Fallback if file without difficulty tag exists
            if not os.path.exists(csv_path):
                csv_path = os.path.join(output_dir, f"{base_name}.csv")

            # Safe check before opening
            if os.path.exists(csv_path):
                with open(csv_path, "rb") as f:
                    st.download_button(
                        label=f"Download results CSV for {model_name} ({difficulty})",
                        data=f,
                        file_name=os.path.basename(csv_path),
                        mime="text/csv"
                    )
            else:
                st.warning(f"No results file found for {model_name} ({difficulty}). Run the ablation first.")

    st.markdown("---")
    st.subheader("📊 Compare Performance for Selected Difficulty")

    if st.button("Show Embedding Robustness Charts"):
        # Pass the currently selected difficulty (from the UI) to the visualizer
        visualize_embedding_robustness(output_dir=output_dir, difficulty=difficulty)

async def run_ablation_study(progress_bar, status_text, max_questions=20):
    """Run ablation study separated into retrieval and generation components"""

    status_text.text("Creating test dataset...")
    test_cases = create_test_dataset(limit=max_questions, difficulty="hard")
    if not test_cases:
        st.error("No test cases created. Check your database connection.")
        return None, None

    rag_variants = RAGSystemVariants()
    retrieval_results, generation_results = [], []
    evaluator = LocalMetricsEvaluator()

    # ---------------------------
    # Retrieval-focused experiments
    # ---------------------------
    retrieval_experiments = {
        "Full_RAG_k3": lambda q: rag_variants.baseline_rag(q, top_k=3),
        "RAG_k1": lambda q: rag_variants.different_top_k(q, top_k=1),
        "RAG_k5": lambda q: rag_variants.different_top_k(q, top_k=5),
        "RAG_k10": lambda q: rag_variants.different_top_k(q, top_k=10),
        "Random_Retrieval": lambda q: rag_variants.random_retrieval(q, top_k=3),
        "No_Retrieval": lambda q: rag_variants.no_retrieval(q),
    }

    for exp_name, exp_func in retrieval_experiments.items():
        status_text.text(f"Running retrieval experiment: {exp_name}")
        for test_case in test_cases:
            answer, context = await exp_func(test_case["question"])
            retrieval_results.append({
                "question": test_case["question"],
                "experiment": exp_name,
                "context_precision": evaluator.evaluate_context_precision(test_case["question"], context),
                "context_recall": evaluator.evaluate_context_recall(test_case["question"], context, test_case["ground_truth"]),
                # keep ground_truth and context for debugging
                "ground_truth": test_case["ground_truth"],
                "context": context
            })

    # ---------------------------
    # Generation-focused experiments
    # ---------------------------
    generation_experiments = {
        model: (lambda q, ctx, m=model: generate_groq_response(
            f"Context: {ctx}\n\nQuestion: {q}",
            model_name=SUPPORTED_MODELS[m]["name"]
        ))
        for model in SUPPORTED_MODELS.keys()
    }

    for model_name, gen_func in generation_experiments.items():
        status_text.text(f"Running generation experiment: {model_name}")
        for test_case in test_cases:
            _, context = await rag_variants.baseline_rag(test_case["question"], top_k=3)
            answer = await gen_func(test_case["question"], context)
            generation_results.append({
                "question": test_case["question"],
                "experiment": model_name,
                "answer": answer,
                "ground_truth": test_case["ground_truth"],
                "context": context,
                "answer_relevancy": evaluator.evaluate_answer_relevancy(test_case["question"], answer),
                "faithfulness": evaluator.evaluate_faithfulness(answer, context),
                "answer_correctness": evaluator.evaluate_answer_correctness(answer, test_case["ground_truth"])
            })

    return pd.DataFrame(retrieval_results), pd.DataFrame(generation_results)

def load_documents():
    with open("./docs/disease_docs.txt", "r") as file:
        text = file.read()
    sentences = re.split(r'(?<=[.!?]) +', text)
    docs = []
    for idx, chunk in enumerate(sentences):
        docs.append({
            "id": idx + 1,
            "text": chunk.strip(),
            "metadata": {
                "source": "docs/disease_docs.txt",
                "chunk_number": idx + 1
            }
        })
    return docs

def visualize_ablation_results(results_df):
    """Create interactive visualizations for ablation study results"""
    
    summary_stats = results_df.groupby('experiment').agg({
        'answer_relevancy': ['mean', 'std'],
        'faithfulness': ['mean', 'std'],
        'answer_correctness': ['mean', 'std'],
        'context_precision': ['mean', 'std'],
        'context_recall': ['mean', 'std']
    }).round(3)
    
    summary_stats.columns = ['_'.join(col).strip() for col in summary_stats.columns.values]
    summary_stats = summary_stats.reset_index()
    
    metrics = ['answer_relevancy_mean', 'faithfulness_mean', 'answer_correctness_mean', 
               'context_precision_mean', 'context_recall_mean']
    
    # Radar chart
    fig_radar = go.Figure()
    
    for _, row in summary_stats.iterrows():
        fig_radar.add_trace(go.Scatterpolar(
            r=[row[metric] for metric in metrics],
            theta=[metric.replace('_mean', '').replace('_', ' ').title() for metric in metrics],
            fill='toself',
            name=row['experiment']
        ))
    
    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=True,
        title="RAGAS Metrics Comparison Across Experiments"
    )
    
    # Bar chart comparison
    fig_bar = make_subplots(
        rows=2, cols=3,
        subplot_titles=[metric.replace('_mean', '').replace('_', ' ').title() for metric in metrics],
    )
    
    for i, metric in enumerate(metrics):
        row = (i // 3) + 1
        col = (i % 3) + 1
        
        fig_bar.add_trace(
            go.Bar(
                x=summary_stats['experiment'],
                y=summary_stats[metric],
                error_y=dict(type='data', array=summary_stats[metric.replace('mean', 'std')]),
                name=metric.replace('_mean', '').replace('_', ' ').title(),
                showlegend=False
            ),
            row=row, col=col
        )
    
    fig_bar.update_layout(height=800, title="Detailed Metrics Comparison")
    
    return fig_radar, fig_bar, summary_stats

import plotly.express as px

def visualize_retrieval_results(retrieval_df):
    """Charts for retrieval-focused metrics only (with boxplots)"""
    summary_stats = retrieval_df.groupby("experiment").agg({
        "context_precision": "mean",
        "context_recall": "mean"
    }).round(3).reset_index()

    metrics = ["context_precision", "context_recall"]

    # Radar chart (mean values)
    fig_radar = go.Figure()
    for _, row in summary_stats.iterrows():
        fig_radar.add_trace(go.Scatterpolar(
            r=[row[m] for m in metrics],
            theta=["Context Precision", "Context Recall"],
            fill="toself",
            name=row["experiment"]
        ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title="Retrieval Component Metrics (Mean)"
    )

    # Bar charts (mean values)
    fig_bar = make_subplots(rows=1, cols=2, subplot_titles=["Context Precision", "Context Recall"])
    for i, metric in enumerate(metrics):
        fig_bar.add_trace(
            go.Bar(x=summary_stats["experiment"], y=summary_stats[metric], showlegend=False),
            row=1, col=i+1
        )
    fig_bar.update_layout(height=500, title="Retrieval Metrics Comparison (Mean)")

    # Boxplots (distribution across questions)
    fig_box_cp = px.box(retrieval_df, x="experiment", y="context_precision", points="all",
                        title="Context Precision Distribution")
    fig_box_cr = px.box(retrieval_df, x="experiment", y="context_recall", points="all",
                        title="Context Recall Distribution")

    return fig_radar, fig_bar, [fig_box_cp, fig_box_cr], summary_stats


def visualize_generation_results(generation_df):
    """Charts for generation-focused metrics (with boxplots)"""
    summary_stats = generation_df.groupby("experiment").agg({
        "answer_relevancy": "mean",
        "faithfulness": "mean",
        "answer_correctness": "mean"
    }).round(3).reset_index()

    metrics = ["answer_relevancy", "faithfulness", "answer_correctness"]

    # Radar chart (mean values)
    fig_radar = go.Figure()
    for _, row in summary_stats.iterrows():
        fig_radar.add_trace(go.Scatterpolar(
            r=[row[m] for m in metrics],
            theta=["Answer Relevancy", "Faithfulness", "Answer Correctness"],
            fill="toself",
            name=row["experiment"]
        ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title="Generation Component Metrics (Mean)"
    )

    # Bar charts (mean values)
    fig_bar = make_subplots(rows=1, cols=3, subplot_titles=["Answer Relevancy", "Faithfulness", "Answer Correctness"])
    for i, metric in enumerate(metrics):
        fig_bar.add_trace(
            go.Bar(x=summary_stats["experiment"], y=summary_stats[metric], showlegend=False),
            row=1, col=i+1
        )
    fig_bar.update_layout(height=500, title="Generation Metrics Comparison (Mean)")

    # Boxplots (distribution across questions)
    fig_box_rel = px.box(generation_df, x="experiment", y="answer_relevancy", points="all",
                         title="Answer Relevancy Distribution")
    fig_box_faith = px.box(generation_df, x="experiment", y="faithfulness", points="all",
                           title="Faithfulness Distribution")
    fig_box_corr = px.box(generation_df, x="experiment", y="answer_correctness", points="all",
                          title="Answer Correctness Distribution")

    return fig_radar, fig_bar, [fig_box_rel, fig_box_faith, fig_box_corr], summary_stats

def show_per_question_results(df, component="retrieval"):
    """Display raw per-question results with filtering options"""
    st.markdown(f"### 🔍 Detailed {component.capitalize()} Results (Per Question)")

    # Filtering options
    experiments = df["experiment"].unique().tolist()
    selected_exps = st.multiselect("Select experiments:", experiments, default=experiments)

    filtered_df = df[df["experiment"].isin(selected_exps)]

    if component == "retrieval":
        cols = ["question", "experiment", "context_precision", "context_recall", "context", "ground_truth"]
    else:
        cols = ["question", "experiment", "answer_relevancy", "faithfulness", "answer_correctness", "answer", "context", "ground_truth"]

    st.dataframe(filtered_df[cols], use_container_width=True)

    return filtered_df

def visualize_embedding_robustness(output_dir="embedding_ablation_results", difficulty="normal"):
    """
    Compare embedding model performance for a single difficulty level
    (uses CSVs generated by evaluate_embedding_models which include the difficulty tag).
    """
    # Look for files matching the chosen difficulty first
    all_files = [f for f in os.listdir(output_dir) if f.endswith(".csv")]
    if not all_files:
        st.warning("No CSV results found. Run the embedding ablation study first.")
        return

    # Prefer files that include the difficulty suffix: ..._{difficulty}.csv
    matched_files = [f for f in all_files if f.endswith(f"_{difficulty}.csv")]

    # If no difficulty-tagged files found, fall back to any CSVs but warn
    if not matched_files:
        st.warning(f"No CSVs with difficulty='{difficulty}' found. Trying non-tagged CSVs as fallback.")
        matched_files = all_files  # fallback; may include other difficulties

    dfs = []
    for file in matched_files:
        path = os.path.join(output_dir, file)
        if not os.path.exists(path):
            continue
        try:
            df = pd.read_csv(path)
        except Exception as e:
            st.warning(f"Skipping {file} due to read error: {e}")
            continue

        # If the CSV contains difficulty column, ensure it matches the selected one (or mark)
        if "difficulty" not in df.columns:
            # try to infer difficulty from filename if present, else mark as selected difficulty
            inferred = "unknown"
            if f"_{difficulty}.csv" in file:
                inferred = difficulty
            df["difficulty"] = inferred

        # Ensure embedding_model column exists (derive from filename if necessary)
        if "embedding_model" not in df.columns:
            model_name = file.replace("retrieval_ablation_", "").replace(f"_{difficulty}.csv", "").replace(".csv", "")
            df["embedding_model"] = model_name

        dfs.append(df)

    if not dfs:
        st.warning("No valid CSVs could be loaded for the selected difficulty.")
        return

    combined = pd.concat(dfs, ignore_index=True)

    # Filter by difficulty if the CSVs had difficulty tags
    if "difficulty" in combined.columns:
        combined_filtered = combined[combined["difficulty"] == difficulty]
        if combined_filtered.empty:
            # If none matches exactly, fall back to combined (already warned above)
            combined_filtered = combined
    else:
        combined_filtered = combined

    summary = (
        combined_filtered.groupby(["embedding_model", "difficulty"])
        [["context_precision", "context_recall"]]
        .mean()
        .reset_index()
    )

    if summary.empty:
        st.warning("No summary data available for the selected difficulty.")
        return

    for metric in ["context_precision", "context_recall"]:
        fig = go.Figure()
        for model in summary["embedding_model"].unique():
            subset = summary[summary["embedding_model"] == model]
            if subset.empty:
                continue
            fig.add_trace(go.Bar(
                x=subset["difficulty"],
                y=subset[metric],
                name=model,
                text=subset[metric].round(3),
                textposition="auto"
            ))

        fig.update_layout(
            title=f"Embedding Model Performance ({difficulty.capitalize()}): {metric.replace('_', ' ').title()}",
            barmode="group",
            xaxis_title="Difficulty",
            yaxis_title="Score",
            yaxis=dict(range=[0, 1]),
            legend_title="Model"
        )
        st.plotly_chart(fig, use_container_width=True)

def render_research_page():
    """Render the research/ablation study page"""
    
    st.title("🔬 RAG System Research Dashboard")
    st.markdown("Systematic evaluation and ablation study of the crop disease detection RAG system")
    
    # Initialize session state for results
    if 'ablation_results' not in st.session_state:
        st.session_state['ablation_results'] = None
    
    tabs = st.tabs(["Ablation Study", "Model Comparison", "Error Analysis", "Export Results"])
    
    with tabs[0]:
        st.header("🧪 Ablation Study")
        st.write("This systematically evaluates different components of the RAG system.")
        
        col1, col2 = st.columns(2)
        with col1:
            max_questions = st.number_input("Number of test questions per experiment", 
                                          min_value=5, max_value=50, value=20)
        with col2:
            selected_model_research = st.selectbox(
                "Select Model for Experiments",
                list(SUPPORTED_MODELS.keys()),
                key="research_model_select"
            )
        
        if st.button("🚀 Start Ablation Study", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            with st.spinner("Running ablation study..."):
                try:
                    retrieval_df, generation_df = asyncio.run(run_ablation_study(progress_bar, status_text, max_questions))

                    if retrieval_df is not None and generation_df is not None:
                        st.success("✅ Ablation study completed!")

                        # Retrieval results
                        fig_radar_r, fig_bar_r, fig_boxes_r, stats_r = visualize_retrieval_results(retrieval_df)
                        st.subheader("📊 Retrieval Component Results")
                        r_tab1, r_tab2, r_tab3 = st.tabs(["Radar Chart", "Bar Charts", "Boxplots"])
                        with r_tab1:
                            st.plotly_chart(fig_radar_r, use_container_width=True)
                        with r_tab2:
                            st.plotly_chart(fig_bar_r, use_container_width=True)
                        with r_tab3:
                            for fig in fig_boxes_r:
                                st.plotly_chart(fig, use_container_width=True)
                        st.dataframe(stats_r, use_container_width=True)

                        # Generation results
                        fig_radar_g, fig_bar_g, fig_boxes_g, stats_g = visualize_generation_results(generation_df)
                        st.subheader("📊 Generation Component Results")
                        g_tab1, g_tab2, g_tab3 = st.tabs(["Radar Chart", "Bar Charts", "Boxplots"])
                        with g_tab1:
                            st.plotly_chart(fig_radar_g, use_container_width=True)
                        with g_tab2:
                            st.plotly_chart(fig_bar_g, use_container_width=True)
                        with g_tab3:
                            for fig in fig_boxes_g:
                                st.plotly_chart(fig, use_container_width=True)
                        st.dataframe(stats_g, use_container_width=True)
                        
                        st.success("✅ Ablation study completed!")

                        # Retrieval raw results
                        st.subheader("📋 Retrieval Per-Question Results")
                        show_per_question_results(retrieval_df, component="retrieval")

                        # Generation raw results
                        st.subheader("📋 Generation Per-Question Results")
                        show_per_question_results(generation_df, component="generation")
                    
                except Exception as e:
                    st.error(f"❌ Error running ablation study: {str(e)}")
                    st.exception(e)

    with tabs[1]:
        st.header("Model Comparison")
        st.write("Compare different LLM models on the same test dataset.")
        
        selected_models = st.multiselect(
            "Select models to compare",
            list(SUPPORTED_MODELS.keys()),
            default=list(SUPPORTED_MODELS.keys())[:2]
        )

        num_questions_comp = st.number_input("Number of questions for comparison", 
                                           min_value=5, max_value=30, value=10)
        
        if selected_models and st.button("🔍 Run Model Comparison"):
            st.info("Model comparison functionality can be extended here...")
            progress_bar_comp = st.progress(0)
            status_text_comp = st.empty()
            
            with st.spinner("Comparing models..."):
                # Create a simplified comparison focusing on generation quality
                test_cases = create_test_dataset(limit=num_questions_comp, difficulty="hard")
                
                comparison_results = []
                total_comparisons = len(selected_models) * len(test_cases)
                current_progress_comp = 0
                
                for model_name in selected_models:
                    status_text_comp.text(f"Testing model: {model_name}")
                    
                    for test_case in test_cases:
                        try:
                            # Generate response with current model
                            response = asyncio.run(generate_groq_response(
                                test_case["question"], 
                                model_name=SUPPORTED_MODELS[model_name]["name"]
                            ))
                            
                            # Evaluate
                            evaluator = LocalMetricsEvaluator()
                            comparison_results.append({
                                "model": model_name,
                                "question": test_case["question"],
                                "answer": response,
                                "ground_truth": test_case["ground_truth"],
                                "disease": test_case["disease"],
                                "answer_relevancy": evaluator.evaluate_answer_relevancy(test_case["question"], response),
                                "answer_correctness": evaluator.evaluate_answer_correctness(response, test_case["ground_truth"])
                            })
                            
                            current_progress_comp += 1
                            progress_bar_comp.progress(current_progress_comp / total_comparisons)
                            
                        except Exception as e:
                            st.error(f"Error testing {model_name}: {e}")
                            continue
                
                if comparison_results:
                    comp_df = pd.DataFrame(comparison_results)
                    
                    # Summary by model
                    model_summary = comp_df.groupby('model').agg({
                        'answer_relevancy': 'mean',
                        'answer_correctness': 'mean'
                    }).round(3)
                    
                    st.subheader("📊 Model Performance Summary")
                    st.dataframe(model_summary, use_container_width=True)
                    
                    # Visualization
                    fig_model_comp = px.bar(
                        model_summary.reset_index(), 
                        x='model', 
                        y=['answer_relevancy', 'answer_correctness'],
                        title="Model Performance Comparison",
                        barmode='group'
                    )
                    st.plotly_chart(fig_model_comp, use_container_width=True)
                    
                    # Store results
                    st.session_state['model_comparison_results'] = comp_df
        
    with tabs[2]:
        st.header("Error Analysis")
        st.write("Analyze failure cases and performance patterns.")
        
        if st.session_state['ablation_results'] is not None:
            results_df = st.session_state['ablation_results']
            
            # Find worst performing cases
            st.subheader("Worst Performing Cases")
            worst_cases = results_df.nsmallest(10, 'answer_correctness')[['question', 'answer', 'ground_truth', 'experiment', 'answer_correctness']]
            st.dataframe(worst_cases, use_container_width=True)
            
            # Performance by experiment
            st.subheader("Performance Distribution")
            fig_box = px.box(results_df, x='experiment', y='answer_correctness', 
                           title="Answer Correctness Distribution by Experiment")
            st.plotly_chart(fig_box, use_container_width=True)
        else:
            st.info("Run an ablation study first to see error analysis.")

    with tabs[3]:
        st.header("Export Results")
        st.write("Export results for research papers and further analysis.")
        
        if st.session_state['ablation_results'] is not None:
            results_df = st.session_state['ablation_results']
            
            # Generate summary report
            report = f"""
# RAG System Ablation Study Report

**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Total Experiments:** {len(results_df['experiment'].unique())}
**Total Test Cases:** {len(results_df)}

## Summary Statistics

{results_df.groupby('experiment').agg({
    'answer_relevancy': ['mean', 'std'],
    'faithfulness': ['mean', 'std'],
    'answer_correctness': ['mean', 'std'],
    'context_precision': ['mean', 'std'],
    'context_recall': ['mean', 'std']
}).round(3).to_string()}

## Best Performing Configurations

- **Best Answer Relevancy:** {results_df.groupby('experiment')['answer_relevancy'].mean().idxmax()}
- **Best Faithfulness:** {results_df.groupby('experiment')['faithfulness'].mean().idxmax()}  
- **Best Answer Correctness:** {results_df.groupby('experiment')['answer_correctness'].mean().idxmax()}

## Recommendations

Based on the ablation study results, we recommend...
[Add your analysis here]
            """
            
            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    label="📄 Download Report (Markdown)",
                    data=report,
                    file_name=f"ablation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                    mime="text/markdown"
                )
            
            with col2:
                csv_data = results_df.to_csv(index=False)
                st.download_button(
                    label="📊 Download Data (CSV)",
                    data=csv_data,
                    file_name=f"ablation_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
        else:
            st.info("No results available for export. Run an ablation study first.")

    render_embedding_ablation_section(qdrant_client=client, documents=load_documents())#, test_cases=create_test_dataset(limit=20, difficulty="normal"))


# Database setup
conn = sqlite3.connect('users.db')
c = conn.cursor()
c.execute('''CREATE TABLE IF NOT EXISTS users
             (id INTEGER PRIMARY KEY AUTOINCREMENT,
              username TEXT UNIQUE,
              password_hash TEXT)''')
conn.commit()

# Password hashing and verification
def hash_password(password):
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt())

def verify_password(password, hashed_password):
    return bcrypt.checkpw(password.encode(), hashed_password)

# Add a user
def add_user(username, password):
    # Check if username already exists
    c.execute("SELECT id FROM users WHERE username = ?", (username,))
    result = c.fetchone()

    if result:
        return False  # Username already exists

    # Hash the password and insert the new user
    password_hash = hash_password(password)
    c.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)",
              (username, password_hash))
    conn.commit()

    return True

# Verify a user
def verify_user(username, password):
    c.execute("SELECT password_hash FROM users WHERE username = ?", (username,))
    result = c.fetchone()
    if result:
        return verify_password(password, result[0])
    return False

# Login and logout
def login(username, password):
    if not username or not password:
        st.error("Username and password are required.")
        return False
    if verify_user(username, password):
        st.session_state['authenticated'] = True
        st.session_state['username'] = username
        st.session_state['last_activity'] = time.time()
        return True
    st.error("Invalid username or password.")
    return False

def logout():
    st.session_state['authenticated'] = False
    st.session_state['username'] = None

# Add this at the top of your file
def local_css():
    st.markdown("""
        <style>
        .stButton>button {
            width: 100%;
            border-radius: 5px;
            height: 3em;
            margin-top: 10px;
        }
        
        .auth-container {
            max-width: 400px;
            margin: auto;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            background-color: white;
        }
        
        .auth-title {
            text-align: center;
            font-size: 24px;
            margin-bottom: 20px;
            color: #1f1f1f;
        }
        
        .auth-subtitle {
            text-align: center;
            font-size: 16px;
            margin-bottom: 20px;
            color: #666;
        }
        
        .hero-section {
            text-align: center;
            padding: 40px 20px;
            background: linear-gradient(to right, #4f46e5, #3b82f6);
            color: white;
            margin-bottom: 30px;
        }
        
        .feature-container {
            max-width: 1200px;
            margin: auto;
            padding: 20px;
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-bottom: 40px;
        }
        
        .feature-card {
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }

        .feature-card:hover {
            transform: scale(1.05);
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        }

        .feature-title {
            color: #1f1f1f;
            font-size: 18px;
            margin-bottom: 10px;
            font-weight: bold;
        }
        
        .feature-text {
            color: #666;
            font-size: 14px;
        }
        
        .divider {
            text-align: center;
            margin: 20px 0;
            position: relative;
        }
        
        .divider:before {
            content: "";
            position: absolute;
            top: 50%;
            left: 0;
            right: 0;
            height: 1px;
            background-color: #e0e0e0;
            z-index: -1;
        }
        
        .divider span {
            background-color: white;
            padding: 0 10px;
            color: #666;
            font-size: 14px;
        }

        @keyframes typing {
            0% {
                width: 0;
            }
            50% {
                width: 100%;
            }
            60% {
                width: 100%;
            }
            100% {
                width: 0;
            }
        }

        @keyframes blink {
            50% {
                border-color: transparent;
            }
        }

        .hero-title{
            display: inline-block;
            font-size: 2.5em;
            white-space: nowrap;
            overflow: hidden;
            border-right: 2px solid white;
            width: 0;
            animation: typing 6s steps(40, end) infinite, blink 0.5s step-end infinite;
        }

        .hero-section {
            text-align: center;
            padding: 40px 20px;
            background: linear-gradient(45deg, #4f46e5, #3b82f6);
            background-size: 300% 300%;
            animation: gradientShift 8s ease infinite;
            color: white;
            margin-bottom: 30px;
            opacity: 0;
            animation: fadeIn 2s ease-in-out forwards;
        }

        @keyframes fadeIn {
            from {
                opacity: 0;
            }
            to {
                opacity: 1;
            }
        }

        @keyframes gradientShift {
            0% {
                background-position: 0% 50%;
            }
            50% {
                background-position: 100% 50%;
            }
            100% {
                background-position: 0% 50%;
            }
        }

        /*.feature-container {
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 20px;
            position: relative;
            width: 100%;
            height: 300px;
            animation: rotate 20s linear infinite; /* Rotate the container */
        }

        .feature-card {
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
            transition: transform 0.3s ease, box-shadow 0.3s ease;
            flex-shrink: 0;
            width: 250px;
        }

        .feature-card:hover {
            transform: scale(1.1);
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        }

        @keyframes rotate {
            from {
                transform: rotate(0deg);
            }
            to {
                transform: rotate(-360deg);
            }
        */}

        /*.feature-container {
            display: flex;
            justify-content: center;
            align-items: center;
            overflow: hidden;
            position: relative;
            width: 100%;
            height: 300px;
        }

        .feature-track {
            display: flex;
            animation: circularMove 15s linear infinite;
        }

        .feature-card {
            flex: 0 0 300px; /* Fixed width for each card */
            margin: 0 20px;
            background: white;
            color: #333; /* Text color */
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
            text-align: center; /* Center-align the text */
            overflow: hidden; /* Prevent overflow issues */
        }

        .feature-card h3 {
            font-size: 1.2em;
            margin-bottom: 10px;
            text-align: center;
        }

        .feature-card p {
            font-size: 0.9em;
            line-height: 1.4;
            text-align: center;
            font-weight: bold;
        }


        .feature-card:hover {
            transform: scale(1.1);
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        }

        @keyframes circularMove {
            0% {
                transform: translateX(0);
            }
            100% {
                transform: translateX(-100%);
            }
        */}
        .feature-container {
            display: flex;
            justify-content: center;
            align-items: center;
            height: 400px;
            perspective: 1000px;
            perspective-origin: 50% 50%;
            background: linear-gradient(to bottom, #1e293b, #0f172a); /* Dark blue gradient background */
            overflow: hidden;
            position: relative;
            padding: 40px 0;
        }

        .feature-track {
            position: relative;
            width: 100%;
            height: 100%;
            display: flex;
            transform-style: preserve-3d;
            animation: carousel 15s linear infinite;
        }

        .feature-card {
            position: absolute;
            width: 300px;
            padding: 50px;
            background: white;
            border-radius: 15px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3); /* Enhanced shadow for better contrast */
            backface-visibility: hidden;
            transform-origin: center center;
            transition: all 0.5s ease;
        }

        .feature-card h3 {
            color: #1e293b;
            font-size: 1.5em;
            margin-bottom: 1rem;
            font-weight: bold;
        }

        .feature-card p {
            color: #475569;
            line-height: 1.6;
        }

        /* Position and animate cards */
        .feature-card:nth-child(1) {
            transform: rotateY(0deg) translateZ(400px) translateX(0px);
        }

        .feature-card:nth-child(2) {
            transform: rotateY(60deg) translateZ(400px) translateX(0px);
        }

        .feature-card:nth-child(3) {
            transform: rotateY(120deg) translateZ(400px) translateX(0px);
        }

        .feature-card:nth-child(4) {
            transform: rotateY(180deg) translateZ(400px) translateX(0px);
        }

        .feature-card:nth-child(5) {
            transform: rotateY(240deg) translateZ(400px) translateX(0px);
        }

        .feature-card:nth-child(6) {
            transform: rotateY(300deg) translateZ(400px) translateX(0px);
        }

        @keyframes carousel {
            0% {
                transform: translateZ(-400px) rotateY(0deg);
            }
            100% {
                transform: translateZ(-400px) rotateY(-360deg);
            }
        }

        /* Enhanced hover effect with glow */
        .feature-card:hover {
            transform: scale(1.1) translateZ(450px);
            box-shadow: 0 8px 30px rgba(255, 255, 255, 0.1); /* Glowing effect */
            z-index: 1;
        }

        /* Gradient overlays for depth effect */
        .feature-container::before,
        .feature-container::after {
            content: '';
            position: absolute;
            width: 100%;
            height: 100px;
            z-index: 2;
            pointer-events: none;
        }

        .feature-container::before {
            top: 0;
            background: linear-gradient(to bottom, #1e293b, rgba(30, 41, 59, 0));
        }

        .feature-container::after {
            bottom: 0;
            background: linear-gradient(to top, #1e293b, rgba(30, 41, 59, 0));
        </style>
    """, unsafe_allow_html=True)

# Check session expiry
if 'authenticated' in st.session_state and st.session_state['authenticated']:
    if time.time() - st.session_state['last_activity'] > 1800:  # 30 minutes
        logout()
        st.rerun()
    st.session_state['last_activity'] = time.time()

# Initialize session state for registration form visibility
if 'show_register_form' not in st.session_state:
    st.session_state['show_register_form'] = False

# Replace your login/registration section with this:
if 'authenticated' not in st.session_state or not st.session_state['authenticated']:
    local_css()
    
    # Landing page hero section
    st.markdown("""
        <div class="hero-section">
            <h1 class="hero-title" style="font-size: 2.5em; margin-bottom: 20px;">Crop Disease Detection System</h1>
            <p style="font-size: 1.2em; max-width: 800px; margin: 0 auto;">
                An advanced AI-powered system that helps farmers and agricultural experts identify and manage crop diseases effectively
            </p>
        </div>

    """, unsafe_allow_html=True)
    
    # Features section using Streamlit columns
    st.subheader("Key Features")
    col1, col2, col3 = st.columns(3)

    st.markdown("""
        <div class="feature-container">
            <div class="feature-track">
                <div class="feature-card">
                    <h3>🔍 Instant Detection</h3>
                    <p>Upload images of your crops and get immediate disease detection results using state-of-the-art AI technology.</p>
                </div>
                <div class="feature-card">
                    <h3>💡 Expert Analysis</h3>
                    <p>Receive detailed analysis and recommendations from our plant pathology expert system.</p>
                </div>
                <div class="feature-card">
                    <h3>📊 Detailed Reports</h3>
                    <p>Generate comprehensive reports with treatment recommendations and preventive measures.</p>
                </div>
                <div class="feature-card">
                    <h3>🔍 Instant Detection</h3>
                    <p>Upload images of your crops and get immediate disease detection results using state-of-the-art AI technology.</p>
                </div>
                <div class="feature-card">
                    <h3>💡 Expert Analysis</h3>
                    <p>Receive detailed analysis and recommendations from our plant pathology expert system.</p>
                </div>
                <div class="feature-card">
                    <h3>📊 Detailed Reports</h3>
                    <p>Generate comprehensive reports with treatment recommendations and preventive measures.</p>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Crop carousel section
    st.markdown("""
        <div class="crop-carousel-container">
            <div class="crop-carousel-track">
                <div class="crop-card">
                    <img src="https://github.com/ROBERT-ADDO-ASANTE-DARKO/AI-powered-crop-disease-detection/blob/main/images/b034333ddcc732299d45abf753f3fa71f6ff48ffa3338bfecd615bc2.jpg?raw=true" alt="Crop 1">
                    <h4>Corn Leaf Blight</h4>
                    <p>Corn leaf blight is a fungal disease caused primarily by Exserohilum turcicum (Northern corn leaf blight) and Bipolaris maydis (Southern corn leaf blight).</p>
                </div>
                <div class="crop-card">
                    <img src="https://github.com/ROBERT-ADDO-ASANTE-DARKO/AI-powered-crop-disease-detection/blob/main/images/apple.jpg?raw=true" alt="Crop 2">
                    <h4>Apple Scab Leaf</h4>
                    <p>Apple scab is a fungal disease caused by Venturia inaequalis. It primarily affects apple and crabapple trees.</p>
                </div>
                <div class="crop-card">
                    <img src="https://github.com/ROBERT-ADDO-ASANTE-DARKO/AI-powered-crop-disease-detection/blob/main/images/tomato.jpg?raw=true" alt="Crop 3">
                    <h4>Tomato Leaf Late Blight</h4>
                    <p>Late blight of tomato is caused by the oomycete pathogen Phytophthora infestans. It is characterized by dark, water-soaked lesions on leaves, stems, and fruit.</p>
                </div>
                <div class="crop-card">
                    <img src="https://github.com/ROBERT-ADDO-ASANTE-DARKO/AI-powered-crop-disease-detection/blob/main/images/918d1d7a3dda5ce8fbdabf92e5bf38f104efd129ee09adcc6d1ad46c.jpg?raw=true" alt="Crop 4">
                    <h4>Tomato Leaf Yellow Virus</h4>
                    <p>Tomato leaf yellow virus (often referred to as Tomato yellow leaf curl virus, or TYLCV) is a viral disease transmitted by whiteflies. It causes yellowing and curling of tomato leaves.</p>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
        <style>
        .crop-carousel-container {
            width: 100%;
            max-width: 800px;
            margin: auto;
            overflow: hidden;
            position: relative;
        }

        .crop-carousel-track {
            display: flex;
            animation: moveLeft 20s linear infinite; /* Move right to left */
        }

        .crop-card {
            flex: 0 0 300px;
            margin: 0 20px;
            background: white;
            color: #333;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
            text-align: center;
            overflow: hidden;
        }

        .crop-card img {
            width: 100%;
            height: 150px;
            object-fit: cover;
            border-radius: 10px;
            margin-bottom: 10px;
        }

        .crop-card h4 {
            font-size: 1.2em;
            margin: 10px 0;
        }

        .crop-card p {
            font-size: 0.9em;
            line-height: 1.4;
            color: #555;
        }

        @keyframes moveLeft {
            0% {
                transform: translateX(100%);
            }
            100% {
                transform: translateX(-100%);
            }
        }
        </style>
        """, unsafe_allow_html=True)
   
    
    # Add some spacing
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Authentication container
    st.markdown('<div class="auth-container">', unsafe_allow_html=True)

    # Initialize password reset state
    if 'show_reset_form' not in st.session_state:
        st.session_state['show_reset_form'] = False

    # Update password function
    def update_password(username, new_password):
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        
        # Check if username exists
        c.execute("SELECT id FROM users WHERE username = ?", (username,))
        if not c.fetchone():
            return False
        
        # Update password
        password_hash = bcrypt.hashpw(new_password.encode(), bcrypt.gensalt())
        c.execute("UPDATE users SET password_hash = ? WHERE username = ?", 
                (password_hash, username))
        conn.commit()
        conn.close()
        return True


    # Update the authentication container section
if not st.session_state.get('authenticated', False):
    st.markdown('<div class="auth-container">', unsafe_allow_html=True)
    
    # Reset Password Form
    if st.session_state.get('show_reset_form', False):
        st.markdown('<h1 class="auth-title">Reset Password</h1>', unsafe_allow_html=True)
        st.markdown('<p class="auth-subtitle">Enter your username and new password</p>', unsafe_allow_html=True)
        
        with st.form("reset_form"):
            username = st.text_input("Username")
            new_password = st.text_input("New Password", type="password")
            confirm_password = st.text_input("Confirm Password", type="password")
            submit = st.form_submit_button("Reset Password")
            
            if submit:
                if not username or not new_password or not confirm_password:
                    st.error("All fields are required.")
                elif new_password != confirm_password:
                    st.error("Passwords do not match.")
                elif update_password(username, new_password):
                    st.success("Password updated successfully!")
                    st.session_state['show_reset_form'] = False
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error("Username not found.")
        
        if st.button("Back to Login"):
            st.session_state['show_reset_form'] = False
            st.rerun()
    
    # Registration Form
    elif st.session_state.get('show_register_form', False):
        st.markdown('<h1 class="auth-title">Create Account</h1>', unsafe_allow_html=True)
        st.markdown('<p class="auth-subtitle">Sign up to get started</p>', unsafe_allow_html=True)
        
        with st.form("register_form"):
            new_username = st.text_input("Username")
            new_password = st.text_input("Password", type="password")
            submit_button = st.form_submit_button("Create Account")
            
            if submit_button:
                if new_username and new_password:
                    if add_user(new_username, new_password):
                        st.success("Account created successfully!")
                        st.session_state['show_register_form'] = False
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error("Username already exists.")
                else:
                    st.error("Username and password are required.")
        
        st.markdown('<div class="divider"><span>OR</span></div>', unsafe_allow_html=True)
        if st.button("Back to Login"):
            st.session_state['show_register_form'] = False
            st.rerun()
    
    # Login Form (default)
    else:
        st.markdown('<h1 class="auth-title">Welcome Back</h1>', unsafe_allow_html=True)
        st.markdown('<p class="auth-subtitle">Sign in to your account</p>', unsafe_allow_html=True)
        
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            cols = st.columns([1, 1])
            submit_button = cols[0].form_submit_button("Sign In")
            forgot_password = cols[1].form_submit_button("Forgot Password?")
            
            if submit_button:
                if login(username, password):
                    st.success("Logged in successfully!")
                    time.sleep(1)
                    st.rerun()
            elif forgot_password:
                st.session_state['show_reset_form'] = True
                st.rerun()
        
        st.markdown('<div class="divider"><span>OR</span></div>', unsafe_allow_html=True)
        if st.button("Create New Account"):
            st.session_state['show_register_form'] = True
            st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Update the footer section (replace the existing footer with this)
    st.markdown("""
    <div style="background: linear-gradient(to right, #1e293b, #334155); color: white; padding: 40px 0; margin-top: 40px;">
        <div style="max-width: 1200px; margin: auto; padding: 0 20px;">
            <div style="display: flex; flex-wrap: wrap; justify-content: space-between; gap: 40px;">
                <!-- About Section -->
                <div style="flex: 1; min-width: 250px;">
                    <h3 style="color: #60a5fa; font-size: 1.5em; margin-bottom: 20px;">About Our Platform</h3>
                    <p style="color: #e2e8f0; line-height: 1.6; margin-bottom: 20px;">
                        Our AI-powered platform revolutionizes crop disease detection and management. 
                        We combine cutting-edge technology with agricultural expertise to protect your crops 
                        and maximize your yield.
                    </p>
                </div>
    <div style="flex: 1; min-width: 250px;">
                    <h3 style="color: #60a5fa; font-size: 1.5em; margin-bottom: 20px;">Key Features</h3>
                    <ul style="list-style: none; padding: 0; color: #e2e8f0;">
                        <li style="margin-bottom: 10px; display: flex; align-items: center;">
                            <span style="color: #60a5fa; margin-right: 10px;">✓</span> Real-time Disease Detection
                        </li>
                        <li style="margin-bottom: 10px; display: flex; align-items: center;">
                            <span style="color: #60a5fa; margin-right: 10px;">✓</span> Multi-language Support
                        </li>
                        <li style="margin-bottom: 10px; display: flex; align-items: center;">
                            <span style="color: #60a5fa; margin-right: 10px;">✓</span> Expert Analysis Reports
                        </li>
                        <li style="margin-bottom: 10px; display: flex; align-items: center;">
                            <span style="color: #60a5fa; margin-right: 10px;">✓</span> Treatment Recommendations
                        </li>
                    </ul>
                </div>
    <div style="flex: 1; min-width: 250px;">
                    <h3 style="color: #60a5fa; font-size: 1.5em; margin-bottom: 20px;">Contact Us</h3>
                    <p style="color: #e2e8f0; line-height: 1.6; margin-bottom: 10px;">
                        <span style="color: #60a5fa;">Email:</span> support@crophealth.ai
                    </p>
                    <p style="color: #e2e8f0; line-height: 1.6; margin-bottom: 20px;">
                        <span style="color: #60a5fa;">Phone:</span> +1 (234) 567-8900
                    </p>
                    <div style="display: flex; gap: 15px; margin-top: 20px;">
                        <a href="#" style="color: #60a5fa; text-decoration: none; font-size: 1.2em;">
                            <span>📱</span>
                        </a>
                        <a href="#" style="color: #60a5fa; text-decoration: none; font-size: 1.2em;">
                            <span>💬</span>
                        </a>
                        <a href="#" style="color: #60a5fa; text-decoration: none; font-size: 1.2em;">
                            <span>📨</span>
                        </a>
                    </div>
                </div>
            </div>
            <div style="border-top: 1px solid #4b5563; margin-top: 40px; padding-top: 20px; text-align: center;">
                <p style="color: #e2e8f0; font-size: 0.9em;">
                    © 2025 Crop Disease Detection System. All rights reserved.
                </p>
                <div style="margin-top: 10px;">
                    <a href="#" style="color: #e2e8f0; text-decoration: none; margin: 0 10px; font-size: 0.9em;">Privacy Policy</a>
                    <a href="#" style="color: #e2e8f0; text-decoration: none; margin: 0 10px; font-size: 0.9em;">Terms of Service</a>
                    <a href="#" style="color: #e2e8f0; text-decoration: none; margin: 0 10px; font-size: 0.9em;">FAQ</a>
                </div>
            </div>
        </div>
    </div>
""", unsafe_allow_html=True)
    
    st.stop()

# Update database schema to include comments
def setup_feedback_db():
    conn = sqlite3.connect('customer_feedback.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS customer_feedback
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  question TEXT,
                  response TEXT,
                  feedback_type TEXT,
                  comment_type TEXT,
                  custom_comment TEXT,
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    conn.commit()
    return conn, c

def save_feedback(question, response, feedback_type, comment_type=None, custom_comment=None):
    conn, c = setup_feedback_db()
    try:
        c.execute("""INSERT INTO customer_feedback 
                    (question, response, feedback_type, comment_type, custom_comment) 
                    VALUES (?, ?, ?, ?, ?)""",
                  (question, response, feedback_type, comment_type, custom_comment))
        conn.commit()
        return True
    except Exception as e:
        st.error(f"Error saving feedback: {e}")
        return False
    finally:
        conn.close()

# Update the conversation display section
def display_feedback_buttons(file_id, index, question, response):
    # Suggested comments
    SUGGESTED_COMMENTS = [
        "Inaccurate information",
        "Unclear explanation",
        "Missing details",
        "Not relevant to question",
        "Technical error",
        "Other"
    ]
    
    # Initialize session state for feedback if it doesn't exist
    if f"feedback_{file_id}_{index}" not in st.session_state:
        st.session_state[f"feedback_{file_id}_{index}"] = {
            "feedback_type": None,  # Stores "👍" or "👎"
            "comment": None,        # Stores the user's comment
            "submitted": False      # Tracks whether feedback has been submitted
        }
    
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("👍", key=f"helpful_{file_id}_{index}"):
            # Save positive feedback immediately
            save_feedback(question, response, "👍")
            st.success("Feedback saved!")
            # Update session state to indicate feedback has been submitted
            st.session_state[f"feedback_{file_id}_{index}"]["submitted"] = True
            return
        
    with col2:
        if st.button("👎", key=f"not_helpful_{file_id}_{index}"):
            # Store the feedback type in session state
            st.session_state[f"feedback_{file_id}_{index}"]["feedback_type"] = "👎"
        
        # Check if feedback_type is "👎" before showing the comment input field
        if st.session_state[f"feedback_{file_id}_{index}"].get("feedback_type") == "👎":
            # Display suggested comments in a dropdown menu
            selected_comment = st.selectbox(
                "What was the issue?",
                options=SUGGESTED_COMMENTS,
                key=f"suggested_comment_{file_id}_{index}"
            )
            
            # If the user selects "Other", allow them to provide a custom comment
            custom_comment = None
            if selected_comment == "Other":
                custom_comment = st.text_area(
                    "Please describe the issue:",
                    key=f"custom_comment_{file_id}_{index}"
                )
            
            # Submit Feedback button
            if st.button("Submit Feedback", key=f"submit_{file_id}_{index}"):
                # Save feedback to the database
                save_feedback(
                    question,
                    response,
                    st.session_state[f"feedback_{file_id}_{index}"]["feedback_type"],
                    custom_comment if selected_comment == "Other" else selected_comment
                )
                st.success("Thank you for your feedback!")
                # Update session state to indicate feedback has been submitted
                st.session_state[f"feedback_{file_id}_{index}"]["submitted"] = True
                return

def retrieve_relevant_documents(query, detected_diseases, top_k=3):
    """
    Retrieve relevant documents based on the user's query and detected diseases.
    """
    # Combine the user's query with the detected diseases
    combined_query = f"{query} {', '.join(detected_diseases)}"
    
    # Generate embeddings for the combined query
    query_embedding = embedding_model.encode(combined_query)
    
    # Search the Qdrant database - get more results than needed
    search_result = client.search(
        collection_name=collection_name,
        query_vector=query_embedding.tolist(),
        limit=top_k * 3  # Get more results to filter
    )
    
    # Prioritize crawled content over manual content
    crawled_content = []
    manual_content = []
    
    for hit in search_result:
        if "crawled_web_content" in hit.payload.get("source", ""):
            crawled_content.append(hit.payload)
        else:
            manual_content.append(hit.payload)

    # Return crawled content first, then manual content as fallback
    if len(crawled_content) >= top_k:
        return crawled_content[:top_k]
    elif crawled_content:
        return crawled_content + manual_content[:top_k - len(crawled_content)]
    else:
        return manual_content[:top_k]

def get_reference_answer(disease_name):
    """
    Retrieve the reference answer (cause, symptoms, and treatment) for a specific disease from the SQLite database.
    """
    conn = sqlite3.connect('./db/disease_knowledge_base.db')  # Replace with your database path
    c = conn.cursor()

    disease_name = clean_disease_name(disease_name)
    
    # Query the database for cause, symptoms, and treatment
    c.execute("SELECT cause, symptoms, treatment FROM diseases WHERE name = ?", (disease_name,))
    result = c.fetchone()
    
    conn.close()
    
    if result:
        # Format the result into a structured response
        cause, symptoms, treatment = result
        reference_answer = (
            f"Cause: {cause}\n"
            f"Symptoms: {symptoms}\n"
            f"Treatment: {treatment}"
        )
        return reference_answer  # Return the formatted reference answer
    else:
        return None  # Return None if no matching disease is found

def get_reference_answer_from_crawled(disease_name):
    """
    Retrieve the reference answer from CRAWLED content for a specific disease.
    """
    try:
        conn = sqlite3.connect('crawled_knowledge.db')  # Use crawled database
        c = conn.cursor()
        
        # Query the crawled content database
        c.execute("""
            SELECT content_type, content 
            FROM disease_content 
            WHERE disease_name = ? 
            ORDER BY confidence_score DESC
        """, (disease_name,))
        
        results = c.fetchall()
        conn.close()
        
        if results:
            # Organize by content type
            content_by_type = {}
            for content_type, content in results:
                if content_type not in content_by_type:
                    content_by_type[content_type] = []
                content_by_type[content_type].append(content)
            
            # Format the reference answer
            reference_parts = []
            for content_type in ['symptoms', 'causes', 'treatment', 'prevention']:
                if content_type in content_by_type:
                    content_list = content_by_type[content_type]
                    # Use the highest confidence content for each type
                    reference_parts.append(f"{content_type.capitalize()}: {content_list[0]}")
            
            return "\n\n".join(reference_parts) if reference_parts else None
        else:
            return None
            
    except Exception as e:
        st.error(f"Error retrieving crawled reference: {e}")
        return None

def filter_relevant_chunks(chunks, detected_diseases):
    """
    Filter retrieved chunks to include only those relevant to the detected diseases.
    
    Args:
        chunks (list): List of retrieved chunks (each chunk is a dictionary with a "text" key).
        detected_diseases (list): List of detected disease names.
    
    Returns:
        list: Filtered list of chunks relevant to the detected diseases.
    """
    filtered_chunks = []
    for chunk in chunks:
        # Check if the chunk text contains any of the detected diseases
        if any(disease.lower() in chunk["text"].lower() for disease in detected_diseases):
            filtered_chunks.append(chunk)
    return filtered_chunks

async def generate_rag_response(query, conversation_history=None, reference_answer=None):
    """
    Generate a response using RAG and evaluate it using RAGAS metrics.
    """
    # Retrieve relevant chunks
    relevant_chunks = retrieve_relevant_documents(query, detected_classes)
    
    # Filter the retrieved chunks to include only those relevant to the detected diseases
    filtered_chunks = filter_relevant_chunks(relevant_chunks, detected_classes)
    
    # Build context from filtered chunks
    context = "\n".join([chunk["text"] for chunk in filtered_chunks])
    
    # Generate response using Ollama
    response = await generate_groq_response(
        f"Context: {context}\n\nQuestion: {query}",
        model_name=selected_model,
        conversation_history=conversation_history
    )
    
    # Evaluate using the new local implementation
    ragas_result = evaluate_ragas(query, response, context, reference_answer)

    # Evaluate the generation-only system
    generation_only_result = evaluate_generation_only(query, reference_answer)

    print("Full RAG System Results:")
    print(f"Answer Relevancy: {ragas_result['answer_relevancy']:.2f}")
    print(f"Faithfulness: {ragas_result['faithfulness']:.2f}")
    print(f"Answer Correctness: {ragas_result['answer_correctness']:.2f}")
    print(f"Context Precision: {ragas_result['context_precision']:.2f}")
    print(f"Context Recall: {ragas_result['context_recall']:.2f}")

    print("Generation-Only System Results:")
    print(f"Answer Relevancy: {generation_only_result['answer_relevancy']:.2f}")
    print(f"Faithfulness: {generation_only_result['faithfulness']:.2f}")
    if generation_only_result['answer_correctness'] is not None:
        print(f"Answer Correctness: {generation_only_result['answer_correctness']:.2f}")
    else:
        print("Answer Correctness: N/A (No reference answer provided)")
    
    # Display metrics
    st.markdown(format_evaluation_results(ragas_result))
    
    return response, filtered_chunks, ragas_result

def generate_answer_without_retrieval(query, model_name="llama2"):
    """
    Generate an answer using only the LLM (no retrieval).
    """
    response = asyncio.run(generate_groq_response(query, model_name=model_name))
    return response

def evaluate_generation_only(query, reference_answer=None):
    """
    Evaluate the generation-only system using RAGAS metrics.
    """
    # Generate answer without retrieval
    response = generate_answer_without_retrieval(query)
    
    # Evaluate metrics that don't require context
    evaluator = LocalMetricsEvaluator()
    answer_relevancy = evaluator.evaluate_answer_relevancy(query, response)
    faithfulness = 1.0  # No context to compare, assume perfect faithfulness
    
    # Evaluate answer correctness only if reference_answer is provided
    answer_correctness = None
    if reference_answer:
        answer_correctness = evaluator.evaluate_answer_correctness(response, reference_answer)
    
    print("Answer Relevancy:", answer_relevancy)

    return {
        "answer_relevancy": answer_relevancy,
        "faithfulness": faithfulness,
        "answer_correctness": answer_correctness
    }

class LocalMetricsEvaluator:
    def __init__(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.embeddings = SentenceTransformer(embedding_model)
    
    def calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        # Calculate embeddings
        emb1 = self.embeddings.encode(text1)
        emb2 = self.embeddings.encode(text2)
        
        # Calculate cosine similarity
        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        return float(similarity)
    
    def evaluate_answer_relevancy(self, question: str, answer: str) -> float:
        return self.calculate_semantic_similarity(question, answer)
    
    def evaluate_faithfulness(self, answer: str, context: str) -> float:
        return self.calculate_semantic_similarity(answer, context)
    
    def evaluate_answer_correctness(self, answer: str, reference: str) -> float:
        return self.calculate_semantic_similarity(answer, reference)
    
    def evaluate_context_precision(self, question: str, context: str) -> float:
        return self.calculate_semantic_similarity(question, context)

    def evaluate_context_recall(self, question: str, retrieved_context: str, reference: str) -> float:
        """
        Evaluate context recall by comparing the retrieved context to the ground truth context.
        
        Args:
            question (str): The user's question.
            retrieved_context (str): The context retrieved by the RAG system.
            ground_truth_context (str): The ground truth context (relevant information).
        
        Returns:
            float: A score between 0 and 1, representing how well the retrieved context covers the ground truth context.
        """
        # Calculate embeddings for the retrieved context and ground truth context
        retrieved_embedding = self.embeddings.encode(retrieved_context)
        ground_truth_embedding = self.embeddings.encode(reference)
        
        # Calculate cosine similarity between the retrieved context and ground truth context
        recall_score = np.dot(retrieved_embedding, ground_truth_embedding) / (
            np.linalg.norm(retrieved_embedding) * np.linalg.norm(ground_truth_embedding)
        )
        return float(recall_score)

def evaluate_ragas(query: str, response: str, context: str, reference_answer: str = None):
    """
    Evaluate the RAG system using local embeddings instead of OpenAI.
    
    Args:
        query (str): The user's question
        response (str): The generated response
        context (str): The context used to generate the response
        reference_answer (str, optional): Ground truth answer
    
    Returns:
        dict: Dictionary containing evaluation metrics
    """
    # Initialize evaluator
    evaluator = LocalMetricsEvaluator()
    
    # If no reference answer is provided, use the response
    if reference_answer is None:
        reference_answer = response
    
    # Calculate metrics
    metrics = {
        "answer_relevancy": evaluator.evaluate_answer_relevancy(query, response),
        "faithfulness": evaluator.evaluate_faithfulness(response, context),
        "answer_correctness": evaluator.evaluate_answer_correctness(response, reference_answer),
        "context_precision": evaluator.evaluate_context_precision(query, context),
        "context_recall": evaluator.evaluate_context_recall(query, context, reference_answer)
    }
    
    return metrics

def format_evaluation_results(metrics: Dict[str, float]) -> str:
    """Format the evaluation results for display"""
    return "\n".join([
        f"📊 RAGAS Evaluation Results:",
        f"• Answer Relevancy: {metrics['answer_relevancy']:.3f}",
        f"• Faithfulness: {metrics['faithfulness']:.3f}",
        f"• Answer Correctness: {metrics['answer_correctness']:.3f}",
        f"• Context Precision: {metrics['context_precision']:.3f}",
        f"• Context Recall: {metrics['context_recall']:.3f}"
    ])

# Model configuration
SUPPORTED_MODELS = {
    #"deepseek-r1-distill-llama-70b": {
    #    "name": "deepseek-r1-distill-llama-70b",
    #    "system_prompt": "You are a helpful plant pathology expert assistant.",
    #    "supports_vision": False
    #},
    "qwen/qwen3-32b": {
        "name": "qwen/qwen3-32b",
        "system_prompt": "You are a helpful plant pathology expert assistant.",
        "supports_vision": False
    },
    #"gemma2-9b-it": {
    #    "name": "gemma2-9b-it",
    #    "system_prompt": "You are a helpful plant pathology expert assistant.",
    #    "supports_vision": False
    #},
    "llama-3.1-8b-instant": {
        "name": "llama-3.1-8b-instant",
        "system_prompt": "You are a helpful plant pathology expert assistant.",
        "supports_vision": False
    },
    "llama-3.3-70b-versatile": {
        "name": "llama-3.3-70b-versatile",
        "system_prompt": "You are a helpful plant pathology expert assistant.",
        "supports_vision": False
    },
    "meta-llama/llama-4-maverick-17b-128e-instruct": {
        "name": "meta-llama/llama-4-maverick-17b-128e-instruct",
        "system_prompt": "You are a helpful plant pathology expert assistant.",
        "supports_vision": False
    },
    "openai/gpt-oss-20b": {
        "name": "openai/gpt-oss-20b",
        "system_prompt": "You are a helpful plant pathology expert assistant.",
        "supports_vision": False
    }
}

# Initialize session state for conversation history if it doesn't exist
if 'conversation_history' not in st.session_state:
    st.session_state.conversation_history = {}

# Load YOLOv8 model
yolo_model = YOLO("./model/plantdoc_model_yolov8.pt")

def preprocess_image(image, target_size=(224, 224)):
    """
    Preprocess the image for vision-capable models.
    """
    image = Image.fromarray(image)
    image = image.resize(target_size)
    return image

def text_to_speech(text, voice="af_heart", language="en"):
    """Convert text to speech using Kokoro TTS with local voice files."""
    try:
        # Initialize Kokoro pipeline
        pipeline = KPipeline(lang_code="a")  # 'a' for American English, 'b' for British

        # Ensure selected voice exists
        voice_path = os.path.join(VOICES_DIR, f"{voice}.pt")
        print(f"Loading voice file: {voice_path}")  # Debugging step
        if not os.path.exists(voice_path):
            raise FileNotFoundError(f"Voice file '{voice_path}' not found. Please check your Kokoro directory.")

        # Generate speech
        generator = pipeline(text, voice=voice, speed=1, split_pattern=r"\n+")

        audio_data = []
        for _, _, audio in generator:
            audio_data.extend(audio)

        audio_array = np.array(audio_data, dtype=np.float32)

        # Save to a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
            sf.write(temp_audio.name, audio_array, 24000)

            # Read the audio file
            with open(temp_audio.name, 'rb') as audio_file:
                audio_bytes = audio_file.read()

            os.unlink(temp_audio.name)  # Clean up temp file

        return audio_bytes

    except FileNotFoundError as e:
        st.error(f"Error: {str(e)}")
        return None
    except Exception as e:
        st.error(f"Error generating speech: {str(e)}")
        return None
    
async def generate_rag_response_general(query, conversation_history=None):
    """
    Generate a response using RAG for general questions (no specific detected diseases)
    """
    # Retrieve relevant chunks based on the query
    relevant_chunks = retrieve_relevant_documents(query, [], top_k=5)  # Empty disease list for general queries
    
    # Build context from retrieved chunks
    context = "\n".join([chunk["text"] for chunk in relevant_chunks])
    
    # Create a more general prompt for consultation
    consultation_prompt = f"""As an expert plant pathologist and agricultural consultant, please provide a comprehensive answer to the following question about crop diseases and plant health.

Context from knowledge base:
{context}

Question: {query}

Please provide a detailed, practical response that includes:
1. Direct answer to the question
2. Relevant scientific background
3. Practical recommendations
4. Prevention strategies (if applicable)
5. When to seek professional help (if applicable)

Make your response accessible to farmers and agricultural practitioners while maintaining scientific accuracy."""
    
    # Generate response
    selected_model_name = SUPPORTED_MODELS[st.session_state.get('selected_model', 'llama-3.1-8b-instant')]["name"]
    response = await generate_groq_response(
        consultation_prompt,
        model_name=selected_model_name,
        conversation_history=conversation_history
    )
    
    # Evaluate using local metrics (simplified for general consultation)
    evaluator = LocalMetricsEvaluator()
    ragas_result = {
        "answer_relevancy": evaluator.evaluate_answer_relevancy(query, response),
        "faithfulness": evaluator.evaluate_faithfulness(response, context),
        "answer_correctness": 0.8,  # Placeholder since we don't have ground truth for general questions
        "context_precision": evaluator.evaluate_context_precision(query, context),
        "context_recall": 0.8  # Placeholder
    }
    
    return response, relevant_chunks, ragas_result

async def generate_groq_response(prompt, model_name="mixtral-8x7b-32768", conversation_history=None):
    try:
        # Build the messages array
        messages = [
            {"role": "system", "content": "You are a helpful plant pathology expert assistant."}
        ]
        
        # Add conversation history
        if conversation_history:
            for entry in conversation_history:
                if len(entry) >= 2:  # Handle tuples with 2 or 3 values
                    question, response = entry[:2]
                    messages.extend([
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": response}
                    ])
        
        # Add the current prompt
        messages.append({"role": "user", "content": prompt})
        
        # Generate response using Groq
        response = groq_client.chat.completions.create(
            model=model_name,
            messages=messages
        )
        
        return response.choices[0].message.content
    
    except Exception as e:
        return f"Error connecting to Groq: {str(e)}"

def generate_improved_description(detected_classes, class_names, user_text, image_details=None, conversation_history=None):
    """
    Generate a more detailed and contextual description using Ollama
    """
    detected_objects = [class_names[cls] for cls in detected_classes]
    
    # Create base context about detected diseases
    disease_context = f"Detected diseases: {', '.join(detected_objects)}"
    
    # Different prompt structure for initial vs. follow-up questions
    if not conversation_history:
        base_prompt = f"""As an expert plant pathologist, analyze the following crop diseases detected in the provided image: {', '.join(detected_objects)}.

For each detected disease, provide a structured analysis following this format:

1. Disease Name: [Name]
   - Pathogen: [Causative organism]
   - Severity Level: [Based on visual symptoms]
   - Key Symptoms:
     * [Symptom 1]
     * [Symptom 2]
   - Economic Impact:
     * [Brief description of potential crop losses]
   - Treatment Options:
     * Immediate actions: [Short-term solutions]
     * Long-term management: [Preventive measures]
   - Environmental Conditions:
     * Favorable conditions for disease development
     * Risk factors

2. Recommendations:
   - Immediate Steps:
     * [Action items for immediate control]
   - Prevention Strategy:
     * [Long-term prevention measures]
   - Monitoring Protocol:
     * [What to watch for]

Initial Question/Context: {user_text if user_text else "Provide a general analysis"}
"""
    else:
        base_prompt = f"""Context: {disease_context}

Previous conversation context has been provided above. Please address the following follow-up question while maintaining consistency with previous responses:

{user_text}

Provide a detailed response that builds upon the previous context and specifically addresses this question."""

    # Get the selected model from session state or default to llama2
    selected_model = st.session_state.get('selected_model', 'llama2')
    
    return asyncio.run(generate_groq_response(
        base_prompt, 
        model_name=selected_model,
        conversation_history=conversation_history,
        #image_data=image_details.get("image_data") if image_details else None
    ))

def inference(image):
    """
    Enhanced inference function with confidence scores and bounding box information
    """
    results = yolo_model(image, conf=0.4)
    infer = np.zeros(image.shape, dtype=np.uint8)
    classes = dict()
    names_infer = []
    confidence_scores = []
    bounding_boxes = []

    for r in results:
        infer = r.plot()
        classes = r.names
        names_infer = r.boxes.cls.tolist()
        confidence_scores = r.boxes.conf.tolist()
        bounding_boxes = r.boxes.xyxy.tolist()
    
    return infer, names_infer, classes, confidence_scores, bounding_boxes

# Streamlit application
if 'authenticated' in st.session_state and st.session_state['authenticated']:
    # Check if we should show the knowledge expansion page
    if st.session_state.get('show_expansion_page', False):
        render_knowledge_expansion_page()
        st.stop()  # Prevent the rest of the app from rendering
    
    # Check which page to show
    st.sidebar.markdown("---")
    st.sidebar.header("🔬 Research Tools")
    
    page_selection = st.sidebar.radio(
        "Navigate to:",
        ["🏠 Main App", "🔬 Research Dashboard", "🌐 Knowledge Expansion"],
        index=0
    )
    
    if page_selection == "🔬 Research Dashboard":
        render_research_page()
        st.stop()
    elif page_selection == "🌐 Knowledge Expansion":
        render_knowledge_expansion_page()
        st.stop()

    # Your existing main app code
    st.title("Interactive Crop Disease Detection and Analysis🌾🌿🥬☘️")
    st.write(f"Welcome, {st.session_state['username']}!😊")
    
    # Logout button
    if st.button("Logout"):
        logout()
        st.rerun()

# Add sidebar for configuration
with st.sidebar:
    st.header("Settings")
    selected_model = st.selectbox(
        "Select LLM Model",
        list(SUPPORTED_MODELS.keys()),
        help="Choose the Ollama model to use for analysis"
    )
    # Store the selected model in session state
    st.session_state['selected_model'] = selected_model
    
    if SUPPORTED_MODELS[selected_model]["supports_vision"]:
        st.info("This model supports vision capabilities and can analyze images directly.")

    # Add knowledge expansion controls
    add_knowledge_expansion_sidebar()
    
    confidence_threshold = st.slider("Detection Confidence Threshold", 0.0, 1.0, 0.4)
    show_confidence = st.checkbox("Show Confidence Scores", value=True)
    show_bbox = st.checkbox("Show Bounding Boxes", value=True)
    
    # TTS Settings
    # Path to your Kokoro repository
    KOKORO_DIR = "./Kokoro-82M"
    VOICES_DIR = os.path.join(KOKORO_DIR, "voices")

    # Automatically list available voices
    available_voices = [f.replace(".pt", "") for f in os.listdir(VOICES_DIR) if f.endswith(".pt")]

    # Ensure there are voices available
    if not available_voices:
        available_voices = ["af_heart"]  # Default fallback voice if directory is empty

    # Streamlit voice selection dropdown
    selected_voice = st.sidebar.selectbox("Choose a Voice", available_voices, index=0)
    
    # Add option to clear conversation history
    if st.button("Clear All Conversations"):
        st.session_state.conversation_history = {}
        st.success("Conversation history cleared!")

# Initialize translator
translator = Translator()

# Language selection
language = st.selectbox(
    "Select Language",
    options=['en', 'es', 'fr', 'de', 'ak', 'gaa', 'ee'],  # Add more languages as needed
    format_func=lambda x: {
        'en': 'English',
        'es': 'Spanish',
        'fr': 'French',
        'de': 'German',
        'ak': 'Twi',
        'gaa': 'Ga',
        'ee': 'Ewe'
    }[x],
    help="Select your preferred language"
)

tab1, tab2 = st.tabs(["🖼️ Image Analysis", "💬 General Consultation"])

with tab1:
    st.header("Image-Based Disease Detection")
    st.write("Upload images of your crops to detect diseases and get specific analysis.")
    
    # Main content - Image upload and analysis
    uploaded_files = st.file_uploader("Upload images for disease detection", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

    if uploaded_files:
        for uploaded_file in uploaded_files:
            file_id = uploaded_file.name
            
            # Initialize conversation history for this image if it doesn't exist
            if file_id not in st.session_state.conversation_history:
                st.session_state.conversation_history[file_id] = []
            
            st.subheader(f"Analysis for {file_id}")
            
            # Create columns for side-by-side display
            col1, col2 = st.columns(2)
            
            # Process image
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, 1)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Display original image
            with col1:
                st.subheader("Original Image")
                st.image(image)
            
            # Process and display results
            with st.spinner("Processing image..."):
                infer_image, classes_in_image, classes_in_dataset, confidences, boxes = inference(image)
            
            with col2:
                st.subheader("Detected Diseases")
                st.image(infer_image)
            
            # Display detection details
            if show_confidence:
                st.subheader("Detection Details")
                for cls, conf in zip(classes_in_image, confidences):
                    st.write(f"- {classes_in_dataset[cls]}: {conf:.2%} confidence")

            # Extract detected disease names
            detected_classes = [classes_in_dataset[cls] for cls in classes_in_image]
            
            if detected_classes:
                # Display clear disease information with emphasis
                st.success(f"🎯 **Detected Diseases:** {', '.join(detected_classes)}")
                
                # Add quick action buttons for common questions
                st.subheader("💡 Quick Questions About Detected Diseases")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    if st.button("🩺 Treatment Options", key=f"treatment_{file_id}", help="Get treatment recommendations"):
                        st.session_state[f"question_{file_id}"] = "What treatments are recommended for these diseases?"
                with col2:
                    if st.button("🔍 Symptoms Info", key=f"symptoms_{file_id}", help="Learn about symptoms"):
                        st.session_state[f"question_{file_id}"] = "What symptoms should I look for with these diseases?"
                with col3:
                    if st.button("🛡️ Prevention", key=f"prevention_{file_id}", help="Prevention strategies"):
                        st.session_state[f"question_{file_id}"] = "How can I prevent these diseases from spreading?"
                with col4:
                    if st.button("🔬 Causes", key=f"causes_{file_id}", help="Understand disease causes"):
                        st.session_state[f"question_{file_id}"] = "What causes these diseases and what conditions favor them?"

                # Add disease-specific context to the question input
                st.info(f"💡 Your questions will automatically focus on: {', '.join(detected_classes)}")
            else:
                st.warning("No diseases detected in this image. Try another image or adjust the confidence threshold.")

            # Display conversation history for this image
            if st.session_state.conversation_history[file_id]:
                st.subheader("Conversation History")
                for i, entry in enumerate(st.session_state.conversation_history[file_id]):
                    question, response = entry[:2]
                    
                    with st.expander(f"Q{i+1}: {question[:50]}...", expanded=False):
                        st.write("**Question:**", question)
                        st.write("**Response:**", response)
                        
                        # Display feedback buttons and handle comment collection
                        display_feedback_buttons(file_id, i, question, response)
                        
                        # Audio playback option
                        if st.button("🔊 Listen", key=f"listen_history_{file_id}_{i}"):
                            with st.spinner("Generating audio..."):
                                audio_bytes = text_to_speech(response, voice=selected_voice)
                                if audio_bytes:
                                    st.audio(audio_bytes, format="audio/wav")
                        
            # User input for questions about the detected diseases
            st.subheader("Ask Questions About Detected Diseases")
            user_text = st.text_area(
                "Enter your question about the detected diseases:",
                placeholder="Example: What are the best treatment options for these diseases? What preventive measures should I take?",
                key=f"question_{file_id}"
            )
            
            # In your image analysis section, replace the question processing:
            if st.button("Get Analysis", key=f"analyze_{file_id}"):
                with st.spinner(f"Generating analysis using {selected_model}..."):
                    # Extract detected disease names
                    detected_classes = [classes_in_dataset[cls] for cls in classes_in_image]
                    
                    # AUTO-APPEND DETECTED DISEASES TO THE QUERY
                    if user_text and detected_classes:
                        # Enhance the query with disease context
                        enhanced_query = f"{user_text} regarding {', '.join(detected_classes)}"
                        st.info(f"Enhanced query: {enhanced_query}")
                    else:
                        enhanced_query = user_text
                    
                    # Translate enhanced query
                    translated_input = asyncio.run(translator.translate(enhanced_query, dest='en')).text
                    st.write(f"Translated Input (to English): {translated_input}")

                    # Rest of your processing remains the same...
                    reference_answers = []
                    for disease_name in detected_classes:
                        reference_answer = get_reference_answer(disease_name)
                        if reference_answer:
                            reference_answers.append(reference_answer)
                    
                    reference_answer = "\n".join(reference_answers) if reference_answers else None

                    response, relevant_chunks, ragas_result = asyncio.run(generate_rag_response(
                        translated_input,  # Now includes disease context
                        st.session_state.conversation_history[file_id],
                        reference_answer
                    ))
                    print("Response:", response)

                    if response is None:
                        st.error("Failed to generate a response. Please try again.")
                        response = "No response generated."

                    # Move the translate function call here
                    if response:
                        try:
                            translated_response = asyncio.run(translator.translate(response, dest=language)).text
                        except Exception as e:
                            st.error(f"Translation failed: {e}")
                            translated_response = response  # Fallback to the original response
                    else:
                        translated_response = response

                    st.session_state.conversation_history[file_id].append((user_text, translated_response, None))

                    # Display the response and evaluation metrics
                    #st.markdown("### Relevant Information")
                    #for chunk in relevant_chunks:
                    #    st.write(f"- **Chunk {chunk['chunk_number']}**: {chunk['text']}")
                    # Display the response and evaluation metrics
                    st.markdown("### Relevant Information from Knowledge Base")
                    for i, chunk in enumerate(relevant_chunks):
                        source_type = "🌐 Web Source" if chunk.get("source") == "crawled_web_content" else "📄 Manual Source"
                        st.write(f"**{source_type} {i+1}:** {chunk['text']}")
                        
                        # Show source URL if available
                        if "source_url" in chunk and chunk["source_url"]:
                            st.caption(f"Source: {chunk['source_url']}")
                        
                        # Show when it was crawled if available
                        if "crawl_timestamp" in chunk and chunk["crawl_timestamp"]:
                            st.caption(f"Crawled: {chunk['crawl_timestamp']}")
                        
                        st.markdown("---")

                    st.markdown(response)
                    
                    # Add audio playback option for the latest response
                    col1, col2 = st.columns([1, 4])
                    with col1:
                        if st.button("🔊 Listen", key=f"listen_latest_{file_id}"):
                            with st.spinner("Generating audio..."):
                                audio_bytes = text_to_speech(response, language)
                                if audio_bytes:
                                    st.audio(audio_bytes, format='audio/mp3')

with tab2:
    st.header("General Disease Consultation")
    st.write("Ask questions about crop diseases without uploading images. Get expert advice on plant pathology topics.")
    
    # Initialize general consultation history
    if 'general_consultation' not in st.session_state.conversation_history:
        st.session_state.conversation_history['general_consultation'] = []
    
    # Disease selection helper
    st.subheader("🎯 Quick Disease Lookup")
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Get list of diseases from database for quick selection
        try:
            conn = sqlite3.connect('./db/disease_knowledge_base.db')
            c = conn.cursor()
            c.execute("SELECT DISTINCT name FROM diseases ORDER BY name")
            available_diseases = [clean_disease_name(row[0]) for row in c.fetchall()]
            conn.close()
        except:
            available_diseases = ["Corn Leaf Blight", "Apple Scab", "Tomato Late Blight", "Wheat Rust"]
        
        selected_disease = st.selectbox(
            "Select a specific disease for quick information:",
            [""] + available_diseases,
            help="Choose a disease to get instant information about it"
        )
    
    with col2:
        if selected_disease and st.button("Get Disease Info", key="quick_disease_info"):
            with st.spinner("Retrieving disease information..."):
                quick_query = f"Tell me about {selected_disease} - its causes, symptoms, and treatment options."
                
                # Generate response using RAG
                response, relevant_chunks, ragas_result = asyncio.run(generate_rag_response_general(
                    quick_query,
                    st.session_state.conversation_history['general_consultation']
                ))
                
                # Translate if needed
                if language != 'en':
                    try:
                        translated_response = translator.translate(response, dest=language).text
                    except:
                        translated_response = response
                else:
                    translated_response = response
                
                # Add to conversation history
                st.session_state.conversation_history['general_consultation'].append((quick_query, translated_response))
                
                st.markdown("### Disease Information")
                st.markdown(translated_response)
                
                # Audio option
                if st.button("🔊 Listen to Response", key="listen_quick_disease"):
                    with st.spinner("Generating audio..."):
                        audio_bytes = text_to_speech(translated_response, voice=selected_voice)
                        if audio_bytes:
                            st.audio(audio_bytes, format="audio/wav")
    
    # General question input
    st.subheader("💡 Ask Any Question About Crop Diseases")
    
    # Provide example questions
    example_questions = [
        # Apple
        "What are the symptoms of apple scab on leaves and fruit?",
        "How can I prevent apple rust in orchards with nearby juniper trees?",

        # Bell Pepper
        "What does bell pepper bacterial leaf spot look like?",
        "Which cultural practices help manage leaf spot in bell pepper crops?",

        # Corn
        "What are the first signs of gray leaf spot on corn leaves?",
        "How can farmers manage corn leaf blight effectively?",
        "Which fungicides are most effective against corn rust disease?",

        # Potato
        "How can I differentiate potato early blight from late blight symptoms?",
        "What resistant potato varieties help reduce late blight infections?",

        # Squash
        "What are the typical symptoms of powdery mildew on squash leaves?",
        "How can farmers reduce powdery mildew risk in squash fields?",

        # Tomato
        "What are the early symptoms of tomato early blight?",
        "How does tomato septoria leaf spot differ from bacterial spot?",
        "What practices help prevent late blight in tomato crops?",
        "What does tomato mosaic virus infection look like on leaves?",
        "Which insect management methods reduce tomato yellow leaf curl virus?",
        "How can I recognize tomato leaf mold in the field?",
        "What are the best ways to control two-spotted spider mites on tomato plants?",

        # Grape
        "What do black rot lesions look like on grape leaves and fruit?",
        "Which vineyard practices help control grape black rot effectively?",
    ]
    
    with st.expander("💡 Example Questions", expanded=False):
        for i, example in enumerate(example_questions):
            if st.button(example, key=f"example_{i}"):
                st.session_state[f"general_question_input"] = example
    
    general_question = st.text_area(
        "Enter your question about crop diseases, plant pathology, or agricultural practices:",
        placeholder="Example: What are the most effective organic methods to control powdery mildew in grapes?",
        key="general_question_input",
        height=100
    )
    
    # Topic categories for better organization
    st.subheader("🏷️ Question Categories")
    col1, col2, col3 = st.columns(3)
    
    # Define callback functions
    def set_treatment_question():
        st.session_state.general_question_input = "What are the most effective treatment options for fungal plant diseases?"

    def set_identification_question():
        st.session_state.general_question_input = "How can I identify different types of plant diseases based on symptoms?"

    def set_prevention_question():
        st.session_state.general_question_input = "What preventive measures can I take to protect my crops from diseases?"

    # Then modify your button calls:
    with col1:
        st.button("🦠 Disease Identification", key="cat_identification", on_click=set_identification_question)

    with col2:
        st.button("💊 Treatment Options", key="cat_treatment", on_click=set_treatment_question)

    with col3:
        st.button("🛡️ Prevention Methods", key="cat_prevention", on_click=set_prevention_question)
    
    if st.button("Get Expert Answer", key="general_analyze", type="primary"):
        if general_question.strip():
            with st.spinner(f"Consulting plant pathology expert using {selected_model}..."):
                # Translate user input if needed
                if language != 'en':
                    try:
                        translated_input = translator.translate(general_question, dest='en').text
                        st.info(f"Translated to English: {translated_input}")
                    except:
                        translated_input = general_question
                else:
                    translated_input = general_question

                # Generate response using RAG for general consultation
                response, relevant_chunks, ragas_result = asyncio.run(generate_rag_response_general(
                    translated_input,
                    st.session_state.conversation_history['general_consultation']
                ))

                if response:
                    # Translate response back to user's language
                    if language != 'en':
                        try:
                            translated_response = translator.translate(response, dest=language).text
                        except Exception as e:
                            st.error(f"Translation failed: {e}")
                            translated_response = response
                    else:
                        translated_response = response

                    # Add to conversation history
                    st.session_state.conversation_history['general_consultation'].append((general_question, translated_response))

                    # Display response
                    st.markdown("### Expert Response")
                    st.markdown(translated_response)
                    
                    # Show relevant sources if available
                    if relevant_chunks:
                        with st.expander("📚 Information Sources", expanded=False):
                            for i, chunk in enumerate(relevant_chunks[:3]):  # Show top 3 sources
                                st.write(f"**Source {i+1}:** {chunk['text'][:200]}...")

                    # Audio playback option
                    col1, col2 = st.columns([1, 4])
                    with col1:
                        if st.button("🔊 Listen", key="listen_general_latest"):
                            with st.spinner("Generating audio..."):
                                audio_bytes = text_to_speech(translated_response, voice=selected_voice)
                                if audio_bytes:
                                    st.audio(audio_bytes, format="audio/wav")
                else:
                    st.error("Failed to generate a response. Please try again.")
        else:
            st.warning("Please enter a question before submitting.")

    # Display general consultation history
    if st.session_state.conversation_history['general_consultation']:
        st.subheader("📝 Consultation History")
        for i, entry in enumerate(st.session_state.conversation_history['general_consultation']):
            question, response = entry[:2]
            
            with st.expander(f"Q{i+1}: {question[:60]}...", expanded=False):
                st.write("**Question:**", question)
                st.write("**Response:**", response)
                
                # Feedback buttons for general consultation
                display_feedback_buttons('general_consultation', i, question, response)
                
                # Audio playback for history
                if st.button("🔊 Listen", key=f"listen_general_history_{i}"):
                    with st.spinner("Generating audio..."):
                        audio_bytes = text_to_speech(response, voice=selected_voice)
                        if audio_bytes:
                            st.audio(audio_bytes, format="audio/wav")

    # Export general consultation
    if st.session_state.conversation_history['general_consultation']:
        if st.button("📄 Export Consultation", key="export_general"):
            consultation_text = f"""
# General Crop Disease Consultation Report

## Consultation Information
- Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- Language: {language}
- Model Used: {selected_model}

## Consultation History
"""
            
            for i, entry in enumerate(st.session_state.conversation_history['general_consultation']):
                question, response = entry[:2]
                consultation_text += f"\n### Question {i+1}:\n{question}\n\n### Expert Response {i+1}:\n{response}\n\n---\n"
            
            st.download_button(
                label="📥 Download Consultation Report",
                data=consultation_text,
                file_name=f"crop_disease_consultation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                mime="text/markdown",
                key="download_general"
            )

# Add a footer with clear instructions
st.markdown("""
---
### How to Use
1. Upload one or more images of crops with potential diseases
2. View the detected diseases and their confidence scores
3. Ask questions about the diseases, treatments, or prevention
4. Use the 🔊 Listen button to hear the responses
5. View previous questions and answers in the conversation history
6. Export the entire conversation for future reference
7. Use the sidebar to adjust settings or clear conversation history
""")