import streamlit as st
import json
import os
from datetime import datetime
import threading
import queue
import time

# Page config
st.set_page_config(
    page_title="Embedding Fine-tuning Studio",
    page_icon="🎯",
    layout="wide"
)

# Initialize session state
if 'saved_models' not in st.session_state:
    st.session_state.saved_models = []
if 'training_log' not in st.session_state:
    st.session_state.training_log = ""
if 'is_training' not in st.session_state:
    st.session_state.is_training = False
if 'training_progress' not in st.session_state:
    st.session_state.training_progress = 0.0
if 'current_epoch' not in st.session_state:
    st.session_state.current_epoch = 0
if 'log_queue' not in st.session_state:
    st.session_state.log_queue = queue.Queue()

# Available models
AVAILABLE_MODELS = {
    'all-mpnet-base-v2': {'name': 'MPNet Base v2', 'size': '420M params'},
    'all-MiniLM-L6-v2': {'name': 'MiniLM L6 v2', 'size': '80M params'},
    'all-MiniLM-L12-v2': {'name': 'MiniLM L12 v2', 'size': '120M params'},
    'paraphrase-multilingual-mpnet-base-v2': {'name': 'Multilingual MPNet', 'size': '420M params'},
    'msmarco-distilbert-base-v4': {'name': 'DistilBERT MSMARCO', 'size': '250M params'},
}


def train_model_thread(dataset_path, model_name, save_path, batch_size, epochs, 
                       learning_rate, warmup_ratio, log_queue):
    """Background thread for actual model training"""
    try:
        from sentence_transformers import SentenceTransformer, InputExample, losses
        from torch.utils.data import DataLoader
        import torch
        
        # Load dataset
        log_queue.put(f"📄 Loading dataset: {dataset_path}\n")
        with open(dataset_path, "r") as f:
            data = json.load(f)
        
        examples = [
            InputExample(
                texts=[item["query"], item["passage"]],
                label=float(item["label"])
            )
            for item in data
        ]
        
        log_queue.put(f"✓ Loaded {len(examples)} training examples\n")
        
        # Load model
        log_queue.put(f"🔵 Loading model: sentence-transformers/{model_name}\n")
        model = SentenceTransformer(f"sentence-transformers/{model_name}")
        
        # Prepare training
        train_dataloader = DataLoader(examples, shuffle=True, batch_size=batch_size)
        train_loss = losses.CosineSimilarityLoss(model)
        
        warmup_steps = int(len(train_dataloader) * epochs * warmup_ratio)
        log_queue.put(f"🚀 Starting training for {epochs} epochs...\n")
        log_queue.put(f"   Warmup steps: {warmup_steps}\n")
        log_queue.put(f"   Total batches per epoch: {len(train_dataloader)}\n\n")
        
        # Custom callback for progress tracking
        class ProgressCallback:
            def __init__(self, log_queue, total_steps):
                self.log_queue = log_queue
                self.total_steps = total_steps
                self.current_step = 0
            
            def __call__(self, score, epoch, steps):
                self.current_step += 1
                progress = (self.current_step / self.total_steps) * 100
                if steps % 10 == 0 or steps == 1:
                    self.log_queue.put({
                        'type': 'progress',
                        'epoch': epoch,
                        'step': steps,
                        'progress': progress,
                        'loss': score if score else 'N/A'
                    })
        
        total_steps = len(train_dataloader) * epochs
        callback = ProgressCallback(log_queue, total_steps)
        
        # Train model
        model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=epochs,
            warmup_steps=warmup_steps,
            optimizer_params={'lr': learning_rate},
            show_progress_bar=True,
            output_path=save_path,
            save_best_model=True,
            checkpoint_save_steps=len(train_dataloader),
            checkpoint_save_total_limit=2
        )
        
        # Save final model
        log_queue.put(f"\n💾 Saving model to: {save_path}\n")
        model.save(save_path)
        
        log_queue.put({"type": "complete", "save_path": save_path})
        log_queue.put("🎉 Training complete!\n")
        
    except Exception as e:
        log_queue.put({"type": "error", "message": str(e)})
        log_queue.put(f"❌ Error: {str(e)}\n")


def generate_unique_save_path(base_name, model_name):
    """Generate unique directory name with timestamp"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_short = model_name.split('-')[0]  # e.g., 'all' from 'all-mpnet-base-v2'
    return f"./models/{base_name}_{model_short}_{timestamp}"


# Header
st.title("🎯 Embedding Fine-tuning Studio")
st.markdown("**Real training** with sentence-transformers - each model saves to unique directory")
st.divider()

# Layout
col1, col2 = st.columns([2, 1])

with col1:
    # Model Selection
    st.header("📊 Model Selection")
    
    model_options = [f"{v['name']} ({v['size']})" for k, v in AVAILABLE_MODELS.items()]
    model_keys = list(AVAILABLE_MODELS.keys())
    
    selected_model_idx = st.radio(
        "Choose a base model:",
        range(len(model_options)),
        format_func=lambda x: model_options[x],
        key="model_radio",
        disabled=st.session_state.is_training
    )
    selected_model = model_keys[selected_model_idx]
    
    st.divider()
    
    # Training Parameters
    st.header("⚙️ Training Parameters")
    
    col1a, col1b = st.columns(2)
    
    with col1a:
        dataset_path = st.text_input(
            "Dataset Path",
            value="./finetune_dataset.json",
            help="Path to your training dataset JSON file",
            disabled=st.session_state.is_training
        )
        
        batch_size = st.slider(
            "Batch Size",
            min_value=1,
            max_value=64,
            value=8,
            help="Number of samples per training batch",
            disabled=st.session_state.is_training
        )
        
        epochs = st.slider(
            "Number of Epochs",
            min_value=1,
            max_value=20,
            value=3,
            help="How many times to iterate over the entire dataset",
            disabled=st.session_state.is_training
        )
    
    with col1b:
        base_save_name = st.text_input(
            "Model Base Name",
            value="agri-embed-model",
            help="Base name for saved model (timestamp will be added)",
            disabled=st.session_state.is_training
        )
        
        learning_rate = st.select_slider(
            "Learning Rate",
            options=[1e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 5e-4, 1e-3],
            value=2e-5,
            format_func=lambda x: f"{x:.0e}",
            help="Step size for weight updates",
            disabled=st.session_state.is_training
        )
        
        warmup_ratio = st.slider(
            "Warmup Ratio",
            min_value=0.0,
            max_value=0.5,
            value=0.1,
            step=0.01,
            help="Fraction of training for learning rate warmup",
            disabled=st.session_state.is_training
        )
    
    # Generate unique save path
    save_path = generate_unique_save_path(base_save_name, selected_model)
    st.info(f"📁 Model will be saved to: `{save_path}`")
    
    st.divider()
    
    # Action Buttons
    col_btn1, col_btn2, col_btn3 = st.columns([2, 2, 1])
    
    with col_btn1:
        start_training = st.button(
            "▶️ Start Real Training",
            type="primary",
            use_container_width=True,
            disabled=st.session_state.is_training
        )
    
    with col_btn2:
        # Generate Python Script function
        script_content = f"""import json
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

# Configuration
DATASET_PATH = "{dataset_path}"
MODEL_NAME = "sentence-transformers/{selected_model}"
SAVE_PATH = "{save_path}"
BATCH_SIZE = {batch_size}
EPOCHS = {epochs}
LEARNING_RATE = {learning_rate}
WARMUP_RATIO = {warmup_ratio}

print("📄 Loading dataset:", DATASET_PATH)
with open(DATASET_PATH, "r") as f:
    data = json.load(f)

examples = [
    InputExample(
        texts=[item["query"], item["passage"]],
        label=float(item["label"])
    )
    for item in data
]

print(f"✓ Loaded {{len(examples)}} training examples")

print("🔵 Loading model:", MODEL_NAME)
model = SentenceTransformer(MODEL_NAME)

train_dataloader = DataLoader(examples, shuffle=True, batch_size=BATCH_SIZE)
train_loss = losses.CosineSimilarityLoss(model)

print(f"🚀 Starting training for {{EPOCHS}} epochs...")
warmup_steps = int(len(train_dataloader) * EPOCHS * WARMUP_RATIO)

model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=EPOCHS,
    warmup_steps=warmup_steps,
    optimizer_params={{'lr': LEARNING_RATE}},
    show_progress_bar=True,
    output_path=SAVE_PATH,
    save_best_model=True
)

print("💾 Saving model to:", SAVE_PATH)
model.save(SAVE_PATH)
print("🎉 Training complete!")
"""
        
        st.download_button(
            label="📥 Export Script",
            data=script_content,
            file_name="finetune_embeddings.py",
            mime="text/plain",
            use_container_width=True,
            disabled=st.session_state.is_training
        )
    
    with col_btn3:
        clear_log = st.button("🗑️ Clear", use_container_width=True)
        if clear_log:
            st.session_state.training_log = ""
            st.rerun()
    
    # Start Training
    if start_training:
        # Validate dataset exists
        if not os.path.exists(dataset_path):
            st.error(f"❌ Dataset not found at: {dataset_path}")
        else:
            # Create models directory
            os.makedirs("./models", exist_ok=True)
            
            # Reset state
            st.session_state.is_training = True
            st.session_state.training_log = ""
            st.session_state.training_progress = 0.0
            st.session_state.current_epoch = 0
            st.session_state.log_queue = queue.Queue()
            
            # Start training in background thread
            training_thread = threading.Thread(
                target=train_model_thread,
                args=(dataset_path, selected_model, save_path, batch_size, 
                      epochs, learning_rate, warmup_ratio, st.session_state.log_queue),
                daemon=True
            )
            training_thread.start()
            st.rerun()
    
    # Display Training Progress
    if st.session_state.is_training:
        st.divider()
        st.subheader("🔄 Training in Progress")
        
        progress_container = st.empty()
        status_container = st.empty()
        
        # Process log queue
        messages_processed = 0
        while not st.session_state.log_queue.empty() and messages_processed < 50:
            msg = st.session_state.log_queue.get_nowait()
            messages_processed += 1
            
            if isinstance(msg, dict):
                if msg['type'] == 'progress':
                    st.session_state.training_progress = msg['progress']
                    st.session_state.current_epoch = msg['epoch']
                    status_text = f"Epoch {msg['epoch']}, Step {msg['step']} - Loss: {msg['loss']}"
                    st.session_state.training_log += f"{status_text}\n"
                    
                elif msg['type'] == 'complete':
                    st.session_state.is_training = False
                    
                    # Save model info
                    model_info = {
                        'name': os.path.basename(msg['save_path']),
                        'path': msg['save_path'],
                        'base_model': selected_model,
                        'batch_size': batch_size,
                        'epochs': epochs,
                        'learning_rate': learning_rate,
                        'warmup_ratio': warmup_ratio,
                        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    }
                    st.session_state.saved_models.append(model_info)
                    st.balloons()
                    
                elif msg['type'] == 'error':
                    st.session_state.is_training = False
                    st.error(f"Training failed: {msg['message']}")
            else:
                st.session_state.training_log += msg
        
        # Display progress
        progress_container.progress(
            min(st.session_state.training_progress / 100, 1.0),
            text=f"Progress: {st.session_state.training_progress:.1f}%"
        )
        status_container.info(f"📊 Currently training - Epoch {st.session_state.current_epoch}/{epochs}")
        
        # Auto-refresh while training
        if st.session_state.is_training:
            time.sleep(2)
            st.rerun()
    
    # Display Training Log
    if st.session_state.training_log:
        st.divider()
        st.subheader("📋 Training Log")
        log_container = st.container(height=400)
        with log_container:
            st.code(st.session_state.training_log, language="log")

with col2:
    # Saved Models
    st.header("💾 Saved Models")
    
    if len(st.session_state.saved_models) == 0:
        st.info("No models trained yet. Start training to see results here!")
    else:
        for idx, model in enumerate(reversed(st.session_state.saved_models)):
            with st.container():
                st.markdown(f"### 🎯 {model['name']}")
                
                # Only show path if it exists in the model dict
                if 'path' in model:
                    st.markdown(f"**📁 Path:** `{model['path']}`")
                
                col_info1, col_info2 = st.columns(2)
                
                with col_info1:
                    st.markdown(f"**Base:** {model['base_model']}")
                    st.markdown(f"**Epochs:** {model['epochs']}")
                    st.markdown(f"**Batch:** {model['batch_size']}")
                
                with col_info2:
                    st.markdown(f"**LR:** {model['learning_rate']:.0e}")
                    st.markdown(f"**Warmup:** {model['warmup_ratio']}")
                
                st.caption(f"🕒 {model['timestamp']}")
                
                col_del1, col_del2 = st.columns(2)
                with col_del1:
                    if st.button(f"🗑️ Remove from list", key=f"delete_{idx}", use_container_width=True):
                        st.session_state.saved_models.remove(model)
                        st.rerun()
                
                with col_del2:
                    if 'path' in model and os.path.exists(model['path']):
                        st.success("✓ Exists")
                    elif 'path' in model:
                        st.warning("⚠️ Not found")
                    else:
                        st.info("Legacy model")
                
                st.divider()
    
    # Model Statistics
    if len(st.session_state.saved_models) > 0:
        st.subheader("📈 Statistics")
        st.metric("Total Models Trained", len(st.session_state.saved_models))
        
        total_epochs = sum(m['epochs'] for m in st.session_state.saved_models)
        st.metric("Total Epochs Trained", total_epochs)

# Footer
st.divider()
st.caption("Built with Streamlit & Sentence-Transformers • Real fine-tuning in the browser")

# Important note
with st.expander("⚠️ Important Notes"):
    st.markdown("""
    **Requirements:**
    ```bash
    pip install streamlit sentence-transformers torch
    ```
    
    **Dataset Format:**
    Your `finetune_dataset.json` should be a list of objects with:
    - `query`: the query text
    - `passage`: the passage text  
    - `label`: similarity score (0 or 1 for CosineSimilarity)
    
    **Training:**
    - Training runs in a background thread
    - Each model saves to a unique timestamped directory
    - Progress updates every few seconds
    - Models are saved in `./models/` directory
    """)