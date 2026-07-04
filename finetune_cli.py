#!/usr/bin/env python3
#!/usr/bin/env python3
"""
Embedding Model Fine-tuning Script with CLI Arguments

Usage:
    python finetune_cli.py --dataset data.json --model all-mpnet-base-v2 --epochs 5 --batch-size 16
    
    python finetune_cli.py --help  # For full list of options
"""

import json
import argparse
import os
from datetime import datetime 
from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.losses import MatryoshkaLoss
from torch.utils.data import DataLoader
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
from torch.utils.tensorboard import SummaryWriter


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Fine-tune sentence transformer models for domain-specific embeddings",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to training dataset JSON file"
    )
    
    # Model selection
    parser.add_argument(
        "--model",
        type=str,
        default="all-mpnet-base-v2",
        choices=[
            "all-mpnet-base-v2",
            "all-MiniLM-L6-v2",
            "all-MiniLM-L12-v2",
            "paraphrase-multilingual-mpnet-base-v2",
            "msmarco-distilbert-base-v4",
            "multi-qa-mpnet-base-dot-v1",
            "multi-qa-MiniLM-L6-cos-v1",
            "BAAI/bge-small-en-v1.5",
            "intfloat/e5-small-v2",
            "BAAI/bge-base-en-v1.5",
        ],
        help="Base model to fine-tune"
    )
    
    # Training parameters
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Training batch size"
    )
    
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-5,
        help="Learning rate for optimizer"
    )
    
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.1,
        help="Ratio of total steps used for warmup (0.0 to 1.0)"
    )
    
    # Output options
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./models",
        help="Base directory to save fine-tuned models"
    )
    
    parser.add_argument(
        "--model-name",
        type=str,
        default="finetuned-model",
        help="Name for the saved model (timestamp will be appended)"
    )
    
    parser.add_argument(
        "--no-timestamp",
        action="store_true",
        help="Don't append timestamp to model name"
    )
    
    # Training options
    parser.add_argument(
        "--save-best",
        action="store_true",
        help="Save the best model during training"
    )
    
    parser.add_argument(
        "--checkpoint-steps",
        type=int,
        default=None,
        help="Save checkpoint every N steps (None = save per epoch)"
    )
    
    parser.add_argument(
        "--max-checkpoints",
        type=int,
        default=2,
        help="Maximum number of checkpoints to keep"
    )
    
    parser.add_argument(
        "--eval-split",
        type=float,
        default=0.0,
        help="Fraction of data to use for evaluation (0.0 = no eval)"
    )
    
    parser.add_argument(
        "--eval-dataset",
        type=str,
        default=None,
        help="Path to separate IR evaluation dataset JSON (queries, corpus, relevant_docs)"
    )
    
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=None,
        help="Evaluate every N steps during training (None = evaluate at end of each epoch)"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda/cpu, auto-detect if None)"
    )
    
    parser.add_argument(
        "--no-tensorboard",
        action="store_true",
        help="Disable TensorBoard logging"
    )
    
    # Matryoshka training options
    parser.add_argument(
        "--matryoshka",
        action="store_true",
        help="Enable Matryoshka Representation Learning"
    )
    
    parser.add_argument(
        "--matryoshka-dims",
        type=int,
        nargs="+",
        default=[768, 512, 256, 128, 64],
        help="Dimensions for Matryoshka training (e.g., --matryoshka-dims 768 512 256 128)"
    )
    
    return parser.parse_args()


def load_ir_evaluation_dataset(eval_path):
    """
    Load Information Retrieval evaluation dataset
    
    Expected JSON format:
    {
        "queries": {"q1": "query text 1", "q2": "query text 2", ...},
        "corpus": {"d1": "document text 1", "d2": "document text 2", ...},
        "relevant_docs": {"q1": ["d1", "d3"], "q2": ["d2"], ...}
    }
    """
    print(f"📄 Loading IR evaluation dataset from: {eval_path}")
    
    with open(eval_path, "r") as f:
        data = json.load(f)
    
    queries = data.get("queries", {})
    corpus = data.get("corpus", {})
    relevant_docs = data.get("relevant_docs", {})
    
    # Convert relevant_docs lists to sets
    relevant_docs = {qid: set(docs) for qid, docs in relevant_docs.items()}
    
    print(f"✓ Loaded {len(queries)} queries, {len(corpus)} corpus documents")
    print(f"✓ Average relevant docs per query: {sum(len(docs) for docs in relevant_docs.values()) / len(relevant_docs):.2f}")
    
    return queries, corpus, relevant_docs


def load_dataset(dataset_path, eval_split=0.0):
    """Load and split dataset"""
    print(f"📄 Loading dataset from: {dataset_path}")
    
    with open(dataset_path, "r") as f:
        data = json.load(f)
    
    examples = [
        InputExample(
            texts=[item["query"], item["passage"]],
            label=float(item["label"])
        )
        for item in data
    ]
    
    print(f"✓ Loaded {len(examples)} examples")
    
    # Split data if evaluation is requested
    if eval_split > 0:
        split_idx = int(len(examples) * (1 - eval_split))
        train_examples = examples[:split_idx]
        eval_examples = examples[split_idx:]
        print(f"  → Training: {len(train_examples)} examples")
        print(f"  → Evaluation: {len(eval_examples)} examples")
        return train_examples, eval_examples
    
    return examples, None


def setup_output_path(base_dir, model_name, model_id, use_timestamp=True):
    """Create unique output directory with model name"""
    if use_timestamp:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Include full model name for easy identification
        save_path = os.path.join(base_dir, f"{model_name}_{model_id}_{timestamp}")
    else:
        save_path = os.path.join(base_dir, f"{model_name}_{model_id}")
    
    os.makedirs(save_path, exist_ok=True)
    print(f"📁 Output directory: {save_path}")
    
    return save_path


def save_training_config(save_path, args):
    """Save training configuration for reference"""
    config = {
        "dataset": args.dataset,
        "model": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "seed": args.seed,
        "matryoshka_enabled": args.matryoshka,
        "matryoshka_dims": args.matryoshka_dims if args.matryoshka else None,
        "timestamp": datetime.now().isoformat()
    }
    
    config_path = os.path.join(save_path, "training_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    
    print(f"💾 Saved training config to: {config_path}")


class MetricsCallback:
    """Callback to track training metrics"""
    def __init__(self, tensorboard_writer=None):
        self.losses = []
        self.ndcg_scores = []  # Changed from losses to ndcg_scores for evaluation metric
        self.epochs = []
        self.steps = []
        self.writer = tensorboard_writer
        self.global_step = 0
        
    def __call__(self, score, epoch, steps):
        """Called after each training step"""
        if score is not None:
            self.losses.append(float(score))
            self.epochs.append(epoch)
            self.steps.append(steps)
            
            # Log to TensorBoard
            if self.writer is not None:
                self.writer.add_scalar('Loss/train', float(score), self.global_step)
                self.writer.add_scalar('Epoch', epoch, self.global_step)
                self.global_step += 1


def plot_training_metrics(metrics_callback, save_path, args, writer=None):
    """Generate and save training metric plots"""
    if not metrics_callback.losses:
        print("⚠️  No metrics to plot")
        return
    
    print(f"📊 Generating training plots...")
    
    # Calculate statistics
    min_loss = min(metrics_callback.losses)
    max_loss = max(metrics_callback.losses)
    avg_loss = sum(metrics_callback.losses) / len(metrics_callback.losses)
    final_loss = metrics_callback.losses[-1]
    
    # For evaluation metrics like NDCG, higher is better
    # So we calculate improvement differently
    is_evaluation_metric = final_loss > metrics_callback.losses[0]
    if is_evaluation_metric:
        improvement = ((final_loss - metrics_callback.losses[0]) / metrics_callback.losses[0] * 100)
        improvement_label = "Improvement (Higher is Better)"
    else:
        improvement = ((metrics_callback.losses[0] - final_loss) / metrics_callback.losses[0] * 100)
        improvement_label = "Improvement (Lower is Better)"
    
    # Log summary statistics to TensorBoard
    if writer is not None:
        writer.add_scalar('Summary/final_metric', final_loss, 0)
        writer.add_scalar('Summary/best_metric', max_loss if is_evaluation_metric else min_loss, 0)
        writer.add_scalar('Summary/avg_metric', avg_loss, 0)
        writer.add_scalar('Summary/improvement_percent', improvement, 0)
        
        # Add histogram
        writer.add_histogram('Metrics/distribution', torch.tensor(metrics_callback.losses), 0)
        
        # Create epoch-level summary
        epoch_losses = {}
        for epoch, loss in zip(metrics_callback.epochs, metrics_callback.losses):
            if epoch not in epoch_losses:
                epoch_losses[epoch] = []
            epoch_losses[epoch].append(loss)
        
        for epoch, losses in epoch_losses.items():
            avg_epoch_loss = sum(losses) / len(losses)
            writer.add_scalar('Metrics/avg_per_epoch', avg_epoch_loss, epoch)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metric_name = "NDCG@10" if is_evaluation_metric else "Loss"
    fig.suptitle(f'Training Metrics - {args.model} ({metric_name})', fontsize=16, fontweight='bold')
    
    # Plot 1: Metric over steps
    ax1 = axes[0, 0]
    ax1.plot(metrics_callback.steps, metrics_callback.losses, 
             color='#3498db', linewidth=2, alpha=0.8)
    ax1.set_xlabel('Training Steps', fontsize=11)
    ax1.set_ylabel(metric_name, fontsize=11)
    ax1.set_title(f'{metric_name} vs Training Steps', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Metric over epochs
    ax2 = axes[0, 1]
    # Group by epoch
    epoch_losses = {}
    for epoch, loss in zip(metrics_callback.epochs, metrics_callback.losses):
        if epoch not in epoch_losses:
            epoch_losses[epoch] = []
        epoch_losses[epoch].append(loss)
    
    avg_epoch_losses = [sum(losses)/len(losses) for losses in epoch_losses.values()]
    epochs_list = sorted(epoch_losses.keys())
    
    ax2.plot(epochs_list, avg_epoch_losses, 
             color='#e74c3c', linewidth=2.5, marker='o', markersize=8, alpha=0.8)
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel(f'Average {metric_name}', fontsize=11)
    ax2.set_title(f'Average {metric_name} per Epoch', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(epochs_list)
    
    # Plot 3: Distribution
    ax3 = axes[1, 0]
    ax3.hist(metrics_callback.losses, bins=30, color='#2ecc71', 
             alpha=0.7, edgecolor='black')
    ax3.set_xlabel(f'{metric_name} Value', fontsize=11)
    ax3.set_ylabel('Frequency', fontsize=11)
    ax3.set_title(f'{metric_name} Distribution', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Training summary statistics
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    stats_text = f"""
    Training Summary
    ━━━━━━━━━━━━━━━━━━━━━━━━━
    
    Model: {args.model}
    Epochs: {args.epochs}
    Batch Size: {args.batch_size}
    Learning Rate: {args.learning_rate:.2e}
    
    Performance Metrics ({metric_name})
    ━━━━━━━━━━━━━━━━━━━━━━━━━
    
    Initial: {metrics_callback.losses[0]:.4f}
    Final: {final_loss:.4f}
    Best: {max_loss if is_evaluation_metric else min_loss:.4f}
    Average: {avg_loss:.4f}
    
    {improvement_label}: {improvement:.2f}%
    Total Steps: {len(metrics_callback.losses)}
    """
    
    ax4.text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
             verticalalignment='center', bbox=dict(boxstyle='round', 
             facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    
    # Save plot
    plot_path = os.path.join(save_path, 'training_metrics.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved training plot to: {plot_path}")
    
    # Log plot to TensorBoard
    if writer is not None:
        writer.add_figure('Training/metrics_summary', fig, 0)
    
    # Save metrics as JSON with correct labeling
    metrics_data = {
        'metric_name': metric_name,
        'values': metrics_callback.losses,
        'epochs': metrics_callback.epochs,
        'steps': metrics_callback.steps,
        'statistics': {
            'initial': float(metrics_callback.losses[0]),
            'final': float(final_loss),
            'best': float(max_loss if is_evaluation_metric else min_loss),
            'worst': float(min_loss if is_evaluation_metric else max_loss),
            'average': float(avg_loss),
            'improvement_percent': float(improvement),
            'higher_is_better': is_evaluation_metric
        }
    }
    
    metrics_path = os.path.join(save_path, 'training_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics_data, f, indent=2)
    print(f"✓ Saved metrics data to: {metrics_path}")
    
    plt.close()


def main():
    args = parse_args()
    
    print("=" * 70)
    print("🎯 EMBEDDING MODEL FINE-TUNING")
    print("=" * 70)
    print()
    
    # Set random seed
    torch.manual_seed(args.seed)
    
    # Determine device
    if args.device:
        device = args.device
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🖥️  Device: {device}")
    print()
    
    # Load dataset
    train_examples, eval_examples = load_dataset(args.dataset, args.eval_split)
    print()
    
    # Setup IR Evaluator if eval dataset provided
    ir_evaluator = None
    if args.eval_dataset:
        queries, corpus, relevant_docs = load_ir_evaluation_dataset(args.eval_dataset)
        ir_evaluator = InformationRetrievalEvaluator(
            queries=queries,
            corpus=corpus,
            relevant_docs=relevant_docs,
            name="custom_eval",
            show_progress_bar=True,
            batch_size=args.batch_size,
            write_csv=True
        )
        print()
    
    # Setup output path
    save_path = setup_output_path(
        args.output_dir,
        args.model_name,
        args.model,
        use_timestamp=not args.no_timestamp
    )
    print()
    
    # Save configuration
    save_training_config(save_path, args)
    print()
    
    # Setup TensorBoard
    writer = None
    if not args.no_tensorboard:
        tensorboard_dir = os.path.join(save_path, 'tensorboard_logs')
        os.makedirs(tensorboard_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=tensorboard_dir)
        print(f"📊 TensorBoard logging enabled")
        print(f"   Log directory: {tensorboard_dir}")
        print(f"   To view: tensorboard --logdir={tensorboard_dir}")
        print()
        
        # Log hyperparameters
        writer.add_text('Config/model', args.model)
        writer.add_text('Config/dataset', args.dataset)
        writer.add_scalar('Hyperparameters/epochs', args.epochs, 0)
        writer.add_scalar('Hyperparameters/batch_size', args.batch_size, 0)
        writer.add_scalar('Hyperparameters/learning_rate', args.learning_rate, 0)
        writer.add_scalar('Hyperparameters/warmup_ratio', args.warmup_ratio, 0)
        
        if args.matryoshka:
            writer.add_text('Config/matryoshka_dims', str(args.matryoshka_dims))
            for dim in args.matryoshka_dims:
                writer.add_scalar('Config/matryoshka_dim', dim, dim)
    
    # Load model — use full HF org prefix only for sentence-transformers models
    _st_native = {"all-mpnet-base-v2", "all-MiniLM-L6-v2", "all-MiniLM-L12-v2",
                  "paraphrase-multilingual-mpnet-base-v2", "msmarco-distilbert-base-v4",
                  "multi-qa-mpnet-base-dot-v1", "multi-qa-MiniLM-L6-cos-v1"}
    model_name = args.model if ("/" in args.model and args.model not in _st_native) \
        else f"sentence-transformers/{args.model}"
    print(f"🔵 Loading model: {model_name}")
    model = SentenceTransformer(model_name, device=device)
    print(f"✓ Model loaded successfully")
    print()
    
    # Prepare training
    train_dataloader = DataLoader(
        train_examples,
        shuffle=True,
        batch_size=args.batch_size
    )
    
    # Setup loss function
    base_loss = losses.CosineSimilarityLoss(model)
    
    # Wrap with Matryoshka loss if enabled
    if args.matryoshka:
        print(f"🪆 Matryoshka training enabled")
        print(f"   Dimensions: {args.matryoshka_dims}")
        
        # Validate dimensions
        model_dim = model.get_sentence_embedding_dimension()
        if max(args.matryoshka_dims) > model_dim:
            print(f"⚠️  Warning: Max Matryoshka dim ({max(args.matryoshka_dims)}) > model dim ({model_dim})")
            print(f"   Adjusting to model dimension")
            args.matryoshka_dims = [d for d in args.matryoshka_dims if d <= model_dim]
        
        train_loss = MatryoshkaLoss(
            model=model,
            loss=base_loss,
            matryoshka_dims=args.matryoshka_dims
        )
        print(f"   Training at dimensions: {args.matryoshka_dims}")
    else:
        train_loss = base_loss
        print(f"📊 Standard training (full dimensions: {model.get_sentence_embedding_dimension()})")
    
    print()
    
    # Calculate warmup steps
    total_steps = len(train_dataloader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    
    print("📊 Training Configuration:")
    print(f"  → Epochs: {args.epochs}")
    print(f"  → Batch size: {args.batch_size}")
    print(f"  → Learning rate: {args.learning_rate:.2e}")
    print(f"  → Total steps: {total_steps}")
    print(f"  → Warmup steps: {warmup_steps}")
    print(f"  → Batches per epoch: {len(train_dataloader)}")
    print()
    
    # Prepare evaluation if needed
    eval_dataloader = None
    if eval_examples:
        eval_dataloader = DataLoader(
            eval_examples,
            shuffle=False,
            batch_size=args.batch_size
        )
    
    # Determine checkpoint steps
    checkpoint_steps = args.checkpoint_steps
    if checkpoint_steps is None:
        checkpoint_steps = len(train_dataloader)
    
    # Determine evaluation steps
    evaluation_steps = args.eval_steps
    if evaluation_steps is None and ir_evaluator:
        evaluation_steps = len(train_dataloader)  # Evaluate once per epoch
    
    print("🚀 Starting training...")
    print("-" * 70)
    print()
    
    # Create metrics callback with TensorBoard writer
    metrics_callback = MetricsCallback(tensorboard_writer=writer)
    
    # Custom training loop wrapper to capture metrics
    class LossLogger:
        def __init__(self, callback):
            self.callback = callback
            self.current_epoch = 0
            self.current_step = 0
            
        def __call__(self, score, epoch, steps):
            self.current_epoch = epoch
            self.current_step = steps
            self.callback(score, epoch, steps)
    
    loss_logger = LossLogger(metrics_callback)
    
    # Train model
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        evaluator=ir_evaluator,
        epochs=args.epochs,
        evaluation_steps=evaluation_steps,
        warmup_steps=warmup_steps,
        optimizer_params={'lr': args.learning_rate},
        output_path=save_path,
        save_best_model=args.save_best,
        show_progress_bar=True,
        checkpoint_path=save_path,
        checkpoint_save_steps=checkpoint_steps,
        checkpoint_save_total_limit=args.max_checkpoints,
        callback=loss_logger
    )
    
    print()
    print("-" * 70)
    print("✓ Training completed!")
    print()
    
    # Save final model
    print(f"💾 Saving final model to: {save_path}")
    model.save(save_path)
    print()
    
    # Generate and save plots
    plot_training_metrics(metrics_callback, save_path, args, writer=writer)
    print()
    
    # Close TensorBoard writer
    if writer is not None:
        writer.close()
        print("✓ TensorBoard logs saved")
        print()
    
    print("=" * 70)
    print("🎉 FINE-TUNING COMPLETE!")
    print("=" * 70)
    print()
    print(f"📁 Model saved at: {save_path}")
    print()
    
    if args.matryoshka:
        print("🪆 Matryoshka Model Usage:")
        print(f"  from sentence_transformers import SentenceTransformer")
        print(f"  model = SentenceTransformer('{save_path}')")
        print(f"  ")
        print(f"  # Get full embeddings")
        print(f"  embeddings = model.encode(['your text'])")
        print(f"  ")
        print(f"  # Truncate to smaller dimensions for efficiency")
        for dim in sorted(args.matryoshka_dims, reverse=True):
            print(f"  embeddings_{dim} = embeddings[:, :{dim}]  # Use {dim} dimensions")
        print()
    
    if not args.no_tensorboard:
        print("📊 View training metrics in TensorBoard:")
        print(f"   tensorboard --logdir={os.path.join(save_path, 'tensorboard_logs')}")
        print()
    
    if not args.matryoshka:
        print("To use your fine-tuned model:")
        print(f"  from sentence_transformers import SentenceTransformer")
        print(f"  model = SentenceTransformer('{save_path}')")
        print(f"  embeddings = model.encode(['your text here'])")
        print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error: {str(e)}")
        raise