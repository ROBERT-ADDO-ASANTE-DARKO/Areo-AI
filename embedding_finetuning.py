import json
from sentence_transformers import SentenceTransformer, InputExample, losses, models
from torch.utils.data import DataLoader
import torch

# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------
DATASET_PATH = "./finetune_dataset.json"
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
SAVE_PATH = "./agri-embed-model"
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 2e-5
# ---------------------------------------------------------


# ---------------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------------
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

print(f"Loaded {len(examples)} training examples.")


# ---------------------------------------------------------
# MODEL & LOSS
# ---------------------------------------------------------
print("🔵 Loading model:", MODEL_NAME)
model = SentenceTransformer(MODEL_NAME)

train_dataloader = DataLoader(examples, shuffle=True, batch_size=BATCH_SIZE)

# We use CosineSimilarityLoss since labels are 0 or 1
train_loss = losses.CosineSimilarityLoss(model)


# ---------------------------------------------------------
# TRAINING
# ---------------------------------------------------------
print(f"🚀 Starting training for {EPOCHS} epochs, batch size {BATCH_SIZE}...")

warmup_steps = int(len(train_dataloader) * EPOCHS * 0.1)

model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=EPOCHS,
    warmup_steps=warmup_steps,
    optimizer_params={'lr': LEARNING_RATE},
    show_progress_bar=True
)


# ---------------------------------------------------------
# SAVE MODEL
# ---------------------------------------------------------
print("💾 Saving model to:", SAVE_PATH)
model.save(SAVE_PATH)

print("\n🎉 FINISHED TRAINING!")
print("Your fine-tuned model is ready to use.")