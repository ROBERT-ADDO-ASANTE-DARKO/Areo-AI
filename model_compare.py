import numpy as np
from sentence_transformers import SentenceTransformer, util

# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------
ORIGINAL_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
FINETUNED_MODEL_PATH = "/teamspace/studios/this_studio/Areo-AI/models/agri-embeddings_all-mpnet-base-v2_20251204_022944"

# Example text pairs you want to test
text1 = "What causes Tomato Late Blight?"
text2 = "Tomato Late Blight is caused by the pathogen Phytophthora infestans."

text3 = "Powdery mildew creates white fungal spots on leaves."
# This is unrelated to Tomato Blight
# Should be lower similarity if the model understands the domain


# ---------------------------------------------------------
# LOAD MODELS
# ---------------------------------------------------------
print("Loading original model:", ORIGINAL_MODEL_NAME)
orig_model = SentenceTransformer(ORIGINAL_MODEL_NAME)

print("Loading fine-tuned model:", FINETUNED_MODEL_PATH)
fine_model = SentenceTransformer(FINETUNED_MODEL_PATH)


# ---------------------------------------------------------
# COMPUTE EMBEDDINGS
# ---------------------------------------------------------
orig_emb1 = orig_model.encode(text1)
orig_emb2 = orig_model.encode(text2)
orig_emb3 = orig_model.encode(text3)

fine_emb1 = fine_model.encode(text1)
fine_emb2 = fine_model.encode(text2)
fine_emb3 = fine_model.encode(text3)


# ---------------------------------------------------------
# COSINE SIMILARITY
# ---------------------------------------------------------
def cosine(a, b):
    return util.cos_sim(a, b).item()

print("\n========================================")
print(" ORIGINAL MODEL SIMILARITIES")
print("========================================")
print("Relevant pair (text1 vs text2):", cosine(orig_emb1, orig_emb2))
print("Irrelevant pair (text1 vs text3):", cosine(orig_emb1, orig_emb3))

print("\n========================================")
print(" FINE-TUNED MODEL SIMILARITIES")
print("========================================")
print("Relevant pair (text1 vs text2):", cosine(fine_emb1, fine_emb2))
print("Irrelevant pair (text1 vs text3):", cosine(fine_emb1, fine_emb3))