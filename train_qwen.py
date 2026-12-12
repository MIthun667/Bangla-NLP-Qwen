import os
import gc
import re
import unicodedata
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import expit
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, TaskType, get_peft_model

# 1. Device Verification
if not torch.cuda.is_available():
    raise RuntimeError("No GPU detected by PyTorch. Check your NVIDIA driver/CUDA installation.")
print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")

# 2. Data Loading & Concatenation (Full 3,792 Training Data)
DATA_DIR = "./data"
train_raw = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
val_raw = pd.read_csv(os.path.join(DATA_DIR, "validation.csv"))
test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
sample_sub = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))

target_cols = [c for c in sample_sub.columns if c.lower() != "id"]
print(f"Target Labels ({len(target_cols)}): {target_cols}")

# Combine train and validation to maximize training signals
full_train_df = pd.concat([train_raw, val_raw], ignore_index=True)
print(f"Combined Training Rows: {len(full_train_df)} | Test Rows: {len(test_df)}")

# 3. Text Normalization
def clean_bangla(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\u200B-\u200D\uFEFF]", "", text)
    return re.sub(r"\s+", " ", text).strip()

full_train_df["clean_text"] = full_train_df["text"].apply(clean_bangla)
test_df["clean_text"] = test_df["text"].apply(clean_bangla)

labels_matrix = full_train_df[target_cols].values.astype(np.float32)
full_train_df["labels"] = list(labels_matrix)

# 4. Multi-Label Stratified Folds
N_SPLITS = 5
full_train_df["strat_key"] = full_train_df[target_cols].astype(str).agg("".join, axis=1)
key_counts = full_train_df["strat_key"].value_counts()
rare_keys = key_counts[key_counts < N_SPLITS].index
full_train_df.loc[full_train_df["strat_key"].isin(rare_keys), "strat_key"] = "rare"

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
full_train_df["fold"] = -1
for fold, (_, val_idx) in enumerate(skf.split(full_train_df, full_train_df["strat_key"])):
    full_train_df.loc[val_idx, "fold"] = fold

# 5. Tokenizer Initialization
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

def tokenize_func(batch):
    return tokenizer(batch["clean_text"], truncation=True, max_length=160)

test_ds = Dataset.from_pandas(test_df[["clean_text"]], preserve_index=False).map(tokenize_func, batched=True)
test_ds.set_format(type="torch", columns=["input_ids", "attention_mask"])

# 6. Loss & Metrics Setup
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    probs = expit(logits)
    preds = (probs >= 0.5).astype(int)
    col_f1s = [
        f1_score(labels[:, i], preds[:, i], average="macro", zero_division=0)
        for i in range(labels.shape[1])
    ]
    return {"mean_macro_f1": float(np.mean(col_f1s))}

class WeightedTrainer(Trainer):
    def __init__(self, *args, pos_weight_tensor=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_weight_tensor = pos_weight_tensor

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels").float()
        outputs = model(**inputs)
        logits = outputs.logits.float()
        weights = self.pos_weight_tensor.to(logits.device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=weights)
        loss = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss

# 7. Cross-Validation Training Loop
oof_predictions = np.zeros_like(labels_matrix, dtype=np.float32)
test_predictions = np.zeros((len(test_df), len(target_cols)), dtype=np.float32)

print("\n" + "=" * 55)
print(f"🔥 STARTING {N_SPLITS}-FOLD TRAINING (QWEN2.5-3B-INSTRUCT)")
print("=" * 55)

for fold in range(N_SPLITS):
    print(f"\n>>> Running Fold {fold + 1} / {N_SPLITS} <<<")
    train_fold_df = full_train_df[full_train_df["fold"] != fold].reset_index(drop=True)
    val_fold_df = full_train_df[full_train_df["fold"] == fold].reset_index(drop=True)
    val_indices = full_train_df[full_train_df["fold"] == fold].index.values

    # Calculate fold-specific positive weights
    train_fold_labels = train_fold_df[target_cols].values.astype(np.float32)
    pos_counts = np.sum(train_fold_labels, axis=0)
    neg_counts = len(train_fold_labels) - pos_counts
    pos_weights = np.clip(neg_counts / (pos_counts + 1e-5), 1.0, 8.0)
    pos_weight_tensor = torch.tensor(pos_weights, dtype=torch.float32)

    # Convert to datasets
    train_ds = Dataset.from_pandas(train_fold_df[["clean_text", "labels"]], preserve_index=False).map(tokenize_func, batched=True)
    val_ds = Dataset.from_pandas(val_fold_df[["clean_text", "labels"]], preserve_index=False).map(tokenize_func, batched=True)

    train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    val_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    # Load Model & LoRA
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(target_cols),
        problem_type="multi_label_classification",
        torch_dtype=torch.float16,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, peft_config)

    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()

    training_args = TrainingArguments(
        output_dir=f"./qwen_fold_{fold}",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-4,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        warmup_steps=40,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="mean_macro_f1",
        greater_is_better=True,
        logging_steps=25,
        report_to="none",
        fp16=True,
        gradient_checkpointing=True,
        optim="adamw_torch",
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer, padding=True, return_tensors="pt"),
        compute_metrics=compute_metrics,
        pos_weight_tensor=pos_weight_tensor,
    )

    trainer.train()

    # Predict validation fold (Out-of-Fold)
    val_raw = trainer.predict(val_ds)
    val_probs = expit(val_raw.predictions[0] if isinstance(val_raw.predictions, tuple) else val_raw.predictions)
    oof_predictions[val_indices] = val_probs

    # Predict test set and accumulate
    test_raw = trainer.predict(test_ds)
    test_probs = expit(test_raw.predictions[0] if isinstance(test_raw.predictions, tuple) else test_raw.predictions)
    test_predictions += (test_probs / N_SPLITS)

    # Clean GPU Memory
    del model, trainer, train_ds, val_ds
    gc.collect()
    torch.cuda.empty_cache()

# 8. Calibrate Thresholds Across All 3,792 Out-Of-Fold Predictions
print("\n" + "=" * 55)
print("⚙️ CALIBRATING THRESHOLDS ON 3,792 OOF SAMPLES")
print("=" * 55)

best_thresholds = []
oof_f1_scores = []

for i, col in enumerate(target_cols):
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.10, 0.75, 0.01):
        preds_col = (oof_predictions[:, i] >= t).astype(int)
        score = f1_score(labels_matrix[:, i], preds_col, average="macro", zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)

    # Minority-class recall protection
    if col in ["implicit_toxicity", "threatening", "sexual_content", "identity_attack"]:
        best_t = min(best_t, 0.35)

    best_thresholds.append(best_t)
    oof_f1_scores.append(best_f1)
    print(f"Col: {col:20s} | Optimal Threshold: {best_t:.2f} | OOF Macro F1: {best_f1:.4f}")

print("-" * 55)
print(f"🏆 Final Out-of-Fold Mean Macro F1: {np.mean(oof_f1_scores):.4f}")
print("-" * 55)

# 9. Generate Final Submission
final_preds = np.zeros_like(test_predictions, dtype=int)
for i, threshold in enumerate(best_thresholds):
    final_preds[:, i] = (test_predictions[:, i] >= threshold).astype(int)

submission_df = sample_sub.copy()
submission_df[target_cols] = final_preds
submission_df.to_csv("submission.csv", index=False)

print("\n✅ submission.csv generated successfully!")
print("\nTest Prediction Category Proportions:")
print(submission_df.iloc[:, 1:].mean())