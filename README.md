# Bangla Multi-Label Text Classification with Qwen

Fine-tunes **Qwen2.5-3B-Instruct** with **LoRA** for multi-label classification of Bangla text, built for a Kaggle-style competition.

## Approach

- **Text cleaning** tailored to Bangla script.
- **LoRA** adapters on Qwen2.5-3B-Instruct (via PEFT) with a sequence classification head.
- **Class imbalance**: weighted BCE loss using each label's positive/negative ratio.
- **Stratified K-fold** training with out-of-fold predictions.
- **Per-label threshold tuning** on out-of-fold predictions to maximize macro F1.
- Writes a `submission.csv` in the competition format.

## Run

Put `train.csv`, `validation.csv`, `test.csv` and `sample_submission.csv` in `./data`, then:

```bash
pip install torch transformers peft datasets scikit-learn pandas
python train_qwen.py
```

A GPU is required for a 3B model.
