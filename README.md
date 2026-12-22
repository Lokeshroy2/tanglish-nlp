# Tanglish NLP: Sentiment Analysis on Tamil-English Code-Mixed Text

Sentiment classification for **romanized Tamil-English (Tanglish)** YouTube comments,
comparing classical ML, fine-tuned multilingual transformers, and an ensemble.
All models trained locally on an **RTX 3050 Laptop GPU (4 GB VRAM)**.

```
"padam vera level, thalaivar mass da"     -> Positive
"first half super but second half mokka"  -> Mixed_feelings
```

## Dataset
`tamilmixsentiment` (DravidianCodeMix, Chakravarthi et al., 2020): 15,744 YouTube movie-trailer
comments, human-labeled into 5 classes.

| Split | Rows | Positive | Negative | Mixed | unknown_state | not-Tamil |
|---|---|---|---|---|---|---|
| train | 11,335 | 67% | 13% | 11% | 5% | 3% |
| val | 1,260 | 68% | 13% | 11% | 5% | 2% |
| test | 3,149 | 66% | 13% | 12% | 5% | 3% |

**Heavy imbalance:** predicting "Positive" for everything gives 66% accuracy, so the main
metric is **macro F1** (all classes weighted equally), with weighted F1 reported too.

## Final Results (test set)

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| Majority class | 0.659 | 0.159 | 0.523 |
| TF-IDF (word + char) + LR, balanced | 0.567 | 0.465 | 0.593 |
| distilmBERT (fine-tuned) | 0.671 | 0.439 | 0.628 |
| XLM-R base (frozen embeddings) | 0.677 | 0.393 | 0.610 |
| **Ensemble: 0.7 TF-IDF + 0.3 distilmBERT** | 0.657 | **0.490** | **0.646** |

The ensemble is best on both macro and weighted F1. Its weight was tuned on the
validation set and then applied once to the test set.

## Stage 1: Classical baselines (`baseline.py`)

| Experiment | Val Macro F1 |
|---|---|
| Majority | 0.162 |
| Word TF-IDF + LR | 0.333 |
| Char TF-IDF + LR | 0.393 |
| Word + Char TF-IDF + LR | 0.408 |
| Word + Char + `class_weight="balanced"` | **0.474** |

**Findings:**
- **Character n-grams beat words (+6 points):** Tanglish spelling is inconsistent
  (`asinga` / `asiga`), and char n-grams capture shared sub-word pieces.
- **Accuracy vs macro F1 trade-off:** class balancing dropped accuracy from 0.70 to 0.57
  but raised macro F1 from 0.41 to 0.47, because it stops ignoring rare classes.

## Stage 2: Transformer fine-tuning (`train_transformer.py`)

| Model | Setup | Test Macro F1 |
|---|---|---|
| MuRIL | frozen embeddings | 0.159 (collapsed) |
| MuRIL | + class weights, lr 5e-5 | 0.286 |
| **distilmBERT** | full fine-tune | **0.439** |
| distilmBERT | + class weights | 0.438 |
| XLM-R base | frozen embeddings | 0.393 |

**Low-VRAM trick:** MuRIL and XLM-R have ~150–190M parameters in their embedding layers
alone. Freezing embeddings cut trainable parameters to ~86M so they fit in 4 GB.

### Debugging the MuRIL collapse
MuRIL predicted "Positive" for every input; training loss stalled at ~1.03, which equals the
entropy of the class distribution, meaning it learned only class priors.

1. **Tokenizer check** (`check_tokenizer.py`): 0.3% UNK rate, 1,997/2,000 unique inputs, so the
   input was fine.
2. **Overfit-a-tiny-subset sanity test** (`--subset 256`): MuRIL could not memorize 256
   examples in 30 epochs; distilmBERT reached 100% by epoch 12. So the training code was fine.
3. **XLM-R with frozen embeddings** learned normally, so freezing was not the cause.

Conclusion: a MuRIL-specific incompatibility with the current library version (checkpoint
loading suspected, not fully confirmed). Switched to distilmBERT.

### Why transformers didn't beat char TF-IDF alone
distilmBERT was pretrained mainly on Wikipedia, where Tamil appears in Tamil script; romanized
Tamil is close to unseen. The fine-tuned model was also **Positive-biased and overconfident**
(~0.9 "Positive" even for "worst movie, total waste of money"). Validation loss rose after
epoch 2 while training loss kept falling, a sign of overfitting on 11k noisy examples.

## Stage 3: Ensemble (`ensemble.py`)
Weighted average of class probabilities, weight tuned on validation:

| w_tfidf | 0.0 | 0.3 | 0.5 | **0.7** | 1.0 |
|---|---|---|---|---|---|
| Val Macro F1 | 0.456 | 0.482 | 0.487 | **0.500** | 0.474 |

The peak in the middle shows the two models make **different mistakes**: TF-IDF captures
spelling-level cues (`mokka`, `waste`), the transformer captures context.

**Ensemble members need different biases.** Replacing distilmBERT with its class-weighted
version made the ensemble *worse* (0.473), because both members then over-predicted rare
classes. Pairing a rare-class-leaning model (balanced TF-IDF) with a Positive-leaning one
worked best.

## Inference (`predict.py`)
```bash
python predict.py "padam vera level, thalaivar mass da"
python predict.py --explain "first half super but second half mokka"   # per-model top-3
```

## Known Limitations
- `Mixed_feelings` remains hard (F1 ~0.20): comments mix praise and criticism, and annotators
  disagree too.
- Some labels look noisy (complaints labeled Positive).
- Pure-English negative comments are still often misclassified.
- Ensemble confidence is low (~0.3–0.5 for the top class); outputs are not calibrated.

## Future Work
- Get MuRIL (pretrained on transliterated text) working, e.g. with an older library version.
- Probability calibration (temperature scaling) before ensembling.
- Data augmentation via transliteration (Tamil script <-> Roman).

## Project Structure
```
download_data.py       # fetch dataset, save CSVs, class distribution
baseline.py            # TF-IDF + LR experiments
check_tokenizer.py     # UNK rate / tokenization inspection
train_transformer.py   # HF fine-tuning (freeze embeddings, class weights, bf16, sanity --subset)
ensemble.py            # val-tuned probability ensemble
predict.py             # inference with --explain
outputs/               # results JSON for every run
```

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python download_data.py
python baseline.py
python train_transformer.py --model distilbert-base-multilingual-cased --name distil_v1 --epochs 4 --lr 3e-5
python ensemble.py --transformer models/distil_v1/best
python predict.py --explain
```

## Tech
PyTorch · Hugging Face Transformers · scikit-learn · pandas
