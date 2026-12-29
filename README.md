# Detecting AI-Generated Text Under Different Text Quality Conditions

Course project for a graduate Natural Language Processing course (Fall 2026).

AI-text detectors are usually tested on clean text, but real text has typos, edited words and cut passages. This project compares three detectors of machine-generated English text on clean text and nine degraded versions of it, and tests whether training RoBERTa-base on mixed-quality text makes it more robust.

- **B0**: TF-IDF features with logistic regression
- **B1**: GPT-2 zero-shot scoring (mean token log-likelihood and a threshold)
- **E1**: RoBERTa-base fine-tuned on clean text (baseline)
- **E2**: RoBERTa-base fine-tuned on mixed-quality text (candidate; about half of the training texts replaced by a degraded version)

Test conditions: clean text plus typos, synonym replacement and truncation, each at a light, medium and heavy level. An unseen generator (BLOOMz) is used once for a final test.

![Main results](figures/fig02_results_at_a_glance.png)

## Main results (test set; RoBERTa: mean over three seeds)

| Model | Clean macro-F1 | Mean macro-F1 over 9 degraded conditions | BLOOMz macro-F1 (unseen generator) |
|---|---|---|---|
| B0 TF-IDF + LR | 0.875 | 0.830 | 0.524 |
| B1 GPT-2 zero-shot | 0.786 | 0.509 | 0.448 |
| E1 RoBERTa, clean training | 0.981 | 0.921 | 0.815 |
| E2 RoBERTa, mixed training | 0.988 | 0.964 | 0.704 |

- Mixed-quality training reduces the average drop on degraded text from 0.061 to 0.024 macro-F1 (gain 0.036, 95% CI 0.033 to 0.040) with no loss on clean text. The proposal criterion (gain of at least 0.03 in every seed) is narrowly missed: seed 42 gains 0.027.
- Additional analyses (`NLP_Final_Extensions.ipynb`): the gain grows for stronger, unseen levels of the same edits but is small for new edit types; a length probe confirms that E1 uses text length as a shortcut; most of the BLOOMz gap between E1 and E2 comes from scores shifting against a fixed threshold; Fast-DetectGPT (GPT-Neo-1.3B) is as fragile as GPT-2 under typos and synonyms.

## Package layout

| Path | Contents |
|---|---|
| `notebooks/NLP_Full_Project.ipynb` | **Final notebook** with executed outputs (18 parts): data access, preprocessing, split, EDA, B0, B1, E1 and E2 training (3 seeds), evaluation, statistics, error analysis, BLOOMz test, checkpoint loading and demo (Part 17) |
| `notebooks/NLP_Final_Extensions.ipynb` | Additional analyses with executed outputs: unseen degradations, shallow and length-matched baselines, length probe, calibration and thresholds, seed-level statistics, synonym check, Fast-DetectGPT. Trains nothing |
| `notebooks/NLP_Checkpoint1.ipynb`, `notebooks/NLP_Stage2.ipynb` | Checkpoint 1 and Checkpoint 2 notebooks with their outputs |
| `notebooks/01_data_preparation.ipynb` | Early data-preparation notebook from the proposal stage |
| `configs/run_config.json` | Data, split, degradation, model and training settings; seeds; run IDs and selected epochs |
| `data/split_manifest.csv` | Train/validation/test assignment of all 20,000 texts (column `uid`, `split`) |
| `results/` | Everything the notebooks saved: metric tables (CSV), training histories (`*_history.json`, the training logs), summaries (JSON) and the additional analyses (`results/extensions/`) |
| `figures/` | The 14 figures of the project paper (numbered as in the paper) |
| `requirements.txt` | Library versions of the final training run |
| `environment/` | Frozen package list and environment record of the additional-analysis run |

## How to run (Google Colab)

1. Open `notebooks/NLP_Full_Project.ipynb` in Google Colab (File → Upload notebook).
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Choose **Runtime → Run all** and allow access to Google Drive when asked.

All paths are set in Part 1 through one variable, `PROJECT_DIR` (default `My Drive/nlp_ai_text_detection/`, or `/kaggle/working/...` on Kaggle, or `./nlp_ai_text_detection` locally), with the subfolders `data/`, `models/` and `results/`. Every step first checks whether its result already exists and loads it:

| Step | Where | Expected output | Time on a T4 |
|---|---|---|---|
| Data access and preprocessing | Parts 2–5 | `subset.parquet`, `split_manifest.csv`, `test_conditions.parquet` (14,000 / 3,000 / 3,000 texts) | about 5–10 min |
| Training B0, B1 | Parts 7–8 | B0 C = 10; B1 threshold; test scores for 10 conditions | about 2 + 6 min |
| Training E1, E2 (6 runs) | Parts 9, 11–12 | 6 checkpoints in `models/`, 6 histories | about 1 hour (3.5 min per epoch) |
| Evaluation and statistics | Parts 13–16 | Tables 5–8 of the paper; bootstrap CIs; BLOOMz test | a few minutes |
| Inference demo | Part 17 | P(machine) of E1 and E2 for a text and five degraded versions | under 1 s per text |

A first run from scratch takes about 1.5 to 2 hours; a rerun with saved results takes about 15 to 30 minutes and trains nothing. If the session disconnects, run all cells again. The additional analyses run afterwards with `notebooks/NLP_Final_Extensions.ipynb` (about 30 minutes, plus 30–40 minutes for the optional Fast-DetectGPT part).

To install the same libraries elsewhere: `pip install -r requirements.txt`.

**Known restrictions.** The Colab free tier may refuse a GPU for some hours. Part 8 stops on purpose when no GPU is found; with all results saved, its first three lines can be commented out to load the saved scores on CPU. Mixed-precision training on a GPU is not fully deterministic, so a retraining gives slightly different numbers.

## Data access and split

- Dataset: SemEval-2024 Task 8, Subtask A, English monolingual track; downloaded by Part 2 from the Hugging Face mirror `d0rj/SemEval2024-task8` (config `subtaskA_monolingual`). The raw data is not included.
- Class mapping: 0 = human-written, 1 = machine-generated.
- Preprocessing (Part 4): NFC and whitespace cleanup; texts under 20 words and machine texts with model refusals removed; exact and near-duplicates (TF-IDF cosine ≥ 0.90) removed before splitting; balanced sample of 10,000 texts per class; 70/15/15 split stratified by label, source and generator (seed 42); first 256 RoBERTa tokens as the common input window.
- Split manifest: `data/split_manifest.csv`. The BLOOMz hold-out set is the cleaned official dev split (4,936 texts).

## Model checkpoints

The six fine-tuned checkpoints (about 500 MB each) are not stored in this repository. Running the notebook recreates them in `PROJECT_DIR/models/`; the checkpoints of the reported runs were made available to the course instructor. The selected epochs are listed in `configs/run_config.json`.

To reload a checkpoint:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
tok = AutoTokenizer.from_pretrained("roberta-base")
model = AutoModelForSequenceClassification.from_pretrained("<PROJECT_DIR>/models/E2_mixed_seed42").eval()
# input: the first 256 tokens of the cleaned text (see cut_to_window in Part 4.5); output: softmax[:, 1] = P(machine); label machine if >= 0.5
```

## Experiment evidence

- Configurations, seeds and run IDs: `configs/run_config.json` (also Table 4 of the paper).
- Training logs: `results/*_history.json` (loss every 50 steps, validation loss and macro-F1 per epoch); learning curves: `figures/fig06_validation_curves.png`.
- Metric tables: `results/final_full_metrics.csv`, `results/stage2_results_per_seed.csv`, `results/stage2_main_comparison.csv`, `results/stage2_bloomz_results.csv`, `results/extensions/*.csv`.
- Predictions (`*.npy`, P(machine) of every run on every condition) are written to `PROJECT_DIR/results/` by the notebooks; they are not stored in this repository.
- Error and prediction examples: `results/error_samples.csv`, `results/extensions/E_documented_errors.csv`, `results/demo_*.csv`, `figures/fig12_confusion_matrices.png`, `figures/fig14_demo.png`.

## Use

For coursework and research only. These detectors make mistakes, especially on short texts, and must not be used to make decisions about real people.
