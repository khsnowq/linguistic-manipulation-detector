# Linguistic Manipulation Detector — Context-aware Dialogue Analysis

A research prototype for detecting potential linguistic manipulation in English dialogues. The system estimates whether a dialogue contains manipulation, identifies possible manipulation techniques and ranks suspicious utterances using their surrounding context.

Available as a **REST API** and a **local web UI**. Version 2 replaces the original four-class classifier with three specialized NLP components.

> Course project · Introduction to NLP · Version 2.0

## Task

| | |
|---|---|
| Input | English dialogue, at least two non-empty speaker-labelled turns |
| Output | Binary prediction, 11 independent technique scores, turn-level evidence scores, top-three ranked utterances, warnings |
| Binary model (E9) | Frozen RoBERTa + five MLP heads + balanced Logistic Regression fusion |
| Technique model (E10d) | Frozen RoBERTa + multi-label MLP trained with weighted soft targets |
| Evidence model (E8b) | Fine-tuned RoBERTa with contextual classification and pairwise ranking loss |
| Language | English only |
| Main metrics | Macro-F1 for classification; Hit@1, Hit@3, MRR and pairwise accuracy for localization |
| Research objective | Reduce false alarms, preserve multiple techniques, localize evidence and evaluate on movie-disjoint data |

## Results at a glance

| Evaluation | N | Macro-F1 | ROC-AUC | Accuracy |
|---|---:|---:|---:|---:|
| V1 four-class ensemble (historical test) | 715 dialogues | 0.490 | — | 0.510 |
| V2 E9 binary | 776 dialogues | 0.668 | 0.745 | 0.695 |
| V2 E10d techniques | 776 dialogues | 0.229 | 0.758 (macro) | — |
| V2 E8b evidence | 1,303 strictly labelled turns | 0.762 | 0.859 | 0.788 |

Evidence localization: **Hit@1 = 0.675, Hit@3 = 0.936, MRR = 0.808** on 314 dialogues with confirmed positive turns. V1 and V2 metrics are not directly comparable: their labels, tasks and splits differ. Technique classification remains weak at the fixed threshold; scores are exploratory, not verified findings. See [Evaluation](#evaluation).

---

## Setup

Local inference was demonstrated on Windows, Python 3.11.9, CPU. Training and evaluation used Google Colab and Kaggle; GPU is not required for the application. The current inference code explicitly selects CPU and four PyTorch threads.

From the project root in PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

These are the reported local environment versions, not a fresh-install compatibility test. The existing working virtual environment can be reused. For a CPU-only PyTorch installation use the appropriate wheel from the official [PyTorch installation guide](https://pytorch.org/get-started/locally/).

| Package | Version | Role |
|---|---|---|
| torch | 2.14.0 | Neural networks, checkpoint loading, inference |
| transformers | 5.17.0 | RoBERTa encoder, sequence classifier and tokenizer |
| scikit-learn | 1.6.1 | TF-IDF, baselines, scaling, logistic fusion, evaluation |
| numpy | 2.4.6 | Arrays and score aggregation |
| pandas | 3.0.5 | Dataset processing, tables, fusion features |
| scipy | 1.17.1 | Numerical/statistical operations |
| joblib | 1.6.0 | Serialized scikit-learn pipeline |
| fastapi | 0.165.0 | REST API and static application |
| uvicorn | 0.54.0 | ASGI server |
| pydantic | 2.13.5 | Request validation |
| safetensors | 0.8.0 | Transformer weight storage |
| tokenizers | 0.23.2 | Tokenization backend |

Research notebooks also use plotting, progress reporting and spreadsheet-reading utilities (Matplotlib, tqdm, Excel support in pandas). Their exact training-environment versions are not established by the local package list.

Extract `FINAL_DEPLOYMENT.zip` into the project root so that `deployment/system_config.json` and the four model subdirectories exist. The exported model bundle is approximately 971 MiB uncompressed. Keep `service/static/index.html`, `style.css` and `script.js` together. All model weights and tokenizers are loaded locally; no training or model download is required at inference time. Only load trusted checkpoint and joblib files. The fusion pipeline was serialized with scikit-learn 1.6.1; other versions can issue compatibility warnings.

### Download pretrained models

The pretrained models are distributed separately from the GitHub repository due to their size (approximately 971 MiB uncompressed).

[Download FINAL_DEPLOYMENT.zip from Google Drive](https://drive.google.com/file/d/1e9LG-BNwFkEClsHmQb4if5de2OB836u3/view?usp=drive_link)

Extract the archive into the repository root. No additional training is required for local inference.
---

## Inference

```powershell
python -m uvicorn service.app_v2:app --host 127.0.0.1 --port 8000
```

| Application | Address |
|---|---|
| Web UI | http://127.0.0.1:8000/ |
| Swagger API | http://127.0.0.1:8000/docs |
| Health check | http://127.0.0.1:8000/health |

Use a single worker; the models are loaded sequentially per request to limit memory. Stop with Ctrl+C. A missing `service/static` directory prevents startup. Missing weights or inference errors should be investigated using `service_v2.log`. The health endpoint checks selected files, not successful model inference or all tokenizer/config files.

### Web application

Enter each speaker's utterance on a separate line, for example:

```text
Person1: If you really cared about me, you would help me.
Person2: I have my own problems.
Person1: After everything I have done for you, this is how you repay me?
```

Click **Analyze dialogue**. The interface displays the binary score and five individual fold predictions, all 11 technique scores, each utterance in original order, the three highest-ranked utterances, warnings and processing time. Orange highlighting indicates scores at or above 0.5. The three example buttons populate the input; Clear resets the form; Export JSON saves the latest response as `manipulation_analysis.json`.

Speaker names may be arbitrary (e.g. Alice and Bob); they are mapped to Person1, Person2, etc. in order of first appearance. The original names are retained for display. Pipe-separated speaker-labelled turns are also supported. The API accepts 3–30,000 characters, but the parser requires at least two non-empty turns. The character limit does not eliminate model token truncation.

### REST API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | HTML interface |
| GET | `/health` | Selected model-file availability, version and device |
| POST | `/analyze` | Complete dialogue analysis |
| GET | `/docs` | Interactive OpenAPI documentation |
| GET | `/static/...` | Frontend assets |

```powershell
$body = @{ dialogue = "Person1: If you really cared about me, you would help me.`nPerson2: I have my own problems.`nPerson1: After everything I have done for you, this is how you repay me?" } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/analyze -Method Post -ContentType 'application/json' -Body $body | ConvertTo-Json -Depth 10
```

Observed response (abridged and rounded; arrays contain all techniques and turns in the real response):

```json
{
  "binary": {"prediction": 1, "probability": 0.562239, "threshold": 0.5,
    "fold_probabilities": [0.667311, 0.479979, 0.487780, 0.599004, 0.577121]},
  "techniques": [{"name": "Accusation", "probability": 0.587670, "detected": true}],
  "evidence": [{"turn_id": 0, "speaker": "Person1", "original_speaker": "Person1",
    "text": "If you really cared about me, you would help me.", "probability": 0.762681, "detected": true}],
  "top_evidence": [{"turn_id": 2, "speaker": "Person1", "original_speaker": "Person1",
    "text": "After everything I have done for you, this is how you repay me?", "probability": 0.972324, "detected": true}],
  "summary": {"n_turns": 3, "n_detected_techniques": 3, "n_detected_evidence": 2},
  "input_tokens": 46, "truncated": false, "warnings": [], "inference_ms": 8016.685
}
```

`prediction` is 0 or 1; `detected` is a Boolean. `turn_id` is zero-based. Techniques are sorted by descending score; evidence preserves dialogue order; top evidence is sorted by descending score with ascending turn ID as tie-breaker, including below-threshold turns if necessary. `input_tokens` and `truncated` refer to the shared dialogue encoder only. HTTP 422 indicates request-schema validation failure, 400 indicates a parsing/value error, and 500 indicates inference failure. The example took about eight seconds; this is not a latency benchmark.

---

## Project evolution: V1 to V2

V1 treated manipulation as mutually exclusive four-class text classification. The original 11 techniques were collapsed into three broad groups plus a normal class:

| Class | Meaning |
|---|---|
| CLASS_0 | Normal / clean |
| CLASS_1 | Persuasion or seduction |
| CLASS_2 | Accusation, shaming, intimidation, anger |
| CLASS_3 | Defensive/self-positioning techniques |

The research explored TF-IDF/SVM, transformer representations, RoBERTa-BiLSTM, focal loss, speaker handling, R-Drop regularization, ensembles and temperature scaling. The BiLSTM architecture uses RoBERTa token embeddings, a bidirectional LSTM (hidden size 256), masked mean and max pooling, dropout 0.2 and a four-output linear layer. Softmax scores were averaged across three seeds (1, 2, 42). R-Drop regularizes two dropout passes by penalizing divergence between their predictions. Temperature scaling changes score calibration, not the argmax class.

The historical V1 split contained 2,470 train, 352 validation and 715 test examples. The R-Drop ensemble reached validation macro-F1 0.521 and test macro-F1 0.490. The test confusion matrix was:

| True / predicted | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| 0 | 85 | 39 | 39 | 15 |
| 1 | 14 | 86 | 36 | 13 |
| 2 | 30 | 36 | 151 | 25 |
| 3 | 22 | 32 | 49 | 43 |

93 of 178 normal dialogues were classified as manipulative; CLASS_3 recall was only 0.295. The old service's deletion-based explanation measured prediction sensitivity, not validated evidence localization. Its later production weights were trained using all 3,537 examples, including historical test rows, so those weights cannot be assessed using that test as an independent holdout.

The failure was not simply insufficient network depth. Mutually exclusive classes discarded overlapping techniques; annotator disagreement was lost; movie-level separation was not guaranteed by the old methodology; and confidence adjustment could not repair incorrect labels. V2 returns to the original annotations, groups by movie, separates binary detection, multi-label classification and evidence localization, and evaluates each independently. V2 is still based on the same source corpus as V1, not an external independent benchmark.

---

## How it works

```text
 English dialogue -> parse turns -> normalize speaker IDs
                         |                    |
                         |          normalized full dialogue (256 tokens)
                         |                    |
                         |           frozen RoBERTa -> CLS (768)
                         |                 /              \
                         |       5 binary MLP heads     11-output MLP
                         |       scaler + logistic      sigmoid per label
                         |       fusion + mean          E10d
                         |       E9                         |
                         v                                  |
 target turn + 2 previous + 2 following                     |
 fine-tuned RoBERTa (512 tokens) -> sigmoid E8b              |
                         |                |                 |
                         +------ independent outputs -------+
                                          |
                              ranking, counts, warnings
                                          |
                                    REST API / UI
```

1. **Parsing:** speaker-labelled turns are extracted by regex; empty turns are skipped. Speaker identifiers are normalized, but original speaker names and turn text are retained. Pipe characters are treated as turn separators.
2. **Dialogue encoding:** whitespace inside turns is collapsed, case and punctuation are preserved, turns are joined by newlines. RoBERTa tokenizes to at most 256 tokens. The first token's final hidden state is a 768-dimensional contextual representation (CLS-style pooling). Encoder weights are frozen during head training.
3. **E9 binary classification:** five independent heads use Dropout(0.1), Linear(768,768), tanh, Dropout(0.1), Linear(768,1). Each produces a logit. The same fitted StandardScaler + balanced LogisticRegression pipeline transforms each logit separately into a positive-class score. The five scores are averaged; the prediction is positive if the mean is at least 0.5. Averaging logits before fusion would be a different algorithm.
4. **E10d techniques:** the same embedding enters a separate MLP with the same hidden architecture but 11 outputs. Sigmoid is applied independently to each output; multiple or zero techniques may be flagged. Scores do not sum to one.
5. **E8b evidence:** each target utterance is paired with up to two preceding and two following turns. The context excludes the target text and includes the literal headings `Previous context:`, `[TARGET TURN]`, `Following context:`. The target and context are tokenized as a pair, with longest-first truncation to 512 tokens. A separately fine-tuned RoBERTa produces one logit per target, converted by sigmoid. Local batches contain up to four turns.
6. **Aggregation:** no binary gating, score smoothing, forced technique or forced evidence. All outputs are preserved. Disagreements and dialogue truncation generate warnings. Top-three evidence ranking is not itself a positive classification.
7. **Runtime:** `torch.inference_mode()`, float32 and evaluation mode disable gradient tracking and dropout. The shared encoder is released before the evidence model is loaded; garbage collection reduces memory pressure. A process-local lock serializes analysis requests. The browser sends JSON using fetch and escapes user text before inserting HTML.

---

## Data

| Source | Used for | Raw rows |
|---|---|---:|
| [MentalManip dialogue-level data](https://huggingface.co/datasets/pauladroghoff/manipulative-language-detection) | Binary labels, techniques, annotation votes, movie metadata | 3,996 dialogues |
| MentalManip sentence-level data (same distribution) | Turn alignment and evidence construction | 25,792 rows |
| [RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base) | Pretrained encoder and tokenizer | Not a task dataset |

Raw files: `dialoguelevel_mentalmanip_detailed.xlsx` and `mentalmanip_detailed_sentencelevel.xlsx`. MentalManip is attributed to Wang et al. (2024). Dataset redistribution terms must be checked in the upstream dataset card and original source; no unverified licence is asserted here.

The dialogue table contains speaker-labelled dialogue, movie name, original dialogue and three annotation sets, including manipulation decisions, techniques, victim/vulnerability fields and marked evidence. Vulnerability prediction is not implemented in V2. Original labels correspond to at least one positive vote; V2 binary targets use majority agreement (at least two votes).

| Positive votes (of 3) | Dialogues |
|---|---:|
| 0 | 899 |
| 1 | 282 |
| 2 | 802 |
| 3 | 2,013 |

Original positives: 3,097; majority positives: 2,815. The 282 one-vote cases change from positive to negative under majority labelling; this is a change in target definition, not automatic correction of annotation errors. 132 dialogues without reliable movie metadata are excluded from the primary split (not assumed synthetic). The remaining 3,864 dialogues are grouped by movie, with related groups merged after duplicate/containment review.

| Split | Majority negative | Majority positive | Total | Safe groups |
|---|---:|---:|---:|---:|
| Train | 814 | 1,888 | 2,702 | 377 |
| Validation | 117 | 269 | 386 | 81 |
| Test | 234 | 542 | 776 | 124 |

Seed 42; approximately 70/10/20 split. The same dialogue groups are used across all V2 tasks.

### Technique labels

The 11 original techniques are retained. Hard targets are positive if at least two annotators select a technique; soft targets use vote proportions among valid annotations. Unknown technique annotations are not treated as a twelfth technique. Annotation-aware masks exclude uncertain labels rather than treating every missing label as a negative. For the reconstructed hard mask, a label is known positive with >=2 votes, or known negative if votes plus unknown votes cannot reach 2; unknown-only positive dialogues are masked entirely. The reconstruction matched the saved validation targets and masks exactly; the original implementation was not recovered, so equivalence on unseen patterns is not guaranteed.

### Evidence labels and alignment

Marked fragments are aligned with turns in the original dialogue. Of 8,099 fragments, 8,021 aligned uniquely, 48 were ambiguous and 30 unmatched. Evidence is derived from annotation agreement, not simply inherited from a positive dialogue label. Confirmed positive turns and turns in unanimously negative dialogues form the strict classification set. Unmarked turns are not assumed to be true negatives. Single-positive and unknown cases are excluded from strict evaluation.

| Split | All turns | Strict negative | Strict positive | Strict total |
|---|---:|---:|---:|---:|
| Train | 17,842 | 3,250 | 1,289 | 4,539 |
| Validation | 2,439 | 442 | 169 | 611 |
| Test | 5,074 | 916 | 387 | 1,303 |

Ranking pairs use confirmed evidence and eligible unmarked turns within the same dialogue, subject to alignment constraints. There are 5,778 training pairs across 991 dialogues. Unmarked turns provide relative ranking supervision, not hard negative classification labels.

---

## Training

Research artifacts are stored under `NLP_Manipulation/v2` on Google Drive. Training was performed in notebooks rather than a single reproducible CLI. The local application does not execute these notebooks. Do not retrain or overwrite the final deployment merely to run the UI.

| Stage | Artifacts / notebook (where confirmed) |
|---|---|
| Source audit, annotation preservation, movie split | `data/processed/`, `data/splits/`, `reports/` |
| Binary baselines E0–E4 | `04_binary_baseline_models.ipynb`, `experiments/binary/` |
| Turn baseline E6 / E6a | `experiments/evidence/` |
| Contextual ranking E8 | `06_evidence_ranking.ipynb`, `data/evidence_ranking/`, `experiments/evidence_ranking/` |
| OOF and fusion E9 | `09b_evidence_aware_oof_training.ipynb`, `experiments/evidence_aware_dialogue/` |
| Technique classification E10 | `experiments/technique_classification/`, `E10_GPU_input.zip`, `E10_GPU_results.zip` |
| Final verification and evaluation | `final_evaluation/`, `E8_FINAL_TEST.zip`, `E8_FINAL_RESULTS.zip` |
| Deployment | `deployment/`, `FINAL_DEPLOYMENT.zip` |

Notebook filenames above are available research copies; exact final notebook inventory and a clean end-to-end rerun command are not established. The Drive directories `notebooks/` and `scripts/` were listed but their contents were not provided. Reproduction requires the original notebook sequence, source data and saved configuration files.
### Version 2 research notebooks

| Notebook | Research stage |
|---|---|
| [explore_v2](notebooks/v2/explore_v2.ipynb) | Original dataset exploration and preparation |
| [03_dataset_splitting](notebooks/v2/03_dataset_splitting.ipynb) | Movie-disjoint dataset splitting |
| [04_binary_baseline_models](notebooks/v2/04_binary_baseline_models.ipynb) | Binary classification baselines |
| [05_evidence_classification](notebooks/v2/05_evidence_classification.ipynb) | Turn-level evidence classification |
| [06_evidence_ranking](notebooks/v2/06_evidence_ranking.ipynb) | Contextual evidence ranking |
| [07_evidence_robustness](notebooks/v2/07_evidence_robustness.ipynb) | Robustness and experimental verification |
| [08_evidence_aware_dialogue](notebooks/v2/08_evidence_aware_dialogue.ipynb) | Evidence-aware dialogue modelling |
| [09b_evidence_aware_oof_training](notebooks/v2/09b_evidence_aware_oof_training.ipynb) | Out-of-fold training and fusion |
| [10_technique_classification](notebooks/v2/10_technique_classification.ipynb) | Multi-label technique classification |
| [11_final_test_evaluation](notebooks/v2/11_final_test_evaluation.ipynb) | Final held-out test evaluation |

Historical Version 1 experiments are available in [notebooks/v1](notebooks/v1/). They are retained to document the evolution of the research methodology and are not used by the final application.

### E0–E4: binary baselines

TF-IDF + Logistic Regression (E0) provides a lexical baseline. E1 uses original any-positive labels, E2 majority labels, E3 soft vote proportions. E1–E3 fine-tune RoBERTa with seed 42, four epochs, batch 8 and gradient accumulation 2. E4 is an incomplete balanced-majority experiment; no final result is claimed. E5 has no completed result in the supplied inventory.

### E8: contextual evidence and ranking

The evidence model uses RoBERTa-base, a single output logit, max length 512, batch 8, gradient accumulation 2, four epochs, learning rate 2e-5 and weight decay 0.01. Strict classification uses weighted binary cross-entropy (negative weight 0.6983, positive weight 1.7607). The ranking objective adds a softplus penalty for a confirmed evidence turn scoring below an eligible unmarked turn:

```text
L = L_classification + lambda * mean(softplus(logit_unmarked - logit_confirmed))
```

E8 control uses lambda=0; E8a uses 0.25; E8b uses 0.5. Ranking encourages ordering rather than assigning every unmarked turn a hard negative label. The deployed checkpoint is E8b seed 42, selected using validation macro-F1. Training and inference truncation policies differed; validation pairs did not exceed the limit. Final inference uses longest-first.

### E9: out-of-fold dialogue classification

Five group-disjoint folds within the training split produce out-of-fold (OOF) logits: each training example is scored by a head that did not train on that example. Logistic Regression fusion is fitted on these OOF features, not on test predictions. Research compared dialogue-only (D), contextual evidence (C) and ranking evidence (R) families, including CPU frozen-encoder and GPU fine-tuned variants. All 15 heads in each family collection (three families × five folds) were trained. The final CPU dialogue-only variant was selected for its operating-point trade-off and compact deployment, not because evidence fusion demonstrated a robust discrimination gain.

| Selected E9 configuration | Value |
|---|---|
| Encoder | RoBERTa-base frozen, CLS 768, max 256 |
| Head | 768 → 768 → 1, tanh, dropout 0.1 |
| Head training | 20 epochs, batch 64, AdamW, lr 0.001, weight decay 0.01 |
| Fusion | StandardScaler + LogisticRegression, balanced class weights, C=1, max_iter=2000 |
| Inference | Apply fusion to each fold logit, average five scores, threshold 0.5 |

### E10: multi-label technique classification

Each technique is an independent binary target. Weighted BCE with logits supports fractional annotation targets; masks remove unknown entries from loss aggregation. Positive weights are derived from training imbalance and capped at 10. E10d uses soft valid-annotation targets and weighted loss. The frozen head uses 20 maximum epochs, batch 64, learning rate 0.001, weight decay 0.01, seed 42; best validation checkpoint at epoch 15. GPU alternatives fine-tuned RoBERTa with max length 256, batch 8, accumulation 2, four epochs, lr 2e-5, weight decay 0.01 and fp16. Selection uses validation macro-F1 at threshold 0.5, not test tuning.

---

## Evaluation

### Protocol

- V2 model selection and thresholds use validation only; the final test split is held out from V2 fitting and selection. The historical V1 work used the same corpus, so this is not an external benchmark.
- Binary evaluation uses majority targets. Technique metrics use hard majority targets and valid-label masks. Evidence classification evaluates only strict labels, with predictions generated once for all turns.
- Macro-F1 averages class F1 values equally; micro-F1 aggregates decisions. ROC-AUC measures ranking discrimination; average precision (AP) summarizes precision-recall ranking. Neither guarantees good performance at threshold 0.5.
- Localization evaluates dialogues with confirmed positive turns. Hit@k checks whether at least one confirmed turn is in the top k; MRR averages reciprocal first-positive rank. Pairwise accuracy compares confirmed versus unmarked turns within each eligible dialogue, gives ties half credit and averages across dialogues.

### Binary model selection (validation, N=386)

| Model | Macro-F1 | ROC-AUC | FPR |
|---|---:|---:|---:|
| E0 TF-IDF + LR | 0.614 | 0.693 | 0.564 |
| E1 original labels | 0.578 | 0.692 | 0.778 |
| E2 majority | 0.635 | 0.711 | 0.624 |
| E3 soft | 0.625 | 0.719 | 0.615 |
| E9 GPU balanced ranking | 0.648 | 0.716 | 0.385 |
| E9 CPU base | 0.645 | 0.725 | 0.564 |
| **E9 CPU balanced dialogue** | 0.632 | 0.724 | 0.350 |

The chosen E9 is not the highest validation macro-F1 candidate. It reduces false positives at the cost of recall. The comparison does not establish a statistically significant discrimination improvement over all baselines.

### Evidence ranking (validation, three seeds)

| Metric | Control mean ± SD | E8b mean ± SD |
|---|---:|---:|
| Accuracy | 0.769 ± 0.026 | 0.800 ± 0.017 |
| Macro-F1 | 0.729 ± 0.001 | 0.759 ± 0.009 |
| Positive F1 | 0.627 ± 0.031 | 0.662 ± 0.022 |
| ROC-AUC | 0.847 ± 0.012 | 0.859 ± 0.007 |
| FPR | 0.210 ± 0.098 | 0.167 ± 0.098 |

Paired movie-group bootstrap (2,000 replicates, fixed three seeds) estimated macro-F1 difference +0.0304, 95% interval [0.0113, 0.0511], and FPR difference -0.0430 [-0.0677, -0.0200]. AUC and AP intervals include zero. These are validation comparisons, not independent test confidence intervals; no multiple-comparison correction was applied.

### Technique model selection (validation)

| Experiment | Macro-F1 | Macro AP | Macro AUC |
|---|---:|---:|---:|
| E10a hard BCE | 0.079 | 0.247 | 0.742 |
| E10b hard weighted | 0.241 | 0.241 | 0.743 |
| E10c soft BCE | 0.105 | 0.256 | 0.763 |
| **E10d soft weighted** | 0.315 | 0.261 | 0.762 |
| E10e fine-tuned soft weighted | 0.212 | 0.255 | 0.807 |
| E10f fine-tuned soft BCE | 0.068 | 0.219 | 0.770 |
| E10g fine-tuned moderate weighting | 0.218 | 0.222 | 0.793 |

E10e has better AUC but worse fixed-threshold macro-F1. E10d was selected for macro-F1/AP and compact shared-encoder deployment. Rare-class estimates are unstable; weighting increases recall but can create many false positives. Soft/hard comparisons also differ in masks and checkpoint epochs, so the effect of soft targets alone is not isolated.

### Held-out test: binary and evidence

| Metric | E9 binary | E8b evidence |
|---|---:|---:|
| Accuracy | 0.6946 | 0.7882 |
| Balanced accuracy | 0.6915 | 0.7829 |
| Macro-F1 | 0.6682 | 0.7622 |
| Positive F1 | 0.7618 | 0.6835 |
| Negative F1 | 0.5745 | 0.8408 |
| Positive precision | 0.8366 | 0.6144 |
| Positive recall | 0.6993 | 0.7700 |
| Specificity | 0.6838 | 0.7959 |
| FPR | 0.3162 | 0.2041 |
| ROC-AUC | 0.7449 | 0.8591 |
| AP | 0.8611 | 0.6830 |

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| E9 | 160 | 74 | 163 | 379 |
| E8b | 729 | 187 | 89 | 298 |

E9 majority-positive baseline on this test has accuracy 542/776 = 0.6985 and macro-F1 0.4112. E9 improves macro-F1 but not raw accuracy. E9 validation macro-F1 was 0.6324; E8b consistent-all validation macro-F1 was 0.7507. The two tasks have different evaluation populations and should not be ranked as if they were the same classifier.

### Held-out test: techniques

| Metric | Validation | Test |
|---|---:|---:|
| Macro-F1 | 0.3150 | 0.2289 |
| Micro-F1 | 0.3257 | 0.3267 |
| Macro precision | 0.2912 | 0.1544 |
| Macro recall | 0.5379 | 0.4842 |
| Macro AP | 0.2615 | 0.1940 |
| Micro AP | 0.2435 | 0.2561 |
| Macro AUC | 0.7622 | 0.7583 |
| Macro FPR | 0.1734 | 0.1729 |
| Hamming loss | 0.1752 | 0.1751 |
| Subset accuracy | 0.1699 | 0.1790 |

8,453 valid test label decisions; subset accuracy uses 743 fully labelled dialogues only. Ten of 11 techniques have at least one true positive.

| Technique | Support | Precision | Recall | F1 | AP | AUC |
|---|---:|---:|---:|---:|---:|---:|
| Persuasion or Seduction | 154 | 0.346 | 0.799 | 0.483 | 0.452 | 0.773 |
| Accusation | 78 | 0.182 | 0.603 | 0.280 | 0.241 | 0.731 |
| Denial | 17 | 0.147 | 0.294 | 0.196 | 0.121 | 0.800 |
| Evasion | 19 | 0.053 | 0.105 | 0.070 | 0.061 | 0.717 |
| Feigning Innocence | 9 | 0.115 | 0.333 | 0.171 | 0.068 | 0.774 |
| Rationalization | 45 | 0.112 | 0.533 | 0.185 | 0.146 | 0.699 |
| Playing Victim Role | 14 | 0.069 | 0.357 | 0.116 | 0.043 | 0.681 |
| Playing Servant Role | 5 | 0.000 | 0.000 | 0.000 | 0.078 | 0.722 |
| Shaming or Belittlement | 91 | 0.237 | 0.868 | 0.373 | 0.340 | 0.800 |
| Intimidation | 72 | 0.304 | 0.667 | 0.417 | 0.370 | 0.822 |
| Brandishing Anger | 30 | 0.132 | 0.767 | 0.225 | 0.213 | 0.822 |

Playing Servant Role has only five positive test examples and zero true positives. Shaming has recall 0.868 but precision 0.237; rationalization produces 190 false positives and 24 true positives. The model is suitable only for exploratory suggestions.

### Evidence localization and joint evaluation

| Localization metric | Test |
|---|---:|
| Hit@1 | 0.6752 (212/314) |
| Hit@3 | 0.9363 (294/314) |
| MRR | 0.8082 |
| Pairwise accuracy | 0.9008 (301 eligible dialogues) |

All 5,074 test turns were scored once. Localization is evaluated on confirmed-positive dialogues, not all 776 dialogues. Unmarked turns used for relative comparisons are not verified negatives.

| Joint diagnostic (776 dialogues) | Count / rate |
|---|---:|
| Binary positive | 453 |
| At least one predicted technique | 660 |
| At least one predicted evidence turn | 617 |
| Binary/evidence agreement | 72.16% |
| Binary/technique agreement | 69.97% |
| Binary negative with evidence | 190 |
| Binary positive without evidence | 26 |
| Binary negative with techniques | 220 |
| Binary positive without techniques | 13 |

Agreement is **not accuracy**. Predictions are not modified to force agreement. The joint evaluation combines saved predictions by dialogue ID; it is not a separate human-annotated end-to-end benchmark.

### Plots and result files

The following paths refer to the research workspace. Include the corresponding files when publishing the README alongside the research results.

![E9 test confusion matrix](research/v2/final_evaluation/reports/E9_test_confusion_matrix.png)

![E10d test per-technique F1](research/v2/final_evaluation/reports/E10d_test_per_class_f1.png)

| Report | Path |
|---|---|
| Binary metrics | `research/v2/final_evaluation/reports/E9_test_metrics.json` |
| Technique metrics | `research/v2/final_evaluation/reports/E10d_test_metrics.json` |
| Technique per-class metrics | `research/v2/final_evaluation/reports/E10d_test_per_class.csv` |
| Evidence metrics | `research/v2/final_evaluation/evidence_and_joint/E8_test_metrics.json` |
| Localization | `research/v2/final_evaluation/evidence_and_joint/E8_test_localization_metrics.json` |
| Joint diagnostics | `research/v2/final_evaluation/evidence_and_joint/end_to_end_metrics.json` |
| Ranking comparisons | `research/v2/reports/evidence_ranking/e8_comparison.csv` |
| Technique comparisons | `research/v2/reports/technique_classification/e10_comparison.csv` |

### Leakage check and deployment verification

The final split audit reports zero overlaps for dialogue ID, movie group, safe split group and normalized text hash across all three pairwise split comparisons. Near-duplicate and containment reviews informed group merging; this is not proof that all semantic duplicates are absent. The 132 unknown-source dialogues are kept outside the main split.

Restored E9 heads and E10d architecture reproduced saved validation predictions. Regenerated shared embeddings produced zero binary and technique decision mismatches on 386 validation dialogues (4,246 technique outputs). E8 weights and 63 selected validation turns were verified; the entire E8 validation inference was not rerun. Earlier strict-versus-all evidence predictions differed slightly, including one threshold crossing; final evaluation scores all turns once. Model selection and thresholds were frozen before final V2 test inference. The deployment manifest records hashes and sizes; the runtime health endpoint does not revalidate hashes.

90/776 test dialogues exceeded the shared encoder's 256-token limit. No test evidence pair exceeded 512 tokens. Local CPU and Kaggle GPU outputs have not been exhaustively compared. The UI and API were demonstrated on a prepared dialogue; no automated regression suite or fresh-machine installation benchmark is claimed.

---

## Project layout

```text
linguistic-manipulation-detector/
├── README.md
├── requirements.txt
├── .gitignore
├── service/
│   ├── app_v2.py
│   ├── inference_v2.py
│   └── static/
│       ├── index.html
│       ├── style.css
│       └── script.js
├── notebooks/
│   ├── v1/
│   └── v2/
├── research/
│   ├── v1/
│   │   ├── audit_results/
│   │   ├── reports/
│   │   ├── scripts/
│   │   └── service/
│   └── v2/
│       ├── data/
│       ├── deployment/
│       ├── experiments/
│       ├── final_evaluation/
│       └── reports/
├── docs/
│   └── Manipulation_Detector_Presentation.pptx
└── deployment/    # Downloaded separately
```

- **service/** — final Version 2 application, inference pipeline and web interface.
- **notebooks/v1/** — six historical research notebooks.
- **notebooks/v2/** — ten notebooks covering dataset preparation, classification, ranking, robustness and final evaluation.
- **research/v1/** — historical experiments, reports, audit results and legacy application code.
- **research/v2/** — experiment configurations, data manifests, evaluation metrics, comparison tables and visualizations.
- **research/v2/deployment/** — reference configurations for the selected models, not executable model weights.
- **docs/** — project defense presentation.
- **deployment/** — pretrained model bundle downloaded separately and excluded from Git.

The research notebooks preserve the original Google Colab and Kaggle workflows. Some paths and intermediate dependencies require adjustment before rerunning the experiments. The repository documents the research process but does not provide a fully automated end-to-end training pipeline.

The original datasets and large intermediate training artifacts are not included. The final local application can be executed independently of the research notebooks using the downloaded deployment bundle.

## Known limits

- **Domain shift:** training and testing use English movie dialogue; real conversations, other languages and other domains have not been benchmarked.
- **Annotation ambiguity:** majority agreement is a proxy for perceived manipulation, not proof of actual intent. Cultural and interpersonal context may be missing.
- **Technique reliability:** macro precision 0.154 and macro-F1 0.229 on test; rare techniques are particularly unreliable.
- **Context limits:** dialogue encoding truncates at 256 tokens; evidence sees only two turns on each side and a 512-token pair limit. Future context means this is retrospective analysis, not streaming detection.
- **Independent outputs:** binary, technique and evidence predictions can disagree. No joint consistency training or calibrated probability of actual intent is established.
- **Parser:** requires speaker labels, treats pipes as separators and may interpret colon-prefixed lines as new speakers. No automatic diarization or language detection.
- **Runtime:** CPU-only implementation, per-request model loading, serialized inference; no throughput/load benchmark, authentication or production security audit. Bind to localhost for the intended use.
- **Evaluation:** no external benchmark or comprehensive bias audit; historical V1 used the same source corpus. No independent validation of psychological intent.

## Roadmap

Improve rare-technique annotation coverage and precision; investigate longer dialogue context and speaker-aware representations; evaluate on independently collected real conversations; test calibration and threshold policies on separate validation data; add reproducible training entry points, automated API tests and deployment packaging. These are proposed improvements, not implemented features.

## License and credits

Academic project for Introduction to NLP. Dataset: MentalManip (Wang et al., 2024), distributed through [the dataset repository](https://huggingface.co/datasets/pauladroghoff/manipulative-language-detection). Pretrained model: [FacebookAI/RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base). Libraries: PyTorch, Hugging Face Transformers, scikit-learn, FastAPI and their dependencies. Consult upstream terms before redistributing data or model weights. No project-wide licence is asserted without an explicit licence file.

## Model Weights and Local Deployment

The trained model weights are stored separately from the GitHub repository due to their size (approximately 971 MiB before compression).

### Download

[Download FINAL_DEPLOYMENT.zip from Google Drive](https://drive.google.com/file/d/1e9LG-BNwFkEClsHmQb4if5de2OB836u3/view?usp=drive_link)

Extract the archive into the repository root. Make sure the resulting structure is:

```text
deployment/
├── binary/
├── evidence/
├── shared_frozen_encoder/
├── techniques/
├── deployment_manifest.json
└── system_config.json
```

### Installation and execution

Python 3.11 is recommended.

Clone the repository and open its root directory.

Create a virtual environment:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

Install the required dependencies:

```powershell
python -m pip install -r requirements.txt
```

Start the local application:

```powershell
python -m uvicorn service.app_v2:app --host 127.0.0.1 --port 8000
```

Open the application in your browser:

- Web interface: http://127.0.0.1:8000
- Interactive API documentation: http://127.0.0.1:8000/docs

The application supports CPU inference and does not require additional model training.

### Usage

Enter an English dialogue using a separate line for each utterance:

```text
Person1: If you really cared about me, you would help me.
Person2: I have my own problems.
Person1: After everything I have done for you, this is how you repay me?
```

Submit the dialogue for analysis. The application returns three independent outputs:

- Binary manipulation prediction.
- Potential manipulation techniques.
- Contextual evidence scores and ranked utterances.

The results represent model predictions rather than verified evidence of a speaker's intentions.
