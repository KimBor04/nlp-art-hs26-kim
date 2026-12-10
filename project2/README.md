# NLP Project 2 — Transformers for Abductive Commonsense Reasoning

**HSLU · Natural Language Processing · HS26**

This project continues [Project 1](../readme.md) on **abductive commonsense reasoning** using the ART (Abductive Reasoning in Narrative Text) dataset. Given the beginning and end of a short story, a model must choose which of two hypotheses provides the more plausible explanation of what happened between the observations.

We compare two supervised Transformer models with the **same pairwise BERT-Base architecture**, initialized either randomly or with pretrained weights, and investigate **Qwen3-8B** through prompt engineering without updating its parameters. Experiments include hyperparameter optimization, seed robustness, input ablations, hypothesis-order robustness, calibration, distribution-shift analysis and LLM decoding strategies.

## Key results

The primary configurations below were selected using validation data, not by maximizing official test accuracy. All test results use the same 1,532 ART examples.

| Model | Validation accuracy | Test accuracy | Test macro-F1 | Validation-to-test drop |
|---|---:|---:|---:|---:|
| Random BERT-Base — Optuna trial 3, seed 42 | 65.50% | 53.85% | 0.5380 | 11.65 pp |
| Pretrained BERT-Base — Optuna trial 1, seed 42 (A_best) | 85.50% | 57.70% | 0.5770 | 27.80 pp |
| Qwen3-8B — P03 zero-shot chain-of-thought | **89.50%** | **74.22%** | **0.7421** | 15.28 pp |

For Qwen3-8B, the reported full-validation score combines the 200-example prompt-development subset and the disjoint 800-example selection subset. Its **independent prompt-selection accuracy is 88.875%**. The pretrained BERT result is the validation-selected reference from the three-checkpoint diagnostic test comparison.

**Main findings:** Pretraining improves validation accuracy by 20.00 percentage points compared with randomly initialized BERT, but test accuracy improves by only 3.85 pp. Qwen3-8B achieves the highest test accuracy, outperforming the selected pretrained BERT by 16.51 pp (using unrounded scores). All three models lose accuracy on test, suggesting that strong validation performance is not sufficient evidence of robust generalization.

**Exploratory results:** Random BERT trial 0 reached 54.83% test accuracy, and pretrained BERT checkpoint C_late reached 59.01%. These are the highest observed test scores within their respective BERT comparisons, not replacements for the validation-selected reference checkpoints.

## 1. Task and dataset

Each ART example contains:

- **O1:** First observation (story beginning).
- **O2:** Second observation (story ending).
- **H1 / H2:** Two candidate explanations for the events between O1 and O2.
- **Label:** The correct hypothesis, 1 or 2 in the source data.

**Dataset:** [amarfurt/art-nlp-hs26 on Hugging Face](https://huggingface.co/datasets/amarfurt/art-nlp-hs26)

| Official split | Examples | H1 correct | H2 correct | Purpose |
|---|---:|---:|---:|---|
| Train | 16,801 | 8,461 | 8,340 | Supervised model training; source of few-shot examples |
| Validation | 1,000 | 508 | 492 | BERT tuning and checkpoint selection; LLM development and selection |
| Test | 1,532 | 781 | 751 | Official evaluation and explicitly marked diagnostic comparisons |

```python
from datasets import load_dataset

dataset = load_dataset("amarfurt/art-nlp-hs26")
```

The task is binary **multiple-choice classification**, not independent yes/no classification of each hypothesis. Although the dataset metadata lists three ClassLabel names (`0`, `1`, `2`), only labels 1 and 2 occur in the splits. For BERT, source labels are mapped from `{1, 2}` to `{0, 1}`. For Qwen, generated answers are mapped back to the original hypothesis numbers before evaluation.

A uniform random guess has expected accuracy 50%. Always choosing H1 achieves 50.98% on test. The classes are nearly balanced, so accuracy is informative; macro-F1 and per-class recall additionally expose class-specific failures.

## 2. Preprocessing and input representation

Reusable preprocessing is implemented in [`src/data_loader.py`](src/data_loader.py) and verified in Notebook 01.

### BERT tokenization

- Tokenizer: `google-bert/bert-base-uncased` (WordPiece), including for the randomly initialized model.
- Preserve punctuation, negation and word order; no stemming, lemmatization or stopword removal.
- Use the pretrained tokenizer's vocabulary, not a new vocabulary learned from ART and not the frozen fastText vectors from Project 1.
- Encode each candidate as a separate sequence, placing its hypothesis between the two observations.

```text
Candidate 1: [CLS] O1 [SEP] H1 [SEP] O2 [SEP]
Candidate 2: [CLS] O1 [SEP] H2 [SEP] O2 [SEP]
```

Each candidate contains both observations and exactly one hypothesis. `[CLS]` supplies the representation used by the scoring head; `[SEP]` marks boundaries. No explicit `token_type_ids` are passed, so BERT uses its default single segment type. This is a design decision, not a requirement that BERT supports three segment IDs.

**Why this representation?** It mirrors the chronological structure of the reasoning task and allows the shared encoder to evaluate each proposed explanation in context. Neither candidate is given a dedicated classifier head or a learned answer-position embedding. The candidates interact through the final two-score competition, not through cross-candidate attention.

### Sequence lengths and padding

| WordPiece length statistic | Train | Validation | Test |
|---|---:|---:|---:|
| Mean candidate length (including special tokens) | 34.59 | 34.97 | 34.86 |
| 95th percentile | 44 | 45 | 45 |
| Maximum | 66 | 60 | 62 |

The configured maximum is **128 tokens per candidate**. No candidate exceeds it in the checked splits. The data loader raises an error rather than silently truncating an overlength example. A batch is dynamically padded to its longest candidate, not to 128 tokens every time.

| Tensor | Shape | Meaning |
|---|---|---|
| `input_ids` | `[B, 2, L]` | Two tokenized candidate sequences per example |
| `attention_mask` | `[B, 2, L]` | 1 for real tokens, 0 for padding |
| `labels` | `[B]` | Correct candidate index, 0 or 1 |
| `logits` | `[B, 2]` | One unnormalized score for each candidate |

Here `B` is the number of ART examples, and `L` is the longest candidate in the batch. Padding masks prevent padded positions from contributing as normal attention keys. The length limit leaves room for the observed examples without unnecessarily increasing the cost of attention, which grows quadratically with sequence length.

## 3. Model architectures

### Pairwise BERT-Base — random and pretrained initialization

Both supervised models use [`ARTPairwiseBERT`](src/models.py). Notebook 02 verifies that they have the same architecture and parameter count, different initial encoder weights, and that the classifier can be initialized identically for the architecture comparison.

| Component | Configuration |
|---|---|
| Encoder | BERT-Base, bidirectional Transformer encoder |
| Transformer layers | 12 |
| Hidden dimension | 768 |
| Attention heads | 12 (64 dimensions per head) |
| Feed-forward intermediate dimension | 3,072 |
| Pooling | Final hidden state of `[CLS]`; no BERT pooler |
| Scoring head | Dropout followed by `Linear(768, 1)` |
| Total parameters | 108,892,417 in each variant |
| Trainable parameters | All encoder and classifier parameters |

```text
Input: [B, 2, L]
   ↓ reshape
[B × 2, L] + attention mask
   ↓ shared BERT encoder
[B × 2, L, 768]
   ↓ take final-layer [CLS] representation
[B × 2, 768]
   ↓ dropout + shared Linear(768, 1) in FP32
[B × 2, 1]
   ↓ reshape
[B, 2] logits → argmax → H1 or H2
```

The random model uses `BertModel(config, add_pooling_layer=False)` and learns encoder weights from ART supervision. The pretrained model uses `BertModel.from_pretrained(...)` and fine-tunes the encoder and newly initialized classification head. Both use the same pretrained WordPiece tokenizer, so **random initialization refers to the model weights, not to the tokenizer**.

The pretrained encoder already contains representations learned from large text corpora. Its original masked-language-model, next-sentence-prediction and pooler weights are not needed by this classification architecture. The new scoring head learns ART-specific plausibility.

### Why shared candidate scoring?

For a shared scalar scoring function `s`, the model computes:

```text
logits(O1, O2, H1, H2) = [s(O1, H1, O2), s(O1, H2, O2)]
```

Swapping H1 and H2 should swap the logits in evaluation mode. This is **permutation equivariance**: the output indices change, but the semantic choice should remain the same. It is not invariance of the raw class index. Dropout is disabled during evaluation; finite-precision effects and tied logits can still affect the discrete `argmax` decision. In particular, `argmax` returns the first index for exact ties.

### Qwen3-8B — prompted LLM

| Component | Configuration |
|---|---|
| Model | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) |
| Architecture | Decoder-only causal Transformer |
| Parameters | 8,190,735,360 |
| Trainable parameters in this project | 0 |
| Quantization | bitsandbytes LLM.int8 (8-bit) |
| Non-quantized dtype | FP16 |
| Inference hardware | GPUHub NVIDIA A16 |
| Frozen model revision | `b968826d9c46dd6066d109eabc6255188de91218` |

Unlike BERT, Qwen produces answer tokens autoregressively instead of two classifier logits. No fine-tuning, LoRA, optimizer or backpropagation is used. Quantization reduces memory requirements, not the logical parameter count; it may affect inference results. The two BERT variants are a controlled architectural comparison, whereas Qwen differs in architecture, scale, pretraining, instruction training and evaluation method. Its advantage cannot be attributed to one of these factors alone.

## 4. Supervised BERT training and model selection

The reusable training implementation is in [`src/training.py`](src/training.py). Notebook 03 covers random initialization; Notebook 04 covers pretrained initialization.

### Selected configurations

| Setting | Random BERT — trial 3 | Pretrained BERT — trial 1 |
|---|---:|---:|
| Seed | 42 | 42 |
| Learning rate | 3.31835e-5 | 4.316e-5 |
| Weight decay | 0.029933 | 0.035920 |
| Classifier dropout | 0.1 | 0.0 |
| Micro-batch size (ART examples) | 4 | 4 |
| Gradient accumulation steps | 4 | 4 |
| Effective batch size | 16 | 16 |
| Optimizer | AdamW | AdamW |
| Loss | Cross-entropy | Cross-entropy |
| Maximum epochs | 10 | 10 |
| Early-stopping patience | 3 | 3 |
| Warmup ratio | 5% | 5% |
| Maximum gradient norm | 1.0 | 1.0 |
| Checkpoint selection | Validation accuracy | Validation accuracy |
| Selected epoch | 3 | 2 |
| Selected validation loss | 0.651884 | 0.413452 |

The learning-rate schedule warms up linearly and then decays linearly over the configured optimizer-update budget. With 16,801 training examples and effective batch size 16, there are 1,051 optimizer updates per epoch, up to 10,510 in the configured ten-epoch budget (525 warmup updates). Early stopping may end a run before the full schedule is exhausted.

**Implementation decisions and rationale:**

- **Cross-entropy:** compares the two logits against the correct candidate index; no softmax is needed before `CrossEntropyLoss`. Softmax is applied for confidence diagnostics.
- **AdamW:** adaptive optimization with decoupled weight decay; learning rate and weight decay are tuned separately for random and pretrained initialization.
- **Gradient accumulation:** a physical batch of four examples produces eight candidate sequences. Four micro-batches give an effective batch of 16 examples (32 candidate sequences), reducing memory pressure. Loss gradients are weighted by the number of examples and normalized by the actual accumulated sample count, including the last incomplete accumulation window.
- **Mixed precision:** BF16 autocast on supported CUDA GPUs, otherwise FP32. The scoring head and loss computation use FP32; this improves numerical robustness. BF16 does not imply that the stored model weights are all BF16.
- **Gradient clipping and warmup:** limit unstable updates; the maximum norm is 1.0 and the initial learning rate increases gradually.
- **Validation checkpointing:** final tuning selects the highest validation accuracy, breaking ties with lower validation loss. Earlier experiments also used minimum validation loss. The chosen checkpoint is restored after training, rather than automatically using the last epoch.
- **Reproducibility:** seed Python, NumPy and PyTorch, and seed the training DataLoader generator in tuning runs. Three seeds assess variability; seeds alone do not guarantee bitwise reproducibility across hardware or precision modes.

### Random BERT experiments

The initial full-data training run R1 reached only 51.10% validation accuracy. Smoke tests, a 128-example training diagnostic, class prediction checks and precision checks investigated whether the problem originated from the pipeline or the optimization. Subsequent experiments varied learning rate, effective batch size and classifier dropout before Optuna TPE optimization.

| Effective batch size | Validation accuracy at loss-selected checkpoint | Validation loss |
|---|---:|---:|
| 8 | 63.40% | 0.621571 |
| 16 | 62.50% | 0.620902 |
| 32 | 63.90% | 0.620989 |

The batch-size comparison favors 16 by loss, not accuracy. The dropout comparison achieved 63.50%, 64.90% and 64.40% accuracy for classifier dropout 0.0, 0.1 and 0.2, respectively; the minimum-loss run used 0.0. The final accuracy-oriented Optuna configuration uses dropout 0.1 and effective batch size 16. This distinction matters when explaining why the grid-search winner and the final settings are not always the same.

The Optuna study varies learning rate and weight decay using a Tree-structured Parzen Estimator (TPE), with validation accuracy as its objective. Trial 3 achieves 65.50% validation accuracy; trials 0 and 8 are evaluated later as exploratory comparisons. Some learning rates produce near-chance results, illustrating optimization sensitivity when learning BERT from scratch on a relatively small labeled dataset.

### Pretrained BERT experiments

Notebook 04 contains learning-rate, effective-batch-size, classifier-dropout and weight-decay grid searches followed by a 12-completed-trial Optuna TPE study. The pretrained study searches learning rates from `8e-6` to `8e-5` and weight decay from 0.0 to 0.06, using log-scale sampling for learning rate.

| Optuna trial | Validation accuracy | Validation loss | Selected epoch |
|---|---:|---:|---:|
| 1 (selected) | **85.50%** | 0.413452 | 2 |
| 10 | 85.10% | 0.430795 | 2 |
| 3 | 85.00% | 0.525029 | 4 |

These experiments demonstrate the value of pretrained initialization for data-efficient supervised learning. They do not imply that pretraining solves the distribution-shift problem.

### Multi-seed validation robustness

| Seed | Random BERT trial 3 | Pretrained BERT trial 1 |
|---|---:|---:|
| 42 | 65.50% | 85.50% |
| 123 | 65.00% | 83.70% |
| 2026 | 66.20% | 84.40% |
| Mean | 65.57% | **84.53%** |
| Sample standard deviation | 0.60 pp | 0.91 pp |

The seed-42 checkpoints are retained for the primary test comparison. These three-seed results quantify validation variability, not test variability.

## 5. BERT official test results and exploratory checkpoints

| Model / checkpoint | Validation accuracy | Test accuracy | Test loss | Test macro-F1 | Mean test confidence |
|---|---:|---:|---:|---:|---:|
| Random trial 3 (selected) | 65.50% | 53.85% | 1.0282 | 0.5380 | 77.75% |
| Pretrained A_best (selected reference) | 85.50% | 57.70% | 1.5501 | 0.5770 | 87.89% |
| Random trial 0 (exploratory) | 65.30% | 54.83% | 0.9511 | 0.5482 | — |
| Random trial 8 (exploratory) | 63.00% | 53.66% | 0.7913 | 0.5364 | — |
| Pretrained B_intermediate (exploratory) | 85.00% | 57.64% | 2.1021 | 0.5764 | 90.94% |
| Pretrained C_late (exploratory) | 85.40% | 59.01% | 4.4405 | 0.5901 | 96.04% |

`A_best`, `B_intermediate` and `C_late` are checkpoints from different configurations, not successive epochs of a single training run. C_late is the learning-rate-grid checkpoint with LR `5e-5` at epoch 9. It achieves the highest observed BERT test accuracy but has substantially worse loss and higher confidence. These measurements cannot establish that longer training caused its test improvement. Choosing it because of test accuracy would change the selection protocol and introduce test-set selection bias.

The random model correctly classifies 825/1,532 examples; the pretrained reference correctly classifies 884/1,532. The pretrained reference's lower validation loss but higher test loss than random BERT illustrates why accuracy and cross-entropy are complementary: accuracy counts correct decisions, while cross-entropy also penalizes the probability assigned to the correct class, particularly confident mistakes.

## 6. BERT generalization and diagnostic experiments

Notebook 05 uses the frozen validation-selected pretrained checkpoint (`optuna_pretrained_t001_s42.pt`) as its reference. Additional trained diagnostic models are explicitly distinguished from input perturbations of the frozen model.

### 6.1 Dataset shift and shortcut baselines

The lexical analysis uses lowercase regex-based word tokens, distinct from the WordPiece tokens used by BERT. Hypothesis similarity is Jaccard similarity between the two hypothesis token sets: intersection size divided by union size. Length difference is the absolute difference in their word-token counts.

| Statistic | Train | Validation | Test |
|---|---:|---:|---:|
| Mean hypothesis Jaccard similarity | 0.5627 | 0.5779 | **0.1707** |
| Mean absolute hypothesis length difference | 1.1413 | 1.0360 | **2.9974** |
| Higher lexical-overlap heuristic accuracy | 59.18% | 58.70% | 51.44% |
| Shorter-hypothesis heuristic accuracy | 54.02% | 54.30% | 50.33% |

Exact normalized full-example and observation-pair checks found no overlap between the official splits. Near-duplicate TF-IDF analysis also found no cross-split matches at the tested 0.90 similarity threshold. These checks reduce concern about direct duplication but do not prove an absence of all leakage or semantic overlap.

A logistic regression classifier predicting which dataset split an example belongs to achieves the following balanced accuracies using lexical features:

| Comparison | All features | Hypothesis similarity only |
|---|---:|---:|
| Train vs. validation | 51.09% | 52.00% |
| Train vs. test | 85.04% | 84.25% |
| Validation vs. test | 86.27% | 85.74% |

Train and validation look similar under these features; test is distinguishable. This is evidence of distribution shift in measured characteristics, not proof of its original cause.

Reweighting validation similarity bins to the test proportions changes full-input BERT validation accuracy from 85.50% to 80.42%, leaving a 22.72 pp gap to actual test performance. Length-difference standardization leaves 24.82 pp. The measured composition changes account for only part of the gap, and the two estimates should not be added together.

### 6.2 Input ablations and shortcut learning

The following experiments change inference inputs without retraining the reference BERT:

| Input | Validation accuracy | Test accuracy |
|---|---:|---:|
| Full input (O1, H, O2) | 85.50% | 57.70% |
| Hypotheses only | 75.40% | 53.85% |
| Observation 1 only + hypotheses | 78.60% | 56.66% |
| Observation 2 only + hypotheses | 81.50% | 56.01% |
| Shuffled observation pairs + hypotheses | 72.10% | 52.81% |

High validation accuracy without meaningful observations suggests that the model exploits information in the hypotheses themselves. Full context still improves performance (10.10 pp on validation, 3.85 pp on test relative to hypotheses only). Perturbed inputs may be out of distribution, so ablation results alone cannot establish exactly how the model reasons.

A separately **trained hypotheses-only pretrained BERT** achieves 77.40% validation and 56.27% test accuracy. Unlike the inference-only ablation, this model can adapt its weights to the restricted input; the result is stronger evidence that learnable hypothesis-only signals exist. Its test loss (4.5086) and mean confidence (96.05%) show severe overconfidence.

### 6.3 Hypothesis-order robustness

| Model | Evaluation split | Prediction swap consistency |
|---|---|---:|
| Random BERT | Validation (1,000) | 99.90% |
| Pretrained BERT | Validation (1,000) | 99.90% |
| Pretrained BERT | Test (1,532) | 100.00% |

Swap consistency checks whether swapping the candidate order flips the predicted index, not whether the answer is correct. For both BERT models the validation inconsistency is attributable to one exact score tie on identical hypotheses. The random model's non-tied consistency is 100%; the pretrained test has no ties. The reported maximum logit deviation under swapping is zero at the displayed precision. These results verify the intended shared-scoring symmetry, not reasoning accuracy.

### 6.4 Confidence and calibration

| Full-input pretrained BERT metric | Validation | Test |
|---|---:|---:|
| Accuracy | 85.50% | 57.70% |
| Mean maximum softmax probability | 89.73% | 87.89% |
| Expected Calibration Error (ECE) | 4.86% | 30.18% |
| Binary Brier score | 0.1129 | 0.3461 |
| Confidence AUROC | 0.7655 | 0.5503 |

ECE measures the weighted difference between average confidence and empirical accuracy across confidence bins. The Brier score measures squared probability error; lower is better. Confidence AUROC measures how well confidence ranks correct predictions above incorrect predictions. Mean confidence is not a guarantee of correctness: on test, even the subset with at least 99% confidence has only 61.90% accuracy (32.38% coverage).

A reproducibility check also observes one different prediction when the evaluation batch size changes. Numerical precision can affect close decisions; small differences in repeated loss or accuracy measurements should be documented rather than treated as new model improvements.

### 6.5 Controlled internal holdouts

Three diagnostic models use 13,440 examples from the original training split and an internal holdout of 3,361 examples. They share the model family and training budget of two epochs; the original official validation split selects checkpoints, not the internal holdout.

| Holdout strategy | Internal holdout accuracy | Official validation accuracy (diagnostic evaluation) | Official test accuracy |
|---|---:|---:|---:|
| Random split (D1) | 85.03% | 83.70% | 55.35% |
| Observation-grouped split (D5) | 84.97% | 84.50% | 56.01% |
| Low-similarity split (D9) | 78.93% | 83.40% | 57.70% |

The grouped split prevents the same normalized observations from crossing its internal train/holdout boundary (0% overlap vs. 10.03% in the random split). The low-similarity split deliberately places lexically dissimilar hypothesis pairs in its holdout and maintains class balance. The models are evaluated on different internal holdouts, so their aggregate holdout accuracies are not a direct paired comparison. On 691 commonly unseen examples for the grouped and similarity models, accuracies are 82.78% and 77.28%, respectively. These experiments support the relevance of lexical distribution shift but do not yield a reliable improvement over the reference's official test accuracy.

## 7. LLM prompt engineering and selection

Notebook 06 investigates Qwen3-8B using fixed pretrained weights. The project uses the model's chat template, its tokenizer, batched autoregressive generation and strict answer parsing. Prompt variants alter the instructions, answer labels, example demonstrations, reasoning requirements or decoding policy. No query gold labels are included in the prompt; a label-flipping sanity check verifies this for the reasoning templates.

### 7.1 Experimental protocol

The original validation split is divided into **200 development examples** and **800 disjoint selection examples**. The development subset is used for prompt and decoding experiments. Five shortlisted configurations are evaluated on the remaining 800 examples without changing their settings. The official test set is not used for LLM configuration selection.

The selection rule is accuracy, then macro-F1, valid-response rate, and finally lower inference duration. Invalid answers count as incorrect for accuracy and are tracked separately. Macro-F1 and recall refer to the two valid hypothesis labels; the response-validity metric should be considered alongside them.

Few-shot demonstrations come from the training split. The final configuration uses no demonstrations. The selection subset is independent of LLM prompt development, but it is still part of the validation data previously used for BERT experiments.

### 7.2 Main development experiments (200 examples)

| ID | Strategy | Accuracy |
|---|---|---:|
| P00 | Numeric-label zero-shot baseline | 51.00% |
| P01 | Detailed instructions, numeric labels | 49.50% |
| P02 | Explicit reasoning criteria, numeric labels | 50.00% |
| P02a | Letter labels A/B | 85.50% |
| P02b | Reversed presentation order, numeric labels | 49.00% |
| P02c | Reversed presentation order, letter labels | 88.50% |
| P01L / P02L | Letter-label detailed instructions / criteria | 80.00% / 78.00% |
| P02c (batch 8, matched control) | Direct answer | 86.50% |
| P05 / P06 / P07 | Two-, four-, eight-shot prompting | 73.50% / 78.50% / 76.50% |
| P03 | Concise chain-of-thought | **92.00%** |
| P04 | One-sentence explanation | 88.50% |
| P08 | Motivational prompting | 90.00% |
| P09 | Native thinking, 1,024-token budget | 81.50% |
| G01 | Low-temperature sampling (0.3) | 90.50% |
| G02 / G03 / G04 | Temperature 0.7 / top-k 20 / top-p 0.9 | 88.00% each |
| G05 | Five-sample majority voting | 90.00% |
| G06a / G06b / G06c | Answer-token scoring: numeric / letter / motivational | 51.50% / 84.50% / 90.00% |

These are development results, not independent test results. Matched controls are used where possible because batch size and other settings can affect comparisons.

**Interpretation:**

- Numeric P00 predicts H2 on 98% of development examples. Switching to letters strongly improves accuracy, while reversing numeric presentation alone does not fix the bias. Answer labels and answer order are separate factors.
- Few-shot prompting underperforms the matched zero-shot control in these experiments; more demonstrations do not guarantee better performance.
- P03 improves accuracy by 5.50 pp over its matched direct-answer control, but takes about 17 times longer on the development subset. Explicitly requested short reasoning is different from enabling Qwen's native thinking mode.
- Native thinking produces only 84.50% valid responses under its tested budget and takes approximately 201 times as long as its sampled direct-answer control. Its lower accuracy does not establish that native thinking is generally inferior; the token budget and answer format matter.
- Five-sample voting takes about five times longer than greedy motivational prompting without improving accuracy. Answer-token scoring provides a normalized probability over allowed answer tokens, but it is not necessarily calibrated confidence in semantic correctness.

### 7.3 Independent selection (800 examples)

| Rank | Configuration | Development accuracy | Selection accuracy | Valid response rate |
|---|---|---:|---:|---:|
| 1 | P03 — chain-of-thought | 92.00% | **88.875%** | 99.88% |
| 2 | P02c — reversed letter zero-shot | 88.50% | 86.50% | 100.00% |
| 3 | G01 — low-temperature sampling | 90.50% | 85.75% | 99.38% |
| 4 | G06c — motivational answer-token scoring | 90.00% | 85.75% | 99.88% |
| 5 | P08 — motivational prompting | 90.00% | 85.38% | 99.50% |

P03 correctly classifies 711/800 selection examples and is selected before official test inference. Paired McNemar tests with multiple-comparison adjustment do not show a significant P03 advantage over every alternative; selection follows the prespecified metric ranking, not a claim that every pairwise difference is statistically significant.

### 7.4 Final frozen LLM configuration

| Setting | P03 |
|---|---|
| Strategy | Zero-shot chain-of-thought |
| Answer labels | A = H1; B = H2 |
| Presentation order | H2 (B) first, H1 (A) second |
| Number of demonstrations | 0 |
| Batch size | 8 |
| Maximum new tokens | 128 |
| Decoding | Greedy (`do_sample=False`) |
| Native thinking | Disabled |
| Answer parser | `strict_reasoning_v1` |

The final prompt template (placeholders are filled with the source example):

```text
Choose the more plausible hypothesis
that explains the connection between the two observations.

Observation 1:
{observation_1}

Observation 2:
{observation_2}

Hypothesis B:
{hypothesis_2}

Hypothesis A:
{hypothesis_1}

Think step by step.

Briefly compare both hypotheses against the two
observations.

Consider which hypothesis provides the most plausible
explanation of what happened between the observations.

Keep your reasoning concise, using no more than
three short sentences.

Conclude with exactly one separate line:
Final answer: A
or
Final answer: B
```

The parser extracts the explicit final-answer line and maps it to the semantic hypothesis. Reasoning text is not used as a second prediction. A generated explanation is not guaranteed to be a faithful description of the internal computation.

The notebook freezes the model and dataset revisions, dependencies, prompt, parser and decoding settings in `configs/11_final_llm_configuration.json`. Integrity checks precede test access; no test-based optimization is allowed in this protocol.

## 8. Final LLM evaluation and robustness

### 8.1 Official test results

| Evaluation subset | Examples | Accuracy | Macro-F1 | Valid response rate |
|---|---:|---:|---:|---:|
| Development | 200 | 92.00% | 0.9200 | 100.00% |
| Selection | 800 | 88.875% | 0.8893 | 99.88% |
| Full validation | 1,000 | 89.50% | 0.8954 | 99.90% |
| Official test | 1,532 | **74.22%** | **0.7421** | **100.00%** |

- Correct test answers: 1,137/1,532; invalid responses: 0.
- Test recall: H1 70.93%, H2 77.63%.
- 95% Wilson confidence interval for test accuracy: 71.97%–76.34%.
- Official test inference time: 4,360.08 seconds (about 72.7 minutes), or 0.351 examples/s on the NVIDIA A16.
- Full-validation-to-test drop: 15.28 pp; selection-to-test drop: 14.66 pp.

Qwen's accuracy advantage comes with greater inference cost. Direct comparison of raw runtime across BERT and Qwen is not a controlled speed benchmark because hardware and inference methods differ.

### 8.2 Post-hoc ablation and robustness tests

After freezing and evaluating P03, the notebook samples 25 original batches of eight examples from each of selection and test (200 examples per subset). Sampling is independent of correctness. D00 reuses the original predictions on the exact sampled examples; it is not the full-split accuracy. All perturbed configurations preserve the original inference settings.

| ID | Diagnostic | Type | Selection (200) | Test (200) |
|---|---|---|---:|---:|
| D00 | Original full input | Reference | 90.50% | 78.00% |
| D01 | Hypotheses only | Input ablation | 54.00% | 59.00% |
| D02 | Observation 1 only + hypotheses | Input ablation | 70.50% | 67.00% |
| D03 | Observation 2 only + hypotheses | Input ablation | 86.50% | 69.00% |
| D04 | Shuffled observation pairs | Context perturbation / negative control | 49.00% | 46.00% |
| D05 | Swapped hypotheses | Order robustness / consistency | 85.00% | 72.00% |

Missing observations are replaced by explicit placeholders. For the swap test, ground-truth labels are transformed and predictions are mapped back to the original semantic hypothesis before consistency is measured.

Removing both observations lowers test-subset accuracy by 19 pp, and shuffling observations lowers it by 32 pp. Both reductions are significant in the notebook's adjusted paired McNemar comparisons. This supports the importance of context for P03, but does not prove human-like or faithful reasoning. The reductions are descriptively larger than the corresponding BERT full-test ablation drops, but BERT and Qwen used different diagnostic sample sizes and perturbation implementations; a strictly matched causal comparison is not available.

| P03 swap metric | Selection subset | Test subset |
|---|---:|---:|
| Semantic prediction consistency | 85.50% | 78.00% |
| Inconsistent predictions | 29/200 | 44/200 |
| Both responses valid | 100.00% | 100.00% |

Unlike BERT's shared candidate scoring, the LLM has no architectural guarantee of hypothesis-order symmetry. The swap accuracy reductions themselves are not statistically significant after the notebook's multiple-comparison adjustment, but the observed semantic inconsistencies remain relevant.

### 8.3 Dataset shift and error analysis

The same lexical-feature definitions are used for LLM subgroup analyses. Only 10.00% of validation examples fall in the lowest Jaccard similarity bin (0.0–0.2), versus 75.20% of test examples. P03 test accuracy on that bin is 73.00%. For test hypothesis-length differences of at least six tokens, accuracy is 65.83% (240 examples).

Standardizing validation accuracy to test similarity proportions leaves a 14.53 pp gap; standardizing by length difference leaves 12.43 pp. Neither measured feature fully accounts for the 15.28 pp overall gap.

The qualitative review includes ten correct and ten incorrect predictions from each of validation and test (40 total). Among the 20 annotated errors, the main categories are missing contextual links (6), ambiguous hypotheses (5), observation misinterpretation (4), and five other single-example categories (unsupported assumption, explanation/answer mismatch, detail preference, input quality and temporal reasoning failure). These are qualitative findings from a small review sample, not estimates of population-wide error frequencies.

Notebook 06 exports aligned LLM predictions for all 2,532 validation/test examples with labels mapped to `{0, 1}` for a paired BERT–LLM error comparison. The uploaded notebook records that the BERT checkpoints were not available on GPUHub; it verifies the LLM export but does not contain a completed prediction-level comparison with BERT. Consequently no shared-error count or paired BERT–LLM significance result is claimed here.

## 9. Cross-project comparison and conclusions

| Primary model | Validation accuracy | Test accuracy |
|---|---:|---:|
| Project 1 — fastText + MLP | 65.00% | 51.57% |
| Project 1 — fastText + Standard GRU | 68.50% | 54.05% |
| Project 1 — fastText + PairwiseGRU | 71.10% | 53.98% |
| Project 2 — Random BERT-Base | 65.50% | 53.85% |
| Project 2 — Pretrained BERT-Base | 85.50% | 57.70% |
| Project 2 — Qwen3-8B P03 | 89.50% | **74.22%** |

Project 1 values are from its original validation-selected seed-42 checkpoints. Random BERT does not outperform the Standard GRU on official test accuracy. A larger architecture alone is not sufficient. Pretrained BERT achieves a substantial validation improvement but a large generalization gap. The prompted LLM provides the strongest official test performance, while remaining sensitive to candidate order and distribution shift.

**Limitations:**

- ART test examples differ in lexical similarity and hypothesis length; these measured differences explain only part of the accuracy gaps.
- Supervised models can exploit hypothesis-only shortcuts. High confidence is especially unreliable on the shifted test distribution.
- BERT model selection uses validation results, but exploratory test comparisons reuse the official test set. Those comparisons must not be presented as new independently validated model improvements.
- BERT has three-seed validation robustness results, but the official comparison is based on seed 42 rather than multi-seed test performance.
- LLM development experiments use 200 examples; the final selection subset has 800. Prompt differences may depend on the specific model, quantization, batch size and parser. Native thinking is constrained by the tested budget.
- The LLM's pretraining/instruction-training data are not audited here for ART overlap. No contamination-free claim is made.
- The LLM post-hoc input perturbations use 200 examples per subset. Its qualitative error sample is small. A paired BERT–LLM error analysis remains incomplete in the supplied notebooks.

Further work would prioritize independently designed hard validation sets, controlled shortcut-reducing training, calibration on suitable held-out data, matched BERT–LLM perturbations, multi-seed test reporting under a fixed protocol and efficient reasoning/answer-generation strategies. Such improvements should be selected without optimizing on the official test set.

## 10. Repository structure

```text
nlp-art-hs26-kim/
├── readme.md                         # Project 1 documentation (existing)
└── project2/
    ├── README.md                     # This file
    ├── src/
    │   ├── data_loader.py            # Candidate encoding, dynamic padding
    │   ├── models.py                 # Shared pairwise BERT scoring
    │   └── training.py               # Training, metrics, checkpoints, W&B
    ├── notebooks/
    │   ├── 01_data_and_tokenization.ipynb
    │   ├── 02_model_architecture.ipynb
    │   ├── 03_random_transformer.ipynb
    │   ├── 04_pretrained_transformer.ipynb
    │   ├── 05_pretrained_transformer_tests.ipynb
    │   └── 06_llm_prompt_engineering_gpuhub.ipynb
    └── artifacts/                    # Generated checkpoints, reports, CSVs
        ├── checkpoints/
        └── llm_gpuhub/               # Configs, predictions, results, exports
```

This tree uses the paths referenced in the supplied notebooks and normalizes upload-copy suffixes. Generated artifacts may reside outside Git; check the actual repository before moving files or changing links.

## 11. Running the project

### Local BERT environment

The recorded local environment is Conda `nlp-art-hs26`, Python 3.11.17, PyTorch 2.14.1+cu130 with CUDA. Training notebooks use CUDA-capable hardware; the reusable helper supports FP32 fallback when BF16 CUDA autocast is unavailable.

Use the existing course environment if available. Otherwise, install a PyTorch build compatible with your GPU and CUDA setup, then install the other dependencies:

```bash
conda create -n nlp-art-hs26 python=3.11
conda activate nlp-art-hs26
# Install a compatible PyTorch build first (see pytorch.org/get-started/locally/).
python -m pip install transformers datasets numpy pandas scikit-learn matplotlib optuna wandb tqdm jupyterlab ipywidgets
jupyter lab
```

Run the notebooks in numerical order:

1. **01 — Data and tokenization:** Inspect the schema, labels, candidate encoding, lengths and padding.
2. **02 — Model architecture:** Compare random and pretrained BERT parameter counts and initialization; verify forward pass and swap behavior.
3. **03 — Random Transformer:** Smoke test, optimization diagnostics, grid search, Optuna, multi-seed validation, selected test evaluation and exploratory comparisons.
4. **04 — Pretrained Transformer:** Grid search, Optuna, seed robustness and checkpoint test comparison.
5. **05 — Pretrained Transformer tests:** Dataset audit, input ablations, calibration, robustness, hypotheses-only training and internal holdouts.
6. **06 — LLM prompt engineering (GPUHub):** Environment and quantized model setup, prompt development, decoding comparisons, independent selection, frozen official test evaluation, post-hoc diagnostics and exports.

### LLM environment and reproduction

Notebook 06 was run separately on GPUHub with NVIDIA A16, Conda environment `nlp_gpuhub`, Python 3.11.10 and PyTorch 2.11.0+cu128. It additionally requires bitsandbytes and a compatible Transformers/Accelerate installation. Use the recorded dependency versions and frozen model/dataset revisions in its configuration manifests rather than assuming current library releases reproduce the results exactly.

The notebook contains historical setup and inference cells marked `DON'T RUN` or `DON'T RUN AFTER KERNEL RESTART`, plus restore/setup cells marked `RUN AFTER KERNEL RESTART`. Follow these markers and restore saved artifacts before attempting new inference. Do not blindly run all cells. Completed inference batches are persisted for recovery.

**Important generated artifacts** (relative to `project2/artifacts/`):

| File | Purpose |
|---|---|
| `checkpoints/optuna_accuracy_t003_s42.pt` | Selected random BERT checkpoint |
| `checkpoints/optuna_pretrained_t001_s42.pt` | Selected pretrained BERT reference |
| `random_bertbase_final_test.json` | Primary random BERT test metrics |
| `random_bertbase_exploratory_test_diagnostics.json` | Alternative random BERT test comparisons |
| `pretrained_diagnostic_test_comparison.csv` | A_best, B_intermediate, C_late comparison |
| `trial3_seed_robustness.csv` | Random BERT validation seed results |
| `pretrained_trial1_seed_robustness.csv` | Pretrained BERT validation seed results |
| `llm_gpuhub/configs/11_final_llm_configuration.json` | Frozen P03 configuration |
| `llm_gpuhub/results/llm_selection_leaderboard.csv` | Independent LLM selection results |
| `llm_gpuhub/results/P03_final_generalization.json` | Final LLM evaluation |
| `llm_gpuhub/results/P03_posthoc_diagnostic_summary.csv` | Post-hoc perturbation results |
| `llm_gpuhub/comparison_export/P03_aligned_predictions.csv` | Aligned predictions for later paired comparison |

The final GPUHub archive passed its integrity check in Notebook 06. Checkpoints and export files are not necessarily present in Git or in this README's supplied source bundle. Restore the appropriate artifacts or rerun the relevant training/inference cells if needed. New W&B runs require authentication; do not commit API keys or local tracking directories.

## 12. Tools and experiment tracking

- Python, PyTorch, Hugging Face Transformers and Datasets: model implementation, tokenization, data access and inference.
- Optuna: validation-based TPE hyperparameter optimization.
- NumPy, pandas, scikit-learn, Matplotlib: numerical analysis, diagnostic metrics and visualization.
- bitsandbytes / GPUHub: 8-bit LLM inference.
- Weights & Biases: training curves, selected configurations, accuracy, loss, macro-F1, recall, prediction rate, confidence, optimizer steps, learning rate, gradient norms, GPU memory and inference timings.
- ChatGPT (OpenAI): concept explanations, implementation and debugging support, experiment interpretation, documentation and defence preparation.

**[NLP Project 2 — Weights & Biases](https://forge.coreweave.com/wandb/kimbortis-hochschule-luzern/nlp-art-hs26-project2)**

Primary W&B evaluation run names:

- `final-test-random-bertbase-trial3-s42`
- `diagnostic-test-pretrained-trial1`
- `P03_chain_of_thought_official_test`

Notebook outputs preserve the primary results independently of the W&B interface.

## 13. Defence reference — key questions

| Question | Short answer |
|---|---|
| What is abductive reasoning? | Inferring the most plausible explanation of observed events, rather than logically proving a conclusion. |
| Why use pairwise BERT? | Each hypothesis is scored in its own context with the same weights, reducing artificial preference for an answer position. |
| Why are there two logits? | Each candidate receives one scalar score. Cross-entropy makes the correct candidate compete with the alternative. |
| Did random BERT use pretrained embeddings? | It uses a pretrained tokenizer and vocabulary, but its token embedding weights and encoder are randomly initialized. |
| Why BERT-Base instead of a smaller encoder? | The same standard architecture enables a direct random-versus-pretrained comparison while providing enough representation capacity. The cost is greater compute and data demand. |
| Why use 128 tokens? | All checked candidate sequences fit; dynamic padding avoids padding every batch to the limit. |
| What is the batch size? | For the selected BERT configurations, 4 ART examples per micro-batch, 4 accumulation steps, nominal effective batch size 16. For final Qwen inference, 8 examples per batch. |
| Why use BF16 and an FP32 head? | Lower-precision encoder operations reduce compute/memory demand; FP32 scoring and loss improve numerical robustness. |
| Why Optuna after grid search? | Grids isolate basic hyperparameter effects; TPE explores combinations of learning rate and weight decay using earlier validation results. |
| Which random BERT is best? | Trial 3 is the validation-selected model (65.50% validation, 53.85% test). Trial 0 has the highest exploratory random test accuracy (54.83%). |
| Which pretrained BERT is best? | A_best/trial 1 is the validation-selected reference (85.50% validation, 57.70% test). C_late reaches 59.01% exploratory test accuracy but is not the selected reference. |
| Why can test loss rise while accuracy improves? | Accuracy uses the winning class only; cross-entropy penalizes confident incorrect predictions much more strongly. |
| Why does swap consistency not equal accuracy? | A wrong answer can remain semantically consistent after swapping. The metric tests sensitivity to order, not correctness. |
| What do hypotheses-only experiments measure? | Whether predictions can be made without observation context. Inference ablation and separately training a hypotheses-only model answer different questions. |
| Is shuffled context the same as swapped hypotheses? | No. Shuffling observations removes the relevant story context; swapping hypotheses preserves the task but changes presentation order and label indices. |
| What is the main evidence of distribution shift? | Test hypotheses have much lower Jaccard similarity and larger length differences. Lexical split classification also distinguishes test from validation. |
| Does that explain the whole performance gap? | No. Standardization and holdout experiments show only partial explanations and cannot establish all causal mechanisms. |
| Why Qwen3-8B in INT8? | It is a much larger pretrained LLM; 8-bit quantization allows it to fit on the GPUHub A16 without training its weights. |
| Why A/B instead of 1/2? | Numeric prompts showed severe H2 answer bias in development. Letter labels substantially improved the measured results. |
| Why P03? | It achieved the highest accuracy on the independent 800-example selection subset, with no test-based selection. |
| Is P03 native thinking? | No. It requests a concise textual explanation and uses greedy generation with native thinking disabled. |
| Why not few-shot or majority voting? | They did not improve the matched development controls in these experiments, and increased runtime. |
| Is Qwen's 89.50% an independent validation result? | Not entirely. It combines the 200 development and 800 selection examples. The independent LLM selection score is 88.875%. |
| What would you improve with more time? | Match diagnostic inputs across BERT and Qwen, use independent hard validation data, improve calibration and shortcut resistance, and evaluate efficiency and seed stability under a frozen protocol. |

**Central takeaway:** Architectural symmetry, pretraining, and prompt engineering improve different aspects of ART performance. None guarantees robust out-of-distribution reasoning. The most convincing comparison preserves the distinction between validation-selected models, official evaluation, and exploratory diagnostics.
