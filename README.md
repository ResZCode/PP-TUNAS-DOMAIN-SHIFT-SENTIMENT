# Domain shift in Indonesian policy sentiment: IndoNLU SmSA to YouTube comments

Code, lexicons, and result files for the paper *Diagnosing and Mitigating Domain Shift in Sentiment Classification of Indonesian Policy Comments* (prepared for submission to JEECOM).

The study trains five sentiment classifiers on IndoNLU SmSA, a corpus of Indonesian comments and reviews, measures how far they fall on 700 YouTube comments about Indonesia's child online protection regulation (PP Tunas), and tests two ways to recover: label-free correction and few-shot adaptation.

- Repository: https://github.com/ResZCode/PP-TUNAS-DOMAIN-SHIFT-SENTIMENT
- Dataset (IDs and labels only): https://www.kaggle.com/datasets/reszcode/pp-tunas-youtube-sentiment-ood-gold-700/data

## Main results

Zero-shot, best preprocessing regime per model (test on 700 target comments):

| Model | Regime | Seeds | In-domain Macro-F1 | Target Macro-F1 | Target accuracy | Target ECE |
|---|---|---|---|---|---|---|
| IndoBERTweet | P0 | 3 | 0.9183 ± 0.0110 | 0.5366 ± 0.0038 | 71.86% | 0.2150 |
| XLM-RoBERTa | P1+ | 3 | 0.8996 ± 0.0169 | 0.4868 ± 0.0197 | 68.90% | 0.2689 |
| IndoBERT | P1 | 3 | 0.9040 ± 0.0087 | 0.4708 ± 0.0074 | 67.48% | 0.2797 |
| LinearSVM | P0 | 1 | 0.7677 | 0.4576 | 66.86% | n/a |
| LogReg | P0 | 1 | 0.7378 | 0.4410 | 66.00% | 0.0718 |

The majority-class baseline on the target data has a Macro-F1 of 0.2742.

Few-shot adaptation, mean Macro-F1 over three seeds on the locked test set (n = 350):

| Configuration | k = 0 | k = 50 | k = 100 | k = 200 | k = 350 |
|---|---|---|---|---|---|
| IndoBERT (P0) | 0.4690 | 0.5348 | 0.5621 | 0.6294 | 0.6461 |
| IndoBERT (P1+) | 0.4402 | 0.4881 | 0.5583 | 0.6452 | 0.6668 |
| IndoBERTweet (P0) | 0.5132 | 0.5502 | 0.5720 | 0.6319 | 0.6428 |
| IndoBERTweet (P1+) | 0.5095 | 0.5201 | 0.5642 | 0.6392 | 0.6245 |

With 350 labeled local comments, IndoBERT (P0) rises from 0.4690 to 0.6461. The exploratory emoji-aware configuration, IndoBERT (P1+), gains 51.5% over its own starting point (0.4402 to 0.6668), or 29.9% over the strongest zero-shot baseline on the same test set (IndoBERTweet P0, 0.5132), and closes 49.5% of the gap to its in-domain score. Aggressive preprocessing (P2) lowered mean Macro-F1 in every architecture tested with it. For the two linear models, the drop from P0 to P2 is not significant under either test after Holm correction (LogReg: bootstrap 0.8036, McNemar 0.0955; LinearSVM: 0.3118 and 0.1348).

### Three-seed tests of the zero-shot models (n = 700)

IndoBERTweet (P0) against the other architectures at P0. Paired bootstrap with 5,000 resamples of the comments and an exact McNemar test per seed; p-values are Holm-corrected. LinearSVM is deterministic, so its single prediction file is paired with each seed.

| Compared with | Δ Macro-F1 for seeds 42 / 123 / 2026 | Bootstrap p (Holm) per seed | McNemar p (Holm) per seed | Mean Δ | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| IndoBERT (P0) | +0.0758 / +0.0749 / +0.0653 | 0.0108 / 0.0108 / 0.0240 | 0.0046 / 0.0348 / 0.0750 | +0.0720 | [0.0353, 0.1096] | 0.0024 |
| LinearSVM (P0) | +0.0827 / +0.0795 / +0.0751 | 0.0240 / 0.0240 / 0.0264 | 0.0177 / 0.0348 / 0.0750 | +0.0791 | [0.0254, 0.1324] | 0.0064 |
| XLM-RoBERTa (P0) | +0.0403 / +0.0673 / +0.0495 | 0.0456 / 0.0224 / 0.0456 | 0.0177 / 0.0348 / 0.3469 | +0.0524 | [0.0188, 0.0870] | 0.0064 |

The bootstrap is significant on every seed within the per-seed family of nine tests. The McNemar test is not significant on seed 2026. XLM-RoBERTa on seed 42 is borderline: the corrected bootstrap p is 0.0456 in this nine-test family but 0.0989 in the five-test primary-seed family of Table 6, so the advantage over XLM-RoBERTa rests on the three-seed mean.

### Three-seed tests of P0 against P2 (n = 700)

| Model | Δ Macro-F1 (P0 − P2) for seeds 42 / 123 / 2026 | Bootstrap p (Holm) per seed | McNemar p (Holm) per seed | Mean Δ | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| IndoBERT | +0.0649 / +0.0776 / +0.0577 | 0.0108 / 0.0108 / 0.0108 | < 0.0001 / 0.0072 / < 0.0001 | +0.0667 | [0.0285, 0.1044] | 0.0008 |
| IndoBERTweet | +0.1410 / +0.1419 / +0.1173 | 0.0024 / 0.0024 / 0.0024 | < 0.0001 / < 0.0001 / < 0.0001 | +0.1334 | [0.0902, 0.1774] | 0.0008 |

Holm families: six tests per seed and two tests on the means. In the larger primary-seed ablation family (16 tests), the bootstrap for IndoBERT is not significant (0.1959), so this family is a follow-up check. For IndoBERTweet, the raw bootstrap p-values lie at the resolution limit of the test, 2/(B + 1) with B = 5,000, so the corrected values are upper bounds (≤ 0.0024 per seed, ≤ 0.0008 for the mean).

### Label-free correction: TS + EM and BCTS + EM

Mean over three seeds on the 700 target comments. The mean temperature per configuration lies in [1.36, 1.85]; the 27 individual runs range from 1.25 to 1.96.

| Model | Regime | Raw F1 | TS + EM F1 | BCTS + EM F1 | Δ BCTS + EM vs raw | Raw ECE | TS ECE | BCTS ECE |
|---|---|---|---|---|---|---|---|---|
| IndoBERT | P0 | 0.4646 | 0.4144 | 0.4558 | −0.0089 | 0.2610 | 0.2033 | 0.1966 |
| IndoBERT | P1 | 0.4708 | 0.4075 | 0.4731 | +0.0023 | 0.2797 | 0.2166 | 0.2066 |
| IndoBERT | P1+ | 0.4423 | 0.3607 | 0.4584 | +0.0161 | 0.2758 | 0.2260 | 0.2172 |
| IndoBERT | P2 | 0.3979 | 0.3531 | 0.3608 | −0.0371 | 0.2740 | 0.1810 | 0.1769 |
| IndoBERTweet | P0 | 0.5366 | 0.4037 | 0.4863 | −0.0503 | 0.2150 | 0.1807 | 0.1780 |
| IndoBERTweet | P1+ | 0.5186 | 0.4108 | 0.4925 | −0.0261 | 0.2259 | 0.1822 | 0.1765 |
| IndoBERTweet | P2 | 0.4033 | 0.3199 | 0.3468 | −0.0564 | 0.2123 | 0.1573 | 0.1725 |
| XLM-RoBERTa | P0 | 0.4843 | 0.3592 | 0.3980 | −0.0863 | 0.2774 | 0.2260 | 0.2217 |
| XLM-RoBERTa | P1+ | 0.4868 | 0.3585 | 0.3617 | −0.1251 | 0.2689 | 0.2157 | 0.2141 |

Unsupervised EM label-shift correction lowers Macro-F1 in 9 of 9 configurations after Temperature Scaling (TS). Bias-Corrected Temperature Scaling (BCTS) removes part of that damage: EM then lowers Macro-F1 in 7 of 9 configurations, and IndoBERT improves slightly with P1 and P1+. The loss for IndoBERTweet (P0) shrinks from 0.1330 to 0.0503. Runs without a single positive prediction fall from 24 to 13 of 27. Part of the EM failure is therefore a calibration artifact, and the rest is consistent with a combined lexical and concept shift: the policy terms *diblokir* ("blocked"), *dilarang* ("banned"), and *judi* ("gambling") appear in only 2, 2, and 1 of the 11,000 SmSA training texts, so the source domain says little about their polarity in policy comments. This explanation was not tested in isolation.

EM stops at a tolerance of 1e-6 or after 100 iterations. After TS, 5 of the 27 runs reach the cap; running them to convergence changes no prediction.

EM has a second side: it raises accuracy. The oracle columns replace the EM estimate of the target prior with the true prior. They use target labels, so they are a diagnosis and not a method.

| Model | Regime | Raw accuracy | TS + EM accuracy | Δ (pp) | BCTS + EM accuracy | BCTS + true prior F1 | Δ vs raw F1 |
|---|---|---|---|---|---|---|---|
| IndoBERT | P0 | 67.90% | 70.29% | +2.38 | 70.38% | 0.4916 | +0.0270 |
| IndoBERT | P1 | 67.48% | 69.62% | +2.14 | 69.57% | 0.4804 | +0.0095 |
| IndoBERT | P1+ | 67.90% | 69.71% | +1.81 | 69.95% | 0.4725 | +0.0301 |
| IndoBERT | P2 | 59.33% | 65.43% | +6.10 | 66.33% | 0.3735 | −0.0244 |
| IndoBERTweet | P0 | 71.86% | 71.52% | −0.33 | 72.76% | 0.5377 | +0.0011 |
| IndoBERTweet | P1+ | 72.52% | 73.05% | +0.52 | 73.62% | 0.5306 | +0.0120 |
| IndoBERTweet | P2 | 63.95% | 67.52% | +3.57 | 64.67% | 0.3684 | −0.0348 |
| XLM-RoBERTa | P0 | 68.52% | 68.95% | +0.43 | 69.05% | 0.5020 | +0.0177 |
| XLM-RoBERTa | P1+ | 68.90% | 69.00% | +0.10 | 68.90% | 0.4877 | +0.0009 |

Accuracy rises in 8 of 9 configurations after TS + EM, by up to 6.10 percentage points. With the true prior, BCTS matches or exceeds the raw Macro-F1 in 7 of 9 configurations and TS in 6 of 9. Both P2 configurations stay below raw with either method, and IndoBERTweet (P0) falls slightly below raw with TS (by 0.0115, to 0.5252). The loss therefore appears to come mainly from the failed unsupervised estimate of the prior, not from the reweighting itself.

### Three-seed tests on the locked test set (n = 350)

Paired bootstrap with 5,000 resamples of the comments; the trained models are held fixed. Holm correction is applied within each question.

| Comparison | Δ Macro-F1 for seeds 42 / 123 / 2026 | Mean Δ | 95% CI | p | p (Holm) |
|---|---|---|---|---|---|
| IndoBERT (P1+): k = 350 vs k = 0 | +0.2327 / +0.2169 / +0.2302 | +0.2266 | [0.1684, 0.2859] | 0.0004 | 0.0012 |
| IndoBERT (P0): k = 350 vs k = 0 | +0.1771 / +0.1684 / +0.1858 | +0.1771 | [0.1222, 0.2332] | 0.0004 | 0.0012 |
| IndoBERTweet (P0): k = 350 vs k = 0 | +0.1080 / +0.1305 / +0.1501 | +0.1295 | [0.0752, 0.1870] | 0.0004 | 0.0012 |
| k = 350: IndoBERT (P1+) vs IndoBERT (P0) | +0.0169 / +0.0119 / +0.0332 | +0.0207 | [−0.0224, 0.0606] | 0.3351 | 1.0000 |
| k = 350: IndoBERTweet (P1+) vs IndoBERTweet (P0) | −0.0054 / +0.0005 / −0.0498 | −0.0182 | [−0.0663, 0.0258] | 0.4367 | 1.0000 |
| k = 350: IndoBERT (P1+) vs IndoBERTweet (P0) | +0.0346 / +0.0138 / +0.0236 | +0.0240 | [−0.0346, 0.0788] | 0.3971 | 1.0000 |
| Interaction, IndoBERT: (P1+ − P0) at k = 350 minus k = 0 | +0.0556 / +0.0486 / +0.0444 | +0.0495 | [0.0018, 0.0957] | 0.0420 | 0.0840 |
| Interaction, IndoBERTweet: (P1+ − P0) at k = 350 minus k = 0 | −0.0021 / +0.0430 / −0.0844 | −0.0145 | [−0.0651, 0.0343] | 0.5571 | 0.5571 |

Raw p-values of 0.0004 lie at the resolution limit 2/(B + 1) with B = 5,000, so they and their corrected values are upper bounds.

The gain from adaptation is significant for all three configurations on the three-seed mean. IndoBERT (P1+) at k = 350 also exceeds the strongest zero-shot baseline, IndoBERTweet (P0) at k = 0, by +0.1536 on the three-seed mean (95% CI [0.0898, 0.2181]; corrected p ≤ 0.0004; per seed ≤ 0.0012). The advantage of P1+ over P0 after adaptation is not. The interaction for IndoBERT is positive on every seed, but it does not survive Holm correction and is not seen for IndoBERTweet, so it should be read as exploratory. Exact McNemar tests per seed are in `results/tables/table_v2_multiseed_statistical_tests.csv`.

## Repository layout

```text
.
├── notebooks/   full experiment notebook (V2); only wording and output names were edited
├── src/         preprocessing.py: P0, P1, P1+, P2 as a standalone module
├── tests/       unit tests for the preprocessing module
├── resources/   slang lexicons, protected words, emoji map (JSON)
├── results/
│   ├── tables/                  CSV files behind the tables and figures
│   ├── predictions.zip          per-run predictions and logits (IDs only, no text)
│   └── experiment_summary_v2.json
├── scripts/
│   ├── verify_dataset_integrity.py                  checks the private source file
│   ├── run_posthoc_bcts_and_multiseed_stats.py      BCTS + EM, EM accuracy, true-prior diagnosis, three-seed tests
│   └── compute_table2_noise_profile.py              class composition and noise profile (Table 2)
├── docs/        ANNOTATION_GUIDELINES.md
├── requirements.txt
└── LICENSE
```

## Quick check without a GPU

Windows (PowerShell), Python 3.10 or later:

```powershell
git clone https://github.com/ResZCode/PP-TUNAS-DOMAIN-SHIFT-SENTIMENT.git pp-tunas
cd pp-tunas
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
pip install PySastrawi pytest
python -m pytest tests -v
```

Linux or macOS: use `python3 -m venv .venv && source .venv/bin/activate`, then the same `pip` and `pytest` commands.

Recompute the BCTS + EM table and the three-seed tests from the saved predictions (no GPU, no comment text, a few seconds):

```bash
pip install numpy pandas scipy
python scripts/run_posthoc_bcts_and_multiseed_stats.py
```

The script reads `results/predictions.zip` and writes `table_v2_bcts_em_ablation.csv` and `table_v2_multiseed_statistical_tests.csv` to `results/tables/`. It also checks that it reproduces the published TS and TS + EM values. The test file has separate families, among them `ZeroShot_Architectures_P0` (architectures at P0) and `Preprocessing_P0_vs_P2_ThreeSeed` (P0 against P2). The script prints the accuracy before and after EM and the diagnosis with the true target prior.

Recompute Table 2 (needs the IndoNLU SmSA files; the YouTube row also needs the private source file, because it measures the comment text):

```bash
pip install pandas PySastrawi
python scripts/compute_table2_noise_profile.py --smsa-dir path/to/smsa --target-csv path/to/youtube_ood_gold_700.csv
```

The script prints aggregate percentages only. Elongation means a letter a-z repeated three or more times in the P0 text. Slang means at least one token that matches one of the 365 non-identity entries of the 387-entry lexicon. Negation covers six markers (tidak, bukan, jangan, belum, tanpa, kurang). Without `--target-csv`, only the SmSA rows are computed.

Use the preprocessing module:

```python
from src.preprocessing import preprocess_p1plus
preprocess_p1plus("Gak setuju!!! 😡😡")   # 'tidak setuju ! marah'
```

## Reproducing the experiment (Google Colab, T4 GPU)

1. Open `notebooks/PP_Tunas_Domain_Shift_Sentiment_Pipeline.ipynb` in Colab and select **Runtime > Change runtime type > T4 GPU**.
2. Upload the private source file `youtube_ood_gold_700.csv` to the session. This file contains comment text and is not public. To rebuild it, retrieve the text for the `comment_id` values in the Kaggle file through the YouTube Data API; comments deleted by their authors will be missing. The notebook downloads SmSA by itself.
3. Select **Runtime > Run all**. The notebook estimates 35 to 45 minutes on a T4.
4. Results are written to `outputs_v2/` and packed into a ZIP file.

The recorded run used Python 3.13.18 and a Tesla T4 (15.6 GB) with seeds 42, 123, and 2026. Package versions were not recorded, so small differences are possible for the transformer runs.

If you hold the private source corpus file (`youtube_ood_gold_700.csv`, which contains `comment_id`), verify it first:

```bash
python scripts/verify_dataset_integrity.py path/to/youtube_ood_gold_700.csv
```

Expected SHA-256 (private source corpus): `ac92820284801931e667f96141e6c881523a8aac787f34b87f34d54cfe0b9b2a`

The public Kaggle file is `youtube_ood_gold_700_ids_only.csv` (700 rows), with SHA-256 `9b4b29b0d5d967014846c3007b4f30753b0d77e6ff4d9a2fc64d542fef397253`.

## Evaluation protocol

The study uses a locked hold-out evaluation protocol. The 700 target comments were divided once into an adaptation pool (350) and a locked test set (350), stratified by label and network, before any adaptation. Labels of the locked test set were not used for training or hyperparameter tuning. Two points limit how strictly this should be read. The slang lexicon and the P1+ rules were developed iteratively, after observing word forms in the target corpus and error patterns under the P1 regime, so results for P1+ on the locked test set are exploratory. There is one split only, so the standard deviation over seeds does not cover split variance.

## Target corpus

- Seven videos, found with four search queries through the YouTube Data API v3; one video per network was chosen from the 30 most commented results with at least 50 comments.
- Collected on December 21, 2026 with the YouTube Data API v3 (`commentThreads`, ordered by time, top-level comments only): 8,916 comments on seven videos, one per media or creator network.
- Deterministic filters removed 2 empty comments, 1,302 comments with fewer than three words, 69 exact duplicates, and 636 repeats by the same author within a network. This left 6,907 eligible comments.
- Per network, 100 primary and 30 reserve comments were drawn (seed 42): 700 primary and 210 reserve comments.
- 29 of the 700 primary comments ended as `exclude` and were replaced in order from the reserve pool of the same network. The locked corpus holds 671 primary and 29 reserve comments (489 negative, 161 neutral, 50 positive), posted between March 6 and November 25, 2026 (UTC).
- The full protocol, the rubric, and the audit are in `docs/ANNOTATION_GUIDELINES.md`.

## Data and ethics

- **Comment text is not in this repository or in the Kaggle dataset.** The Kaggle file holds `gold_id`, `comment_id`, `video_id`, `network_group`, `label`, `category_indonesian`, and `category_english`.
- Text can be retrieved with the YouTube Data API under YouTube's terms. Locally stored text must be deleted or refreshed as the platform's retention rules require (30 calendar days in the YouTube API Services Developer Policies). A comment deleted by its author is no longer available, and that is intended.
- Some commenters appear to be minors. The paper paraphrases the comments it discusses.
- For the reliability audit (December 22, 2026), the text and `comment_id` of 140 comments were processed by two commercial language model services, with no attempt to trace identities.
- A public `comment_id` can still be linked directly to the public comment and account on YouTube. Do not try to identify commenters, and do not use the labels to profile individuals. To ask for the removal of an entry, write to pramustyoreza@gmail.com.
- All model metrics and significance tests can be reproduced from the 172 prediction and logit files in `results/predictions.zip`, which contain no comment text.
- IndoNLU SmSA is distributed by its authors at https://github.com/IndoNLP/indonlu under their terms.

## Limitations

The target data cover one policy topic on one platform, with one video per media network. SmSA labels the polarity of comments and reviews, whereas the target labels record the attitude expressed toward a policy. The annotation audit used one human rater and two language models, and only the disagreements between the human rater and Claude were adjudicated. The positive class in the locked test set has 25 comments. There is no target-only baseline and no ablation of the square-root class weights. The paired bootstrap resamples comments, not videos or networks, so its intervals may be too narrow if comments on the same video are correlated. P0 does not apply the input format of IndoBERTweet pretraining; the corpus has no mentions or URLs, and emoji verbalization is tested separately in P1+. The best configurations were identified on the same locked test set. The uniform allocation of 100 comments per network makes the class shares a property of the sample, not of all comments. Most comments (646 of 700) predate the phased enforcement that began on March 28, 2026, and temporal shift was not tested. P2 combines several operations, so the effect of losing negation is not isolated.

## Citation

```bibtex
@unpublished{pramustyo2026domainshift,
  author = {Pramustyo, Reza},
  title  = {Diagnosing and Mitigating Domain Shift in Sentiment Classification of Indonesian Policy Comments},
  note   = {Manuscript prepared for submission to the Journal of Electrical Engineering and Computer (JEECOM)},
  year   = {2026},
  url    = {https://github.com/ResZCode/PP-TUNAS-DOMAIN-SHIFT-SENTIMENT}
}
```

## License

Source code: MIT License. Lexicons in `resources/`, the annotation protocol in `docs/`, the prediction files (which contain the gold labels) and tables in `results/`, and the gold labels and pragmatic categories on Kaggle: CC BY-NC-SA 4.0. See `LICENSE`.
