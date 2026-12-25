# Annotation guidelines and reliability audit

## 1. Task

Each unit is one top-level YouTube comment on news or creator coverage of Indonesia's child online protection policy (PP Tunas). Annotators label each comment based on the **sentiment polarity of the writer's expression** toward the regulation and its effects (not merely pro- or anti-government stance), using the comment text alone, and may add a short pragmatic note (for example, sarcasm, code-mixing, or ambiguity).

This differs from the source corpus. IndoNLU SmSA labels the polarity of reviews and comments about products, services, and other topics; here the label records the polarity of what the writer expresses toward one policy. This change of label meaning is part of the concept shift studied in the paper.

## 2. Corpus construction and four-class rubric

### 2.1 Collection and sampling

1. **Collection.** On December 21, 2026 (2026-12-21T11:40:54Z), top-level comments were collected with the YouTube Data API v3 (`commentThreads`, `order="time"`). Replies were not collected. The seven videos, one per media or creator network, were found by relevance search among videos about PP Tunas published since January 2025.
2. **Raw size.** 8,916 comments, from 434 (Trans Media) to 2,876 (kumparan) per video.
3. **Deterministic filters.** Removed: 2 empty comments, 1,302 comments with fewer than three words (URLs not counted), 69 exact duplicate texts, and 636 further comments by an author already present in the same network. Authors were matched through an ephemeral salted SHA-256 hash that was not kept in the corpus. No comment overlapped exactly with SmSA. 6,907 comments remained eligible (343 to 2,122 per network).
4. **Sampling.** Stratified by network with seed 42: 100 primary and 30 reserve comments per network, or 700 primary and 210 reserve comments.
5. **Dates.** The comments in the final corpus were posted between March 6 and November 25, 2026 (UTC).

### 2.2 Rubric

The following rubric was given identically to the human annotator and to both large language model raters (Claude Sonnet 5.5 and ChatGPT in Thinking mode) for the blind 140-comment reliability audit:

| Class | Definition in the original rubric | Typical categories in the corpus |
|---|---|---|
| `positive` | Supports, praises, expresses gratitude, enthusiasm, or positive hope toward the regulation or its effects | explicit support, implicit support, conditional support |
| `negative` | Criticizes, complains, rejects, mocks, expresses pessimism or strong worry, or uses sarcasm (including sarcastic rhetorical questions) | emotional objection, priority criticism, policy criticism, explicit rejection, sarcasm, government criticism |
| `neutral` | Genuine non-sarcastic questions, factual statements, news summaries, or balanced two-sided opinions without leaning positive or negative | question, informative, humor, ambiguous, balanced two-sided |
| `exclude` | Strictly limited to spam or advertisements, comments completely unrelated to children's social media or digital issues, text neither in Indonesian nor Indonesian code-mixed, or corrupted/unreadable text. Items with this label were removed and replaced from the reserve pool (Section 4); none appears in the final 700-comment corpus | not applicable |

Mandatory protocol rules applied during the blind audit:

- **Semantic judgment only.** Each comment must be read and evaluated semantically; rule-based keyword lists, lexicons, or regular-expression scripts are prohibited.
- **Strict label formatting and schema lock.** Labels must use exact lowercase strings (`positive`, `neutral`, `negative`, or `exclude`), and the input columns (`kappa_order`, `sample_id`, `comment_id`, `comment`) must not be modified, reordered, or deleted.

- **Researcher neutral convention (jokes and ambiguity).** The verbatim four-class prompt sent to both LLMs (Section 6) defined `neutral` as genuine non-sarcastic questions, factual statements, news summaries, or balanced two-sided opinions, without explicitly listing jokes or ambiguous remarks. Under the principal researcher's labeling convention, stance-free jokes and ambiguous comments were additionally assigned to `neutral` (recorded in the `catatan` column as `candaan` and `ambigu`). This difference in explicit scope may account for part of the disagreement between the human rater and ChatGPT, which more frequently assigned such comments to polar classes.
- **Consistency notes from corpus adjudication.** Sarcasm is labeled by intended meaning (55 of 60 sarcastic comments in the 700-comment corpus are `negative` and 5 are `neutral`); policy words such as *diblokir* ("blocked") or *dilarang* ("banned") do not automatically indicate negative polarity; and implicit support without explicit agreement lexicon is labeled `positive`.

## 3. Pragmatic categories

The `catatan` column holds the category in Indonesian. The notebook merges two variants (*mendukung tersirat* into *dukungan tersirat*, *menyoal hoaks* into *informatif*) and marks one empty value as *tanpa catatan*. Counts after merging:

| Indonesian value (`catatan`) | English gloss | Negative | Neutral | Positive | Total |
|---|---|---|---|---|---|
| keberatan emosional | emotional objection | 126 | 0 | 0 | 126 |
| kritik prioritas | priority criticism | 91 | 0 | 0 | 91 |
| kritik kebijakan | policy criticism | 67 | 0 | 0 | 67 |
| ambigu | ambiguous | 9 | 57 | 0 | 66 |
| sarkasme | sarcasm | 55 | 5 | 0 | 60 |
| penolakan eksplisit | explicit rejection | 54 | 0 | 0 | 54 |
| kritik pemerintah | government criticism | 42 | 0 | 0 | 42 |
| dukungan eksplisit | explicit support | 0 | 0 | 32 | 32 |
| candaan | humor | 0 | 31 | 0 | 31 |
| pertanyaan | question | 0 | 31 | 0 | 31 |
| penolakan kasar | hostile rejection | 25 | 0 | 0 | 25 |
| informatif | informative | 0 | 24 | 0 | 24 |
| skeptis | skeptical | 15 | 0 | 0 | 15 |
| dukungan tersirat | implicit support | 0 | 0 | 14 | 14 |
| apatis | apathetic | 0 | 7 | 0 | 7 |
| dua sisi seimbang | balanced two-sided | 0 | 6 | 0 | 6 |
| dukungan bersyarat | conditional support | 0 | 0 | 4 | 4 |
| ujaran kebencian | hate speech | 4 | 0 | 0 | 4 |
| tanpa catatan | no note | 1 | 0 | 0 | 1 |

## 4. Blind three-rater audit

1. The principal researcher labeled the primary pool of 700 comments first, with all four classes.
2. A stratified subsample of 140 comments (20 per network, 20%) was drawn from this primary pool before any `exclude` item was removed, and was exported to a blank file without labels.
3. Claude Sonnet 5.5 and ChatGPT (Thinking mode) each received the same blank file and the same four-class rubric. Neither saw the labels of the other raters.
4. Agreement was computed before any adjudication, with 95% confidence intervals from 2,000 bootstrap resamples. At this point the human rater had marked 7 comments as `exclude`, Claude 10, and ChatGPT 5. The three-class rows leave out these items: n = 130 for Human vs Claude and for all three raters, and n = 133 for Human vs ChatGPT.
5. The 11 disagreements between the human rater and Claude were then reviewed by hand. Four labels were revised (two to `exclude`, two in polarity) and seven original labels were kept. Only this pair was adjudicated, because agreement with Claude was much higher (kappa 0.8450, no positive-negative conflict) than with ChatGPT (0.6175, two conflicts), which moved neutral comments toward positive or negative.
6. After adjudication, 9 of the 140 comments were `exclude` and 131 entered the gold corpus.
7. Across all 700 primary comments, 29 ended as `exclude` (Independent Creator 11, VIVA Group 5, kumparan 4, KG Media 3, Trans Media 3, Bisnis Indonesia 2, MNC Group 1). Each was replaced, in order, by the next valid comment from the reserve pool of the same network. The 29 replacements are 21 negative and 8 neutral comments.
8. The locked corpus holds 671 primary and 29 reserve comments: 489 negative, 161 neutral, and 50 positive.

The 560 primary comments outside the subsample were labeled by the principal researcher only and were not audited.

| Comparison | n | Exact agreement | Statistic | Value | 95% CI |
|---|---|---|---|---|---|
| Human vs Claude, 4-class | 140 | 92.14% | Cohen's kappa | 0.8450 | [0.7481, 0.9228] |
| Human vs ChatGPT, 4-class | 140 | 80.71% | Cohen's kappa | 0.6175 | [0.4987, 0.7307] |
| Claude vs ChatGPT, 4-class | 140 | 85.00% | Cohen's kappa | 0.6964 | [0.5845, 0.8001] |
| Human vs Claude, 3-class | 130 | 93.85% | Cohen's kappa (quadratic 0.9220) | 0.8617 | [0.7572, 0.9451] |
| Human vs ChatGPT, 3-class | 133 | 81.20% | Cohen's kappa (quadratic 0.7501) | 0.5879 | [0.4596, 0.7098] |
| Three raters, 4-class | 140 | 79.29% unanimous | Fleiss' kappa | 0.7192 | [0.6295, 0.7993] |
| Three raters, 3-class | 130 | 81.54% unanimous | Fleiss' kappa | 0.7234 | [0.6303, 0.8095] |
| Three raters, 3-class | 130 | 100.00% (at least 2 of 3) | Krippendorff's alpha, ordinal | 0.8560 | [0.7676, 0.9226] |

SHA-256 of the three audit files:

| File | SHA-256 |
|---|---|
| anotasi_kappa_140_rekan_blank | `abab9bd8cecb69615c6cfc4bdefa2b51d181c28f2511cd42db434054a1ce19f2` |
| anotasi_kappa_140_llm_claude | `2a1f13429dc4ce206db22f691b20b529c051d52c82ac4fd25cc185a8e2cf1cef` |
| anotasi_kappa_140_llm2_chatgpt | `9af26b35843d450b3f7596ceb8f98ff8e340bfa6a072ef77abd5715d7d17ef66` |

## 5. Interpreting the audit

Two of the three raters are language models, so the ordinal alpha of 0.8560 is not equivalent to agreement between human annotators. A second human annotator would strengthen the corpus.

## 6. Verbatim blind audit prompt sent to LLMs (December 22, 2026)

Both Claude Sonnet 5.5 and ChatGPT (Thinking mode; exact sub-version not logged) received identical blank CSV files (`anotasi_kappa_140_rekan.csv`, 140 rows, SHA-256 `abab9bd8cecb69615c6cfc4bdefa2b51d181c28f2511cd42db434054a1ce19f2`) with the following Indonesian prompt verbatim (differing only in the output filename `anotasi_kappa_140_llm.csv` vs. `anotasi_kappa_140_llm2.csv`):

```text
PERAN DAN TUGAS
Bertindaklah sebagai anotator sentimen bahasa Indonesia yang teliti dan konsisten. Saya melampirkan file CSV `anotasi_kappa_140_rekan.csv` berisi 140 komentar YouTube tentang kebijakan pembatasan media sosial anak di Indonesia (PP Tunas 2026).

Tugas kamu adalah mengisi kolom `label_anotator2` dan `catatan_anotator2` (opsional, isi singkat jika sarkasme/campur kode/ambigu) untuk SELURUH 140 baris berdasarkan polaritas sentimen ekspresi penulis (bukan sekadar pro/kontra pemerintah), mengikuti pedoman berikut:

1. `positive`: mendukung, memuji, bersyukur, antusias, atau berharap baik terhadap aturan/dampak pembatasan medsos anak.
2. `negative`: mengkritik, mengeluh, menolak, mengejek, pesimis, khawatir keras, atau menyindir/sarkasme (termasuk pertanyaan retoris bernada sindiran).
3. `neutral`: pertanyaan murni tanpa sindiran, pernyataan faktual, rangkuman berita, atau opini dua sisi yang seimbang tanpa condong ke positif maupun negatif.
4. `exclude`: hanya jika komentar benar-benar spam/iklan, sama sekali tidak nyambung dengan isu medsos/digital anak, bukan bahasa Indonesia/campuran Indonesia, atau rusak tidak terbaca maknanya.

ATURAN KERJA WAJIB
- BACA DAN NILAI SETIAP KOMENTAR SECARA SEMANTIK. DILARANG membuat skrip Python berbasis daftar kata kunci/lexicon atau aturan regex untuk melabeli komentar.
- Gunakan ejaan huruf kecil persis: `positive`, `neutral`, `negative`, atau `exclude`.
- Jangan mengubah, menghapus, menambah, atau mengurutkan ulang kolom `kappa_order`, `sample_id`, `comment_id`, dan `comment`.
- Simpan hasilnya sebagai file CSV UTF-8 dengan nama `anotasi_kappa_140_llm2.csv` yang bisa saya unduh, dan pastikan jumlah barisnya tepat 140 baris data (plus 1 baris header).
- Di akhir respons, tampilkan ringkasan jumlah masing-masing label (`positive`, `neutral`, `negative`, `exclude`).
```

License: CC BY-NC-SA 4.0.
