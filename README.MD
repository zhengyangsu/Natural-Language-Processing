# Latin to English Translation with LoRA

Fine-tuning a Latin language model to translate Latin into English, using QLoRA (4-bit quantization + LoRA), as the final project for IAT 360.

## Overview
| | |
|---|---|
| **Task** | Latin to English sentence translation |
| **Base model** | [`hathibelagal/llama-3.2-latin`](https://huggingface.co/hathibelagal/llama-3.2-latin) (3B, decoder-only, fine-tuned from Llama 3.2 3B) |
| **Method** | QLoRA: 4-bit NF4 base model + LoRA adapters (`peft`, `bitsandbytes`) |
| **Public data** | [`grosenthal/latin_english_parallel`](https://huggingface.co/datasets/grosenthal/latin_english_parallel) (~101k pairs, MIT) |
| **Our new data** | [Perseus Digital Library](https://www.perseus.tufts.edu): Amphitruo test set (`data/train_combined.jsonl`, 126 pairs; used for testing only) |
| **Metrics** | chrF, BLEU, perplexity |

Translation is framed as text generation. Each training example is:

```
Latin: <Latin sentence>
English: <English translation>
```

The loss is computed on the English part only.

## Pipeline
1. **Load:** the public corpus and the team test set.
2. **Clean:** Unicode NFC, strip HTML tags, collapse whitespace; drop pairs with fewer than 3 words on either side, an English column detected as Latin, or an extreme length ratio. We do **not** lowercase, stem or lemmatize: Latin endings carry grammatical information that translation needs.
3. **Filter length:** drop examples longer than 256 tokens.
4. **Split:** use the dataset's own splits, taking 900 validation and 900 test examples. Remove validation and test sentences from training, and remove duplicate Latin sentences. The final run also caps Vulgate examples at 10,000.
5. **Tokenize:** the base model's own tokenizer; prompt tokens are masked from the loss.
6. **Baseline:** evaluate the untuned model.
7. **Fine-tune:** QLoRA, 3 epochs, learning rate 2e-4 (cosine), 16 examples per step, seed 42, Tesla T4.
8. **Evaluate:** loss, perplexity, BLEU and chrF, plus bootstrap confidence intervals, output checks, worst cases and greedy vs. beam search.
9. **Save:** only the LoRA adapter.

## Repository structure
```
.
├── README.MD
├── latin_translation_lora.ipynb
├── latin_translation_lora_configs.ipynb
└── data/
    ├── train_combined.jsonl              # team test set used by the notebook
    ├── plautus_amphitruo_test50.jsonl    # 50 pairs
    ├── Leon_plautus_amphitruo.jsonl
    ├── Kathryn_test_data.txt
    ├── MackenziesTestData.txt
    └── RileyTestData.txt
```

Open the notebook in Colab with a GPU runtime. It mounts Google Drive and uses `/content/drive/MyDrive/NLP_Project`; change `project_path` if needed. Set `LABEL` and the LoRA settings for each experiment. The notebook is currently set to the final run.

## Results

| Model | Perplexity | chrF | BLEU |
|---|---|---|---|
| Baseline | 7.10 | 33.77 | 11.34 |
| LoRA, 9,646 examples (`attn_mlp`, lowest validation loss) | 4.76 | 42.18 | 20.12 |
| LoRA, 74,728 examples (`full_vulgate10k`) | 4.12 | 44.87 | 22.65 |

Scores are on the 900-example test set. Perplexity is exp(test loss).

### All runs

`mine` is the team's own test set. Runs other than `full_vulgate10k` used 50 pairs from Plautus' *Amphitruo*; `full_vulgate10k` used the 126-pair combined set, so its `mine` scores (†) are not comparable with the others.

| Run | Change from default | Trainable params | Val loss | Test perplexity | Test BLEU | Test chrF | Mine BLEU | Mine chrF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline` | Base model, no adapter | n/a | 1.951 | 7.10 | 11.34 | 33.77 | 10.89 | 31.00 |
| `qv` | Default | 2.29M | 1.561 | 4.84 | 19.68 | 42.16 | 10.79 | 34.59 |
| `r=8_qv` | Same settings as `qv` (repeat) | 2.29M | 1.560 | 4.84 | 19.52 | 41.90 | 11.83 | 35.41 |
| `attn` | All attention projections | 4.59M | 1.544 | 4.75 | 19.85 | 42.27 | 10.70 | 34.50 |
| `mlp` | MLP projections | 7.57M | 1.542 | 4.75 | 20.00 | 42.33 | 9.64 | 34.34 |
| `attn_mlp` | Attention and MLP | 12.16M | 1.538 | 4.76 | 20.12 | 42.18 | 10.32 | 34.56 |
| `r=16_qv` | r = 16, alpha = 16 | 4.59M | 1.553 | 4.79 | 19.33 | 41.78 | 11.21 | 34.75 |
| `r=32_qv` | r = 32, alpha = 32 | 9.18M | 1.546 | 4.78 | 19.85 | 41.89 | 12.00 | 35.10 |
| `r_qv` | alpha = 16 | 2.29M | 1.555 | 4.79 | 19.35 | 42.06 | 11.29 | 34.76 |
| `r2_qv` | alpha = 32 | 2.29M | 1.549 | 4.80 | 19.73 | 41.87 | 12.36 | 36.50 |
| `decay0.05_qv` | Weight decay 0.05 | 2.29M | 1.561 | 4.84 | 19.56 | 41.84 | 11.59 | 34.77 |
| `decay0.07_qv` | Weight decay 0.07 | 2.29M | 1.560 | 4.82 | 19.32 | 41.84 | 11.01 | 34.68 |
| `decay0.1_qv` | Weight decay 0.1 | 2.29M | 1.560 | 4.83 | 19.42 | 41.94 | 11.50 | 35.08 |
| `full_vulgate10k` | Attention and MLP, 74,728 examples, weight decay 0.1* | 12.16M | 1.392 | 4.12 | 22.65 | 44.87 | 11.55† | 37.28† |

\* Also uses batch size 8, 2 accumulation steps and 420 warmup steps.

## Findings

- **Fine-tuning helps on the test set.** The default adapter raises test BLEU from 11.34 to 19.68 and chrF from 33.77 to 42.16.
- **Configuration changes matter little at 9,646 examples.** Test BLEU stays between 19.32 and 20.12. Two runs with identical settings differ by 0.16, so small gaps should not be read as real improvements.
- **More capacity lowers validation loss slightly.** Larger rank, higher alpha and more target modules each reduce it, with little change in BLEU or chrF.
- **Weight decay had no clear effect** between 0 and 0.1.
- **The full run scores best on the test set.** It changes training data size, target modules and other settings together, so the gain cannot be attributed to data alone.
- **Generalization to Plautus is limited.** For the 50-pair runs, Mine chrF improves over the baseline, but Mine BLEU is mixed. With 50 examples, it is also noisy (the repeated runs differ by 1.04).

## Limitations

- Runs share one seed; most configurations were run once.
- The 9,646-example runs use a 10% sample of the training pool.
- The recorded runtime (21 s) and final train loss (0.0) for `full_vulgate10k` do not reflect a full training run, so they are not reported.

## Attribution and references
- Notebook structure adapted from the Week 1 tutorial *movie_review_sentiment_classifier_with_bert.ipynb*; task, model, data handling and metrics were changed for translation.
- Perseus Digital Library, Tufts University. Cite individual works and translators as required by each text's license.
