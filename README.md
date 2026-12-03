# OneRec-Style Recommendation with Gemma 3 270M

This project benchmarks next-item recommendation with Gemma 3 270M IT on the Beauty, Sports and Outdoors, and Toys and Games subsets of Amazon Reviews 2014. It evaluates embedding-only and LoRA recommendation baselines alongside full-parameter fine-tuning with contextual soft labelling.

## Method

1. **Semantic item IDs (SIDs).** Frozen Gemma text embeddings feed three levels of residual K-means to build a shared hierarchical SID catalog. An extra code disambiguates items with the same semantic codes, so each catalog SID identifies one ASIN.
2. **Itemic-text alignment.** Train both SID-to-description and description-to-SID generation. The embedding-only variant freezes the original vocabulary and Transformer and updates only the added item-token rows. Gemma ties those rows across the input embedding and output projection.
3. **Recommendation fine-tuning.** Train on chronological purchase prefixes to predict the next SID. The embedding-only and rank-8 LoRA baselines share an alignment checkpoint, training data, seed, and evaluation. The full-parameter run uses SIDs and item keywords in the history and target, then continues training with contextual soft labels.
4. **Evaluation.** Use beam search constrained by each domain's catalog SID trie. Report Recall and NDCG at 5, 10, and 20, plus MRR and an unweighted average across domains.

## Contextual Soft Labelling

For each training prefix, use up to two substitutes from the observed next item's domain and leaf category. Candidates are ranked by title TF-IDF cosine similarity with a minimum score of 0.08.

From the last 20 purchases, take up to five items that share a leaf category with the target. A brand, explicit Beauty scent, or explicit Sports or Toys colour affects the weights when at least two of those purchases match the target on that attribute and the attribute distinguishes the substitutes. A substitute that matches a distinguishing attribute gets a single 3× multiplier before the candidate weights are normalised.

The observed SID receives weight `1 − α`, and substitute `i` receives `α × pᵢ`, where `pᵢ` is its normalised weight. If no substitute qualifies, the observed SID receives weight 1. Training uses weighted full-vocabulary cross-entropy over the SID sequences. The observed item's keyword and end-of-sequence tokens retain unit weight.

### Test results

The pilot compared α values of 0, 0.10, 0.20, and 0.30. The α = 0 control had the highest pilot macro Recall@10 overall, and α = 0.20 led among the positive values. The selected soft-label run continued from the two-epoch full-SFT checkpoint for one epoch on all 430,317 training prefixes.

| Gemma 3 270M IT configuration | Macro Recall@10 | Macro NDCG@10 |
| --- | ---: | ---: |
| Full-parameter SID and keyword SFT, two epochs | 0.038524 | 0.021716 |
| Starting checkpoint plus one contextual soft-label epoch (α = 0.20) | 0.048298 | 0.028179 |

The rows differ in both training duration and objective. [Full benchmark comparison](results_12_3_noon/comparison_en.md) · [Pilot results](results_12_3_noon/alpha_selection.json) · [Test metrics](results_12_3_noon/evaluation_soft/metrics.json)

## Setup

Install the dependencies and run the commands from the repository root. LoRA is implemented in the project.

```bash
python -m pip install -r requirements-onerec.txt
```

Place a local copy of `google/gemma-3-270m-it` in `gemma-3-270m-it/`. Under `data/`, provide `reviews_<domain>_5.json.gz` and `meta_<domain>.json.gz` for `Beauty`, `Sports_and_Outdoors`, and `Toys_and_Games`. The dataset, model weights, and generated checkpoints are local inputs or outputs.

```bash
python build_sequences.py
python split_dataset.py
python extract_metadata.py
python prepare_onerec.py
```

The split holds out each user's penultimate purchase for validation and final purchase for testing. Training uses every next-item prefix in the remaining sequence. Test histories contain the training sequence and validation purchase. Catalog text is used to construct SIDs and train alignment.

## Run the Embedding-Only and LoRA Baselines

Train alignment first, then run both recommendation branches for three epochs and evaluate them on the test set.

```bash
python train_alignment.py
bash run_onerec_experiments.sh
```

The launcher reads `outputs/alignment/best` and uses PyTorch DistributedDataParallel across visible GPUs. To select four GPUs, run `CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 bash run_onerec_experiments.sh`. The default global batches are 16 for alignment and 32 for recommendation, with gradient accumulation adjusted for the GPU count. Results go to `outputs/evaluation/comparison.md` and `outputs/evaluation/metrics.json`.

To start a LoRA branch and evaluate it directly, run the individual entry points.

```bash
torchrun --standalone --nproc_per_node=4 train_recommender.py \
  --alignment-checkpoint outputs/alignment/best \
  --output-dir outputs/rec_lora --lora-rank 8 --lora-alpha 16

torchrun --standalone --nproc_per_node=4 evaluate_recommender.py \
  --checkpoints lora=outputs/rec_lora/best
```

### Smoke test

```bash
python train_alignment.py \
  --output-dir outputs/smoke_alignment \
  --max-steps 2 --eval-max-batches 2 --num-workers 0

python train_recommender.py \
  --alignment-checkpoint outputs/smoke_alignment/best \
  --output-dir outputs/smoke_no_lora --lora-rank 0 --max-steps 2 \
  --max-train-examples-per-domain 32 --max-valid-examples-per-domain 16 \
  --eval-max-batches 2 --num-workers 0
```

## Run the Contextual Soft-Label Continuation

For full-parameter SID and keyword SFT, provide `data/grlm_keywords/<domain>.json` with five keywords per catalog ASIN. To build the parent checkpoint, run the full-SFT launcher with `ALIGNMENT_CHECKPOINT` set to a local alignment checkpoint. [Full-SFT launcher](resluts_12_3/run_full_sft.sh)

Prepare the prefix-specific labels from the local catalog metadata and training split. Set `FULL_SFT_CHECKPOINT` to the full-SFT checkpoint directory before running the two-GPU example below.

```bash
python -m results_12_3_noon.prepare

torchrun --standalone --nproc_per_node=2 -m results_12_3_noon.train \
  --checkpoint "$FULL_SFT_CHECKPOINT" --output outputs/contextual_soft \
  --alpha 0.20 --micro 48 --global-batch 192 --valid-limit 2048 \
  --save --final-only

torchrun --standalone --nproc_per_node=2 evaluate_recommender.py \
  --checkpoints soft_sft=outputs/contextual_soft/checkpoint --split test \
  --output-dir outputs/contextual_soft_evaluation
```

The continuation trains for one epoch at a learning rate of `2e-5`. The global batch must be divisible by the number of GPUs times the per-GPU micro-batch. [Recorded training configuration](results_12_3_noon/full_train_soft/config.json)

## Joint SID and LoRA Alignment

The December 2 joint experiment starts from the embedding-only checkpoint at `weights/12_02_5epoch_align_only` and trains SID rows and rank-8 attention and MLP adapters for five epochs. The peak learning rates are `1e-4` for the SID rows and `2e-4` for LoRA. The auxiliary semantic-code loss has weight 0.1 and uses the final description-prompt hidden state to predict each of the three semantic codes.

```bash
bash run_alignment_12_02.sh --joint

LORA_RANK=0 CODE_LOSS_WEIGHT=0 RUN_SUFFIX=sid_control bash run_alignment_12_02.sh --joint
CODE_LOSS_WEIGHT=0 RUN_SUFFIX=lora_only bash run_alignment_12_02.sh --joint
```

The joint run updates `weights/12_02_5epoch_align_joint` after each epoch. Validation reports token-normalised NLL for both alignment directions and exact SID match under full-vocabulary greedy decoding. With a joint checkpoint, recommendation SFT freezes and uses the learned adapters at `--lora-rank 0` or continues training them at `--lora-rank 8 --lora-alpha 16`.

## References

- [OpenOneRec implementation](https://github.com/Kuaishou-OneRec/OpenOneRec)
- [OpenOneRec technical report](https://arxiv.org/abs/2512.24762)
- [OneRec-Think](https://arxiv.org/abs/2510.11639)
