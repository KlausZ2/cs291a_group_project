# Recommendation benchmark results across three Amazon domains

## Overall ranking by macro-average Recall@10

Selected models are ranked by unweighted mean Recall@10 over Beauty, Sports and Outdoors, and Toys and Games. Ties are broken by NDCG@10. Per-domain tables use the same rule.

Raw Gemma scores are full-catalog estimates scaled by the model’s score relative to random ranking in its 20-candidate test of 50 users per domain. Rank numbers apply to measured retrieval results. [Correction method and scores](../raw_gemma/corrected_scores.md)

Local parameter counts are total / trainable. Domain-specific counts and steps are ordered Beauty / Sports / Toys. M denotes million and B denotes billion. Epochs are shown by stage. “Unreported” refers to the scored run. Parentheses give a reference configuration when available.

| Rank | Model | Source | Parameters | Training epochs | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | GRLM | GRLM, Table 2 | 4 B (Qwen3-4B-Instruct-2507 backbone) | full-parameter SFT 3 | 0.055533 | 0.077567 | 0.038900 | 0.046000 |
| 2 | OneRec-Think | GRLM, Table 2 | 1.7 B (Qwen3-1.7B backbone) | Unreported (Beauty recipe 15 / 6 / 2) | 0.047667 | 0.066667 | 0.033633 | 0.039733 |
| 3 | Gemma 3 270M IT · full-parameter SID + keyword SFT with contextual soft-label continuation (α = 0.20) | Local evaluation | 268,606,976 / 268,606,976 | alignment 5 → full SFT 2 → soft-label 1 | 0.033244 | 0.048298 | 0.023317 | 0.028179 |
| 4 | HGN | TIGER, Table 1 | 2.35 / 3.64 / 2.18 M (ref. estimate) | Unreported (original default 200) | 0.027833 | 0.044067 | 0.018233 | 0.023400 |
| 5 | Gemma 3 270M IT · full-parameter SID + keyword SFT | Local evaluation | 268,606,976 / 268,606,976 | alignment 5 → full SFT 2 | 0.025847 | 0.038524 | 0.017643 | 0.021716 |
| 6 | FDSA | TIGER, Table 1 | 3.2 M (Beauty ref., trainable) | Unreported (RecBole cap 300, early stopping) | 0.022567 | 0.035867 | 0.014167 | 0.018433 |
| 7 | Gemma 3 270M IT · SID embedding alignment + LoRA recommendation SFT (rank 8) | Local evaluation | 270,505,472 / 2,407,296 | alignment 2 → recommendation 3 | 0.020244 | 0.030301 | 0.013406 | 0.016623 |
| 8 | Gemma 3 270M IT · joint SID embedding and LoRA alignment + LoRA recommendation SFT (rank 8) | Local evaluation | 270,505,472 / 2,407,296 | embedding alignment 4 → joint alignment 5 → recommendation 3 | 0.018304 | 0.028447 | 0.011959 | 0.015224 |
| 9 | Caser | TIGER, Table 1 | 2.97 / 4.58 / 2.80 M (ref. estimate) | Unreported (original default 50) | 0.016233 | 0.027033 | 0.010333 | 0.013800 |
| 10 | BERT4Rec | TIGER, Table 1 | 2.3 M (Beauty ref., trainable) | Unreported (original Beauty recipe 400k steps) | 0.014467 | 0.024700 | 0.009000 | 0.012267 |
| 11 | TIGER | Local evaluation (GenRec) | 4,846,848 / 4,846,848 | RQ-VAE 5 → recommender 3 | 0.013340 | 0.022618 | 0.008382 | 0.011371 |
| 12 | GRU4Rec | TIGER, Table 1 | 0.86 / 1.26 / 0.85 M (ref. estimate) | Unreported (RecBole cap 300, early stopping) | 0.013000 | 0.022100 | 0.008133 | 0.011033 |
| 13 | HSTU | Local evaluation (GenRec) | 993,280 / 1,393,664 / 981,952 (all trainable) | 3 | 0.008786 | 0.015954 | 0.005248 | 0.007554 |
| 14 | P5 | TIGER, Table 1 | 60.75 M (small) or 223.28 M (base), variant unreported | Unreported (original P5 pretraining 10) | 0.009800 | 0.015667 | 0.006600 | 0.008467 |
| 15 | Gemma 3 270M IT · SID embedding alignment + embedding-only recommendation SFT | Local evaluation | 268,606,976 / 508,800 | alignment 2 → recommendation 3 | 0.007911 | 0.013813 | 0.004720 | 0.006621 |
| 16 | SASRec | Local evaluation (GenRec) | 632,100 / 944,900 / 623,250 (all trainable) | 3 | 0.006288 | 0.010062 | 0.004250 | 0.005452 |
| 17 | Random ranking (full catalog) | Theoretical expectation | 0 | 0 | 0.000368 | 0.000737 | 0.000217 | 0.000335 |
| — | Raw Gemma 3 270M IT · random-normalized estimate | Corrected estimate | 268,098,176 / 0 | 0 (zero-shot) | 0.000364 | 0.000674 | 0.000229 | 0.000330 |

The results for P5, Caser, HGN, GRU4Rec, BERT4Rec and FDSA come from the TIGER paper. Its P5 evaluation uses the authors’ revised preprocessing. The macro averages use the three published domain scores. [TIGER, Table 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/20dcab0f14046a5c6b02b61da9f13229-Paper-Conference.pdf#page=7)

The results for OneRec-Think and GRLM come from the GRLM paper’s in-domain evaluation. The paper reports 22,363 users for Beauty, 35,598 for Sports and Outdoors, and 19,412 for Toys and Games. These counts match the local test sets. [GRLM, Tables 1 and 2](https://arxiv.org/html/2601.06798v1#S5.T2)

**Matched local runs.** TIGER, SASRec and HSTU train one model per domain with effective batch size 192 and use the epoch 3 checkpoint for testing. This matches the three recommendation epochs of the joint-domain Gemma soft-label run (two full SFT epochs and one continuation epoch). These training runs use the same Amazon leave-one-out splits, all training prefixes, and the last 20 items at most. For the new runs, each optimizer update uses up to 192 prefixes, including each domain’s short remainder batch. [Gemma training configuration](full_train_soft/config.json) · [Raw baseline metrics](amazon_baselines/metrics.json)

### Sources for parameter counts and training schedules

- The three reruns use GenRec’s PyTorch models. SASRec uses width 50, two blocks and a one-negative BCE loss. HSTU uses width 64, four blocks, four attention heads, original review timestamps and 512 sampled negatives with softmax. TIGER fits its RQ-VAE for five epochs at batch size 192 on centered, rescaled Sentence-T5 XL catalog embeddings. It uses AdamW at 0.0001 after the paper’s Adagrad setting collapsed code usage at this budget. The codebooks are refitted on the trained encoder’s latents before freezing the IDs. All three domains use all 256 codes in each frozen codebook. TIGER’s parameter count covers the encoder-decoder recommender. [GenRec implementation](https://github.com/phonism/genrec/tree/616ea3e59d577673dca2c07f838bf29439e3184e) · [Sentence-T5 XL](https://huggingface.co/sentence-transformers/sentence-t5-xl/tree/92e07434e0b0e93b36dd780c47c9b48d32fbcdaa) · [Meta HSTU reference](https://github.com/meta-recsys/generative-recommenders/blob/main/configs/amzn-books/hstu-sampled-softmax-n512-final.gin)
- The local Gemma runs use the instruction-tuned `google/gemma-3-270m-it` backbone. Local parameters are total / trainable in the recommendation stage. Tied input and output embeddings count once. SID means semantic item ID. Arrows give the training history of the evaluated checkpoint in chronological order. [LoRA](../outputs/rec_lora/best/adapter_config.json) · [SID embeddings](../outputs/rec_no_lora/best/adapter_config.json) · [Joint LoRA](../outputs/12_02_amazon_joint_bs24/rec_lora/best/adapter_config.json) · [Joint alignment](../weights/12_02_5epoch_align_joint/adapter_config.json) · [Full SFT](../resluts_12_3/full_sft_20261203T104406Z_TzTb9a/.best-5u0igja9/adapter_config.json) · [Soft-label SFT](experiment.json)
- GRLM reports three epochs of full-parameter SFT. OneRec-Think uses Qwen3-1.7B on Amazon, adding 1,024 item tokens and two boundary tokens. Its released Beauty scripts specify 15 alignment epochs, six recommendation epochs and two reasoning-activation epochs. The papers do not give the completed epochs for each scored run. [GRLM Appendix A](https://arxiv.org/html/2601.06798v1#A1) · [OneRec-Think appendix](https://aclanthology.org/2026.acl-long.123.pdf#page=12) · [OneRec-Think training scripts](https://github.com/wangshy31/OneRec-Think/tree/main/train)
- The P5 paper reports two model sizes and ten pretraining epochs. TIGER randomized the item IDs in its P5 evaluation and did not specify the variant or training duration. [TIGER §4 and Appendix D](https://proceedings.neurips.cc/paper_files/paper/2023/file/20dcab0f14046a5c6b02b61da9f13229-Paper-Conference.pdf#page=6) · [P5 §4.1](https://arxiv.org/pdf/2203.13366#page=6)
- HGN and Caser estimates use their original implementations with each domain’s catalog and user counts. Both use 50-dimensional embeddings and history windows of five. [HGN](https://github.com/allenjack/HGN) · [Caser](https://github.com/graytowne/caser_pytorch)
- GRU4Rec estimates use RecBole’s width-64 embeddings and a single width-128 GRU. BERT4Rec and FDSA trainable counts come from a separate Beauty experiment. Reference sizes and schedules describe the cited configurations. The score sources omit the corresponding checkpoint details. [GRU4Rec config](https://github.com/RUCAIBox/RecBole/blob/master/recbole/properties/model/GRU4Rec.yaml) · [RecBole early stopping](https://github.com/RUCAIBox/RecBole/blob/master/recbole/properties/overall.yaml) · [Beauty parameter comparison, Table 3](https://www.ijcai.org/proceedings/2022/0297.pdf#page=5) · [BERT4Rec Beauty script](https://github.com/FeiSun/BERT4Rec/blob/master/run_beauty.sh)

## Per-domain rankings and full metrics

A dash marks a metric that the source paper did not report. Gemma and TIGER use catalog-constrained beam search with width 20. SASRec and HSTU score the full domain catalog and keep the top 20. The expected MRR for full-catalog random ranking also counts hits only in the top 20. Raw Gemma’s corrected MRR uses the full-catalog random baseline without a rank cutoff.

| Rank | Model | Domain | Parameters | Training epochs | Recall@5 | Recall@10 | Recall@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | GRLM | Beauty | 4 B (Qwen3-4B-Instruct-2507 backbone) | full-parameter SFT 3 | 0.0607 | 0.0846 | — | 0.0430 | 0.0506 | — | — |
| 2 | OneRec-Think | Beauty | 1.7 B (Qwen3-1.7B backbone) | Unreported (Beauty recipe 15 / 6 / 2) | 0.0563 | 0.0791 | — | 0.0398 | 0.0471 | — | — |
| 3 | Gemma 3 270M IT · full-parameter SID + keyword SFT with contextual soft-label continuation (α = 0.20) | Beauty | 268,606,976 / 268,606,976 | alignment 5 → full SFT 2 → soft-label 1 | 0.040558 | 0.057729 | 0.080132 | 0.028417 | 0.033983 | 0.039620 | 0.028270 |
| 4 | HGN | Beauty | 2.35 M (ref. estimate) | Unreported (original default 200) | 0.0325 | 0.0512 | — | 0.0206 | 0.0266 | — | — |
| 5 | Gemma 3 270M IT · full-parameter SID + keyword SFT | Beauty | 268,606,976 / 268,606,976 | alignment 5 → full SFT 2 | 0.031749 | 0.046953 | 0.066762 | 0.021669 | 0.026556 | 0.031538 | 0.021712 |
| 6 | FDSA | Beauty | 3.2 M (Beauty ref., trainable) | Unreported (RecBole cap 300, early stopping) | 0.0267 | 0.0407 | — | 0.0163 | 0.0208 | — | — |
| 7 | Gemma 3 270M IT · SID embedding alignment + LoRA recommendation SFT (rank 8) | Beauty | 270,505,472 / 2,407,296 | alignment 2 → recommendation 3 | 0.025533 | 0.038635 | 0.056611 | 0.016490 | 0.020682 | 0.025206 | 0.016466 |
| 8 | Gemma 3 270M IT · joint SID embedding and LoRA alignment + LoRA recommendation SFT (rank 8) | Beauty | 270,505,472 / 2,407,296 | embedding alignment 4 → joint alignment 5 → recommendation 3 | 0.022403 | 0.034968 | 0.050843 | 0.014384 | 0.018421 | 0.022445 | 0.014519 |
| 9 | Caser | Beauty | 2.97 M (ref. estimate) | Unreported (original default 50) | 0.0205 | 0.0347 | — | 0.0131 | 0.0176 | — | — |
| 10 | BERT4Rec | Beauty | 2.3 M (Beauty ref., trainable) | Unreported (original Beauty recipe 400k steps) | 0.0203 | 0.0347 | — | 0.0124 | 0.0170 | — | — |
| 11 | TIGER | Beauty | 4,846,848 / 4,846,848 | RQ-VAE 5 → recommender 3 | 0.016590 | 0.029781 | 0.045656 | 0.010420 | 0.014675 | 0.018641 | 0.011225 |
| 12 | GRU4Rec | Beauty | 0.86 M (ref. estimate) | Unreported (RecBole cap 300, early stopping) | 0.0164 | 0.0283 | — | 0.0099 | 0.0137 | — | — |
| 13 | HSTU | Beauty | 993,280 / 993,280 | 3 | 0.014175 | 0.025757 | 0.043152 | 0.008449 | 0.012149 | 0.016514 | 0.009275 |
| 14 | P5 | Beauty | 60.75 M (small) or 223.28 M (base), variant unreported | Unreported (original P5 pretraining 10) | 0.0163 | 0.0254 | — | 0.0107 | 0.0136 | — | — |
| 15 | Gemma 3 270M IT · SID embedding alignment + embedding-only recommendation SFT | Beauty | 268,606,976 / 508,800 | alignment 2 → recommendation 3 | 0.011358 | 0.019765 | 0.030094 | 0.006870 | 0.009574 | 0.012176 | 0.007232 |
| 16 | SASRec | Beauty | 632,100 / 632,100 | 3 | 0.008049 | 0.013460 | 0.023342 | 0.005095 | 0.006829 | 0.009305 | 0.005496 |
| 17 | Random ranking (full catalog) | Beauty | 0 | 0 | 0.000413 | 0.000826 | 0.001653 | 0.000244 | 0.000375 | 0.000582 | 0.000297 |
| — | Raw Gemma 3 270M IT · random-normalized estimate | Beauty | 268,098,176 / 0 | 0 (zero-shot) | 0.000364 | 0.000760 | 0.001653 | 0.000192 | 0.000321 | 0.000543 | 0.000697 |
| 1 | GRLM | Sports and Outdoors | 4 B (Qwen3-4B-Instruct-2507 backbone) | full-parameter SFT 3 | 0.0375 | 0.0539 | — | 0.0260 | 0.0313 | — | — |
| 2 | OneRec-Think | Sports and Outdoors | 1.7 B (Qwen3-1.7B backbone) | Unreported (Beauty recipe 15 / 6 / 2) | 0.0288 | 0.0412 | — | 0.0199 | 0.0239 | — | — |
| 3 | Gemma 3 270M IT · full-parameter SID + keyword SFT with contextual soft-label continuation (α = 0.20) | Sports and Outdoors | 268,606,976 / 268,606,976 | alignment 5 → full SFT 2 → soft-label 1 | 0.020591 | 0.032249 | 0.045199 | 0.013612 | 0.017354 | 0.020638 | 0.013759 |
| 4 | HGN | Sports and Outdoors | 3.64 M (ref. estimate) | Unreported (original default 200) | 0.0189 | 0.0313 | — | 0.0120 | 0.0159 | — | — |
| 5 | FDSA | Sports and Outdoors | Unreported for this domain | Unreported (RecBole cap 300, early stopping) | 0.0182 | 0.0288 | — | 0.0122 | 0.0156 | — | — |
| 6 | Gemma 3 270M IT · full-parameter SID + keyword SFT | Sports and Outdoors | 268,606,976 / 268,606,976 | alignment 5 → full SFT 2 | 0.016686 | 0.026378 | 0.037755 | 0.010819 | 0.013933 | 0.016817 | 0.010971 |
| 7 | Gemma 3 270M IT · SID embedding alignment + LoRA recommendation SFT (rank 8) | Sports and Outdoors | 270,505,472 / 2,407,296 | alignment 2 → recommendation 3 | 0.013512 | 0.021771 | 0.031659 | 0.008809 | 0.011456 | 0.013967 | 0.009049 |
| 8 | GRU4Rec | Sports and Outdoors | 1.26 M (ref. estimate) | Unreported (RecBole cap 300, early stopping) | 0.0129 | 0.0204 | — | 0.0086 | 0.0110 | — | — |
| 9 | Caser | Sports and Outdoors | 4.58 M (ref. estimate) | Unreported (original default 50) | 0.0116 | 0.0194 | — | 0.0072 | 0.0097 | — | — |
| 10 | TIGER | Sports and Outdoors | 4,846,848 / 4,846,848 | RQ-VAE 5 → recommender 3 | 0.011686 | 0.019271 | 0.029299 | 0.007576 | 0.010024 | 0.012569 | 0.007947 |
| 11 | BERT4Rec | Sports and Outdoors | Unreported for this domain | Unreported (original Beauty recipe 400k steps) | 0.0115 | 0.0191 | — | 0.0075 | 0.0099 | — | — |
| 12 | Gemma 3 270M IT · joint SID embedding and LoRA alignment + LoRA recommendation SFT (rank 8) | Sports and Outdoors | 270,505,472 / 2,407,296 | embedding alignment 4 → joint alignment 5 → recommendation 3 | 0.010871 | 0.018793 | 0.028709 | 0.006960 | 0.009501 | 0.012013 | 0.007411 |
| 13 | HSTU | Sports and Outdoors | 1,393,664 / 1,393,664 | 3 | 0.007135 | 0.013091 | 0.022164 | 0.004516 | 0.006453 | 0.008736 | 0.005091 |
| 14 | Gemma 3 270M IT · SID embedding alignment + embedding-only recommendation SFT | Sports and Outdoors | 268,606,976 / 508,800 | alignment 2 → recommendation 3 | 0.005731 | 0.009776 | 0.015197 | 0.003277 | 0.004581 | 0.005947 | 0.003389 |
| 15 | P5 | Sports and Outdoors | 60.75 M (small) or 223.28 M (base), variant unreported | Unreported (original P5 pretraining 10) | 0.0061 | 0.0095 | — | 0.0041 | 0.0052 | — | — |
| 16 | SASRec | Sports and Outdoors | 944,900 / 944,900 | 3 | 0.006180 | 0.009102 | 0.015787 | 0.004302 | 0.005230 | 0.006904 | 0.004503 |
| 17 | Random ranking (full catalog) | Sports and Outdoors | 0 | 0 | 0.000272 | 0.000545 | 0.001090 | 0.000161 | 0.000248 | 0.000384 | 0.000196 |
| — | Raw Gemma 3 270M IT · random-normalized estimate | Sports and Outdoors | 268,098,176 / 0 | 0 (zero-shot) | 0.000327 | 0.000458 | 0.001090 | 0.000217 | 0.000262 | 0.000420 | 0.000705 |
| 1 | GRLM | Toys and Games | 4 B (Qwen3-4B-Instruct-2507 backbone) | full-parameter SFT 3 | 0.0684 | 0.0942 | — | 0.0477 | 0.0561 | — | — |
| 2 | OneRec-Think | Toys and Games | 1.7 B (Qwen3-1.7B backbone) | Unreported (Beauty recipe 15 / 6 / 2) | 0.0579 | 0.0797 | — | 0.0412 | 0.0482 | — | — |
| 3 | Gemma 3 270M IT · full-parameter SID + keyword SFT with contextual soft-label continuation (α = 0.20) | Toys and Games | 268,606,976 / 268,606,976 | alignment 5 → full SFT 2 → soft-label 1 | 0.038584 | 0.054914 | 0.072945 | 0.027922 | 0.033198 | 0.037757 | 0.027841 |
| 4 | HGN | Toys and Games | 2.18 M (ref. estimate) | Unreported (original default 200) | 0.0321 | 0.0497 | — | 0.0221 | 0.0277 | — | — |
| 5 | Gemma 3 270M IT · full-parameter SID + keyword SFT | Toys and Games | 268,606,976 / 268,606,976 | alignment 5 → full SFT 2 | 0.029106 | 0.042242 | 0.058469 | 0.020440 | 0.024660 | 0.028761 | 0.020459 |
| 6 | FDSA | Toys and Games | Unreported for this domain | Unreported (RecBole cap 300, early stopping) | 0.0228 | 0.0381 | — | 0.0140 | 0.0189 | — | — |
| 7 | Gemma 3 270M IT · joint SID embedding and LoRA alignment + LoRA recommendation SFT (rank 8) | Toys and Games | 270,505,472 / 2,407,296 | embedding alignment 4 → joint alignment 5 → recommendation 3 | 0.021636 | 0.031578 | 0.044612 | 0.014532 | 0.017750 | 0.021028 | 0.014427 |
| 8 | Gemma 3 270M IT · SID embedding alignment + LoRA recommendation SFT (rank 8) | Toys and Games | 270,505,472 / 2,407,296 | alignment 2 → recommendation 3 | 0.021688 | 0.030497 | 0.044148 | 0.014919 | 0.017730 | 0.021167 | 0.014768 |
| 9 | Caser | Toys and Games | 2.80 M (ref. estimate) | Unreported (original default 50) | 0.0166 | 0.0270 | — | 0.0107 | 0.0141 | — | — |
| 10 | BERT4Rec | Toys and Games | Unreported for this domain | Unreported (original Beauty recipe 400k steps) | 0.0116 | 0.0203 | — | 0.0071 | 0.0099 | — | — |
| 11 | TIGER | Toys and Games | 4,846,848 / 4,846,848 | RQ-VAE 5 → recommender 3 | 0.011745 | 0.018803 | 0.031063 | 0.007150 | 0.009414 | 0.012479 | 0.007395 |
| 12 | GRU4Rec | Toys and Games | 0.85 M (ref. estimate) | Unreported (RecBole cap 300, early stopping) | 0.0097 | 0.0176 | — | 0.0059 | 0.0084 | — | — |
| 13 | P5 | Toys and Games | 60.75 M (small) or 223.28 M (base), variant unreported | Unreported (original P5 pretraining 10) | 0.0070 | 0.0121 | — | 0.0050 | 0.0066 | — | — |
| 14 | Gemma 3 270M IT · SID embedding alignment + embedding-only recommendation SFT | Toys and Games | 268,606,976 / 508,800 | alignment 2 → recommendation 3 | 0.006645 | 0.011900 | 0.022048 | 0.004015 | 0.005708 | 0.008258 | 0.004546 |
| 15 | HSTU | Toys and Games | 981,952 / 981,952 | 3 | 0.005048 | 0.009015 | 0.015506 | 0.002779 | 0.004060 | 0.005697 | 0.003026 |
| 16 | SASRec | Toys and Games | 623,250 / 623,250 | 3 | 0.004636 | 0.007624 | 0.013909 | 0.003352 | 0.004297 | 0.005885 | 0.003742 |
| 17 | Random ranking (full catalog) | Toys and Games | 0 | 0 | 0.000419 | 0.000839 | 0.001677 | 0.000247 | 0.000381 | 0.000590 | 0.000302 |
| — | Raw Gemma 3 270M IT · random-normalized estimate | Toys and Games | 268,098,176 / 0 | 0 (zero-shot) | 0.000403 | 0.000805 | 0.001677 | 0.000277 | 0.000407 | 0.000622 | 0.000961 |
| 1 | GRLM | Macro average | 4 B (Qwen3-4B-Instruct-2507 backbone) | full-parameter SFT 3 | 0.055533 | 0.077567 | — | 0.038900 | 0.046000 | — | — |
| 2 | OneRec-Think | Macro average | 1.7 B (Qwen3-1.7B backbone) | Unreported (Beauty recipe 15 / 6 / 2) | 0.047667 | 0.066667 | — | 0.033633 | 0.039733 | — | — |
| 3 | Gemma 3 270M IT · full-parameter SID + keyword SFT with contextual soft-label continuation (α = 0.20) | Macro average | 268,606,976 / 268,606,976 | alignment 5 → full SFT 2 → soft-label 1 | 0.033244 | 0.048298 | 0.066092 | 0.023317 | 0.028179 | 0.032672 | 0.023290 |
| 4 | HGN | Macro average | 2.35 / 3.64 / 2.18 M (ref. estimate) | Unreported (original default 200) | 0.027833 | 0.044067 | — | 0.018233 | 0.023400 | — | — |
| 5 | Gemma 3 270M IT · full-parameter SID + keyword SFT | Macro average | 268,606,976 / 268,606,976 | alignment 5 → full SFT 2 | 0.025847 | 0.038524 | 0.054329 | 0.017643 | 0.021716 | 0.025705 | 0.017714 |
| 6 | FDSA | Macro average | 3.2 M (Beauty ref., trainable) | Unreported (RecBole cap 300, early stopping) | 0.022567 | 0.035867 | — | 0.014167 | 0.018433 | — | — |
| 7 | Gemma 3 270M IT · SID embedding alignment + LoRA recommendation SFT (rank 8) | Macro average | 270,505,472 / 2,407,296 | alignment 2 → recommendation 3 | 0.020244 | 0.030301 | 0.044139 | 0.013406 | 0.016623 | 0.020113 | 0.013428 |
| 8 | Gemma 3 270M IT · joint SID embedding and LoRA alignment + LoRA recommendation SFT (rank 8) | Macro average | 270,505,472 / 2,407,296 | embedding alignment 4 → joint alignment 5 → recommendation 3 | 0.018304 | 0.028447 | 0.041388 | 0.011959 | 0.015224 | 0.018495 | 0.012119 |
| 9 | Caser | Macro average | 2.97 / 4.58 / 2.80 M (ref. estimate) | Unreported (original default 50) | 0.016233 | 0.027033 | — | 0.010333 | 0.013800 | — | — |
| 10 | BERT4Rec | Macro average | 2.3 M (Beauty ref., trainable) | Unreported (original Beauty recipe 400k steps) | 0.014467 | 0.024700 | — | 0.009000 | 0.012267 | — | — |
| 11 | TIGER | Macro average | 4,846,848 / 4,846,848 | RQ-VAE 5 → recommender 3 | 0.013340 | 0.022618 | 0.035339 | 0.008382 | 0.011371 | 0.014563 | 0.008856 |
| 12 | GRU4Rec | Macro average | 0.86 / 1.26 / 0.85 M (ref. estimate) | Unreported (RecBole cap 300, early stopping) | 0.013000 | 0.022100 | — | 0.008133 | 0.011033 | — | — |
| 13 | HSTU | Macro average | 993,280 / 1,393,664 / 981,952 (all trainable) | 3 | 0.008786 | 0.015954 | 0.026941 | 0.005248 | 0.007554 | 0.010315 | 0.005798 |
| 14 | P5 | Macro average | 60.75 M (small) or 223.28 M (base), variant unreported | Unreported (original P5 pretraining 10) | 0.009800 | 0.015667 | — | 0.006600 | 0.008467 | — | — |
| 15 | Gemma 3 270M IT · SID embedding alignment + embedding-only recommendation SFT | Macro average | 268,606,976 / 508,800 | alignment 2 → recommendation 3 | 0.007911 | 0.013813 | 0.022447 | 0.004720 | 0.006621 | 0.008794 | 0.005055 |
| 16 | SASRec | Macro average | 632,100 / 944,900 / 623,250 (all trainable) | 3 | 0.006288 | 0.010062 | 0.017679 | 0.004250 | 0.005452 | 0.007365 | 0.004580 |
| 17 | Random ranking (full catalog) | Macro average | 0 | 0 | 0.000368 | 0.000737 | 0.001473 | 0.000217 | 0.000335 | 0.000519 | 0.000265 |
| — | Raw Gemma 3 270M IT · random-normalized estimate | Macro average | 268,098,176 / 0 | 0 (zero-shot) | 0.000364 | 0.000674 | 0.001473 | 0.000229 | 0.000330 | 0.000529 | 0.000788 |

## Gemma 3 270M IT zero-shot reranking on 20 candidates

For each of 50 sampled test users per domain, Gemma 3 270M IT ranked the true next item alongside 19 random negatives. The random baseline gives the expected score on the same candidate set. These results measure performance within that 20-item pool. [Raw evaluation metrics](../outputs/raw_gemma_smoke/metrics.json) · [Random-normalized estimates](../raw_gemma/corrected_scores.md)

| Rank | Model | Domain | Parameters | Training epochs | Recall@5 | Recall@10 | Recall@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Random ranking (candidate pool) | Beauty | 0 | 0 | 0.250000 | 0.500000 | 1.000000 | 0.147423 | 0.227178 | 0.352013 | 0.179887 |
| 2 | Gemma 3 270M IT · zero-shot candidate reranking | Beauty | 268,098,176 / 0 | 0 (zero-shot) | 0.220000 | 0.460000 | 1.000000 | 0.115912 | 0.194083 | 0.328772 | 0.151971 |
| 1 | Random ranking (candidate pool) | Sports and Outdoors | 0 | 0 | 0.250000 | 0.500000 | 1.000000 | 0.147423 | 0.227178 | 0.352013 | 0.179887 |
| 2 | Gemma 3 270M IT · zero-shot candidate reranking | Sports and Outdoors | 268,098,176 / 0 | 0 (zero-shot) | 0.300000 | 0.420000 | 1.000000 | 0.199526 | 0.240253 | 0.385534 | 0.224113 |
| 1 | Random ranking (candidate pool) | Toys and Games | 0 | 0 | 0.250000 | 0.500000 | 1.000000 | 0.147423 | 0.227178 | 0.352013 | 0.179887 |
| 2 | Gemma 3 270M IT · zero-shot candidate reranking | Toys and Games | 268,098,176 / 0 | 0 (zero-shot) | 0.240000 | 0.480000 | 1.000000 | 0.165320 | 0.242746 | 0.371130 | 0.206826 |
| 1 | Random ranking (candidate pool) | Macro average | 0 | 0 | 0.250000 | 0.500000 | 1.000000 | 0.147423 | 0.227178 | 0.352013 | 0.179887 |
| 2 | Gemma 3 270M IT · zero-shot candidate reranking | Macro average | 268,098,176 / 0 | 0 (zero-shot) | 0.253333 | 0.453333 | 1.000000 | 0.160253 | 0.225694 | 0.361812 | 0.194303 |
