# Random-normalized Raw Gemma scores

## Correction method

Raw Gemma was evaluated as an oracle reranker over 20 candidates (the test target plus 19 random negatives), while `no_lora` and `lora` retrieve from each domain's full catalog. To put the values on one approximate scale, this table preserves Raw Gemma's relative deviation from its own random baseline:

```text
relative_factor = raw_gemma_sampled / random_sampled_20
raw_gemma_corrected = random_full_catalog * relative_factor
```

For full-catalog random ranking with one relevant target:

- `Recall@K = K / catalog_size`
- `NDCG@K = sum(1 / log2(rank + 1), rank=1..K) / catalog_size`
- `MRR = H_catalog_size / catalog_size`

Each cell is `score (multiple of the matching random baseline)`. Raw Gemma's multiplier comes from the 20-candidate smoke test; the other rows use the full-catalog random baseline directly.

## Full-catalog-scale comparison

| Domain | Model | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | MRR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Beauty | Random full catalog | 0.000413 (1.00×) | 0.000244 (1.00×) | 0.000826 (1.00×) | 0.000375 (1.00×) | 0.001653 (1.00×) | 0.000582 (1.00×) | 0.000825 (1.00×) |
| Beauty | Raw Gemma corrected | 0.000364 (0.88×) | 0.000192 (0.79×) | 0.000760 (0.92×) | 0.000321 (0.85×) | 0.001653 (1.00×) | 0.000543 (0.93×) | 0.000697 (0.84×) |
| Beauty | No LoRA | 0.011358 (27.49×) | 0.006870 (28.19×) | 0.019765 (23.92×) | 0.009574 (25.50×) | 0.030094 (18.21×) | 0.012176 (20.93×) | 0.007232 (8.77×) |
| Beauty | LoRA | 0.025533 (61.80×) | 0.016490 (67.68×) | 0.038635 (46.75×) | 0.020682 (55.08×) | 0.056611 (34.25×) | 0.025206 (43.32×) | 0.016466 (19.97×) |
| Sports and Outdoors | Random full catalog | 0.000272 (1.00×) | 0.000161 (1.00×) | 0.000545 (1.00×) | 0.000248 (1.00×) | 0.001090 (1.00×) | 0.000384 (1.00×) | 0.000566 (1.00×) |
| Sports and Outdoors | Raw Gemma corrected | 0.000327 (1.20×) | 0.000217 (1.35×) | 0.000458 (0.84×) | 0.000262 (1.06×) | 0.001090 (1.00×) | 0.000420 (1.10×) | 0.000705 (1.25×) |
| Sports and Outdoors | No LoRA | 0.005731 (21.04×) | 0.003277 (20.40×) | 0.009776 (17.95×) | 0.004581 (18.51×) | 0.015197 (13.95×) | 0.005947 (15.51×) | 0.003389 (5.98×) |
| Sports and Outdoors | LoRA | 0.013512 (49.61×) | 0.008809 (54.85×) | 0.021771 (39.96×) | 0.011456 (46.28×) | 0.031659 (29.06×) | 0.013967 (36.42×) | 0.009049 (15.98×) |
| Toys and Games | Random full catalog | 0.000419 (1.00×) | 0.000247 (1.00×) | 0.000839 (1.00×) | 0.000381 (1.00×) | 0.001677 (1.00×) | 0.000590 (1.00×) | 0.000836 (1.00×) |
| Toys and Games | Raw Gemma corrected | 0.000403 (0.96×) | 0.000277 (1.12×) | 0.000805 (0.96×) | 0.000407 (1.07×) | 0.001677 (1.00×) | 0.000622 (1.05×) | 0.000961 (1.15×) |
| Toys and Games | No LoRA | 0.006645 (15.85×) | 0.004015 (16.24×) | 0.011900 (14.19×) | 0.005708 (14.98×) | 0.022048 (13.15×) | 0.008258 (13.99×) | 0.004546 (5.44×) |
| Toys and Games | LoRA | 0.021688 (51.72×) | 0.014919 (60.33×) | 0.030497 (36.36×) | 0.017730 (46.53×) | 0.044148 (26.32×) | 0.021167 (35.85×) | 0.014768 (17.67×) |
| Macro average | Random full catalog | 0.000368 (1.00×) | 0.000217 (1.00×) | 0.000737 (1.00×) | 0.000335 (1.00×) | 0.001473 (1.00×) | 0.000519 (1.00×) | 0.000742 (1.00×) |
| Macro average | Raw Gemma corrected | 0.000364 (0.99×) | 0.000229 (1.05×) | 0.000674 (0.92×) | 0.000330 (0.99×) | 0.001473 (1.00×) | 0.000529 (1.02×) | 0.000788 (1.06×) |
| Macro average | No LoRA | 0.007911 (21.48×) | 0.004720 (21.74×) | 0.013813 (18.75×) | 0.006621 (19.78×) | 0.022447 (15.24×) | 0.008794 (16.96×) | 0.005055 (6.81×) |
| Macro average | LoRA | 0.020244 (54.97×) | 0.013406 (61.73×) | 0.030301 (41.14×) | 0.016623 (49.67×) | 0.044139 (29.96×) | 0.020113 (38.78×) | 0.013428 (18.09×) |

## Raw Gemma calibration factors

These are the observed Raw Gemma/random ratios in the 20-candidate test. A value above 1 means better than random and below 1 means worse than random.

| Domain | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Beauty | 0.880× | 0.786× | 0.920× | 0.854× | 1.000× | 0.934× | 0.845× |
| Sports and Outdoors | 1.200× | 1.353× | 0.840× | 1.058× | 1.000× | 1.095× | 1.246× |
| Toys and Games | 0.960× | 1.121× | 0.960× | 1.069× | 1.000× | 1.054× | 1.150× |
| Macro average | 1.013× | 1.087× | 0.907× | 0.993× | 1.000× | 1.028× | 1.080× |

The corrected macro row is computed by correcting each domain first and then averaging the three corrected scores. Its displayed random multiple can therefore differ slightly from the sampled macro factor above because the full-catalog random baselines differ by domain.

## Interpretation limits

- This is a random-normalized heuristic, not a measured full-catalog Raw Gemma result. Candidate-set difficulty need not scale linearly with catalog size.
- Raw Gemma used only 50 users per domain and three shuffled ranking rounds, so its factors have high sampling uncertainty.
- `Recall@20` contributes no Raw Gemma signal: both Raw Gemma and random ranking equal 1 because all 20 candidates are returned.
- Raw Gemma never produced a complete 20-item ranking in the smoke test; missing IDs were appended in randomized prompt order.
- LoRA/no-LoRA values are measured full-catalog results, not corrected estimates.

