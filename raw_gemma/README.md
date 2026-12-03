# Raw Gemma 3 270M Amazon zero-shot benchmark

This folder evaluates the unchanged local `gemma-3-270m-it` checkpoint as a
zero-shot next-item ranker. It does not load OneRec semantic IDs, alignment
weights, recommendation SFT weights, LoRA, or any interaction-trained ranker.

## Protocol

The main protocol follows the random-candidate experiment in
[LLMRank](https://arxiv.org/abs/2305.08845):

- use chronological interaction histories and leave the last item out;
- put the held-out item together with 19 uniformly sampled negative items;
- randomly shuffle the 20 candidates and ask the LLM to rank them listwise;
- report Recall/Hit Rate, NDCG, and MRR for the one held-out relevant item.

For this repository's test split, the prompt history is exactly `train + valid`
and the target is `test`, matching `onerec.data.RecommendationDataset`. Candidate
and user samples are deterministic under `--seed`.

This is an **oracle sampled-candidate reranking** benchmark. It does not measure
retrieval from all 11.9K--18.4K products in a domain, and `Recall@20` is always
1 because the target is deliberately inserted into a 20-item pool. The output
also includes the analytical random-ranking expectation and formatting
diagnostics. Missing or malformed generated IDs are appended in randomized
prompt order so every example still has a complete ranking.

## Run

Paper-style user count (200 users per domain):

```bash
python -m raw_gemma \
  --model-path gemma-3-270m-it \
  --max-users-per-domain 200 \
  --candidate-size 20 \
  --max-history 20 \
  --output-dir outputs/raw_gemma
```

Optional three-shuffle Borda aggregation reduces candidate-position bias at
roughly three times the generation cost:

```bash
python -m raw_gemma --bootstrap-rounds 3
```

`notebooks/raw_gemma_test.ipynb` runs a 50-user-per-domain, three-shuffle
subsample and saves its metrics under `outputs/raw_gemma_smoke/`.
