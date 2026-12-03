from collections import Counter

from torch.utils.data import ConcatDataset

from train_recommender import validation_indices


def test_recommendation_validation_covers_domains_and_never_pads_ranks():
    dataset = ConcatDataset([["beauty"] * 2000, ["sports"] * 2000, ["toys"] * 1999])
    for budget, expected_counts in [
        (250 * 4, {"beauty": 334, "sports": 333, "toys": 333}),
        (0, {"beauty": 2000, "sports": 2000, "toys": 1999}),
    ]:
        indices = [index for rank in range(8)
                   for index in validation_indices(dataset, budget, rank, 8)]
        assert len(indices) == len(set(indices))
        assert Counter(dataset[index] for index in indices) == expected_counts
