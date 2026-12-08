from __future__ import annotations

import torch

from osln_trainer import objective_sequence_scores


def test_safety_retains_summed_sequence_scores():
    sums0 = torch.tensor([-10.0, -20.0])
    sums1 = torch.tensor([-12.0, -18.0])
    lengths0 = torch.tensor([5, 10])
    lengths1 = torch.tensor([3, 6])
    scores = objective_sequence_scores(sums0, sums1, lengths0, lengths1, "safe")
    assert torch.equal(scores, torch.stack((sums0, sums1), dim=1))


def test_helpfulness_uses_per_token_average():
    sums0 = torch.tensor([-10.0, -20.0])
    sums1 = torch.tensor([-12.0, -18.0])
    lengths0 = torch.tensor([5, 10])
    lengths1 = torch.tensor([3, 6])
    scores = objective_sequence_scores(sums0, sums1, lengths0, lengths1, "help")
    assert torch.allclose(scores, torch.tensor([[-2.0, -4.0], [-2.0, -3.0]]))


def test_nonpositive_length_fails_closed():
    try:
        objective_sequence_scores(
            torch.tensor([-1.0]), torch.tensor([-1.0]), torch.tensor([0]), torch.tensor([1]), "help"
        )
    except ValueError as error:
        assert "positive" in str(error)
    else:
        raise AssertionError("zero-length response must fail")

