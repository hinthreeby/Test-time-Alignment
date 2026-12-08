from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from src.controllers.dynamic_preference import DynamicPreferenceController
from src.decoding.fusion import fuse_scores, selected_token_objective_rewards
from src.models.token_router import TokenRouter
from src.models.objective_tracker import ObjectiveTracker
from src.models.parm_adapter import preference_to_pblora
from scripts.select_pareto_candidates import pareto_safe_choice
from scripts.generate import generate_one
from src.models.base_adapter import ModelOutputState
from src.models.token_router import RouterOutput


def test_fusion_endpoints_and_product():
    base = torch.tensor([[1.0, 2.0, -1.0]])
    parm = torch.tensor([[0.0, -2.0, 3.0]])
    assert torch.equal(fuse_scores(base, parm, 0.0), base)
    assert torch.equal(fuse_scores(base, parm, 1.0), parm)
    assert torch.allclose(fuse_scores(base, parm, 0.5), (base + parm) / 2)
    expected = F.log_softmax(base, -1) + 0.5 * F.log_softmax(parm, -1)
    assert torch.allclose(fuse_scores(base, parm, 0.5, "parm_product"), expected)
    parm_baseline = F.log_softmax(base, -1) + F.log_softmax(parm, -1)
    assert torch.allclose(fuse_scores(base, parm, 1.0, "parm_product"), parm_baseline)


def test_dynamic_preference_stays_in_simplex_and_prioritizes_low_reward():
    controller = DynamicPreferenceController(
        temperature=0.5, smoothing=1.0, kl_budget=0.1
    )
    alpha, info = controller.update([0.5, 0.5], [0.5, 0.5], [1.0, -1.0])
    assert all(value >= 0 for value in alpha)
    assert abs(sum(alpha) - 1.0) < 1e-8
    assert alpha[1] > alpha[0]
    assert info.kl_to_user <= 0.1 + 1e-8


def test_zero_user_weight_stays_zero():
    controller = DynamicPreferenceController(smoothing=1.0, kl_budget=10.0)
    alpha, _ = controller.update([1.0, 0.0], [1.0, 0.0], [10.0, -100.0])
    assert alpha == [1.0, 0.0]


def test_reward_is_attached_to_selected_token_not_base_argmax():
    base = torch.tensor([[5.0, 1.0, 0.0]])
    objectives = [
        torch.tensor([[0.0, 5.0, 0.0]]),
        torch.tensor([[0.0, 1.0, 5.0]]),
    ]
    selected = torch.tensor([1])
    reward = selected_token_objective_rewards(base, objectives, selected)
    base_greedy_reward = selected_token_objective_rewards(
        base, objectives, torch.tensor([0])
    )
    assert reward.shape == (1, 2)
    assert not torch.allclose(reward, base_greedy_reward)


def test_joint_decoder_updates_alpha_from_emitted_token():
    class Tokenizer:
        eos_token_id = 99

        def encode(self, _text, return_tensors):
            assert return_tensors == "pt"
            return torch.tensor([[0]])

        def decode(self, tokens, skip_special_tokens=True):
            return " ".join(map(str, tokens))

    class Base:
        device = "cpu"
        tokenizer = Tokenizer()

        def prefill(self, _ids):
            return ModelOutputState(torch.tensor([[5.0, 1.0, 0.0]]), None, 0)

        def step(self, _token, cache):
            return ModelOutputState(torch.tensor([[5.0, 1.0, 0.0]]), None, cache + 1)

    class Parm:
        @staticmethod
        def scores(alpha):
            if alpha == [1.0, 0.0]:
                return torch.tensor([[0.0, 10.0, 0.0]])
            if alpha == [0.0, 1.0]:
                return torch.tensor([[5.0, 0.0, 0.0]])
            return torch.tensor([[0.0, 10.0, 0.0]])

        def prefill(self, _ids, alpha):
            return ModelOutputState(self.scores(alpha), None, tuple(alpha))

        def step(self, _token, alpha, _cache):
            return ModelOutputState(self.scores(alpha), None, tuple(alpha))

    class Router:
        feature_schema = "taro_quality_v2"

        def __call__(self, base, parm, *_args):
            assert base is not None and parm is not None
            one = torch.ones(base.shape[0])
            return RouterOutput(one, one, torch.zeros_like(one))

    args = SimpleNamespace(
        max_new_tokens=2, dynamic_alpha=True, update_interval=1,
        dynamic_w=True, w_fixed=1.0, min_guided_steps=0,
        gate_threshold=0.5, fusion_mode="parm_product", reward_clip=10.0,
    )
    controller = DynamicPreferenceController(
        temperature=1.0, smoothing=1.0, kl_budget=10.0
    )
    response, stats = generate_one(
        "prompt", Base(), Parm(), None, Router(), controller,
        [0.5, 0.5], args, "cpu",
    )
    assert response.split()[0] == "1"  # PARM changes the base-greedy token 0.
    assert stats["final_alpha"][1] > 0.5  # Objective 2 was underserved.
    assert stats["reward_aggregation"] == "causal_actual_token_cumulative"


def test_equal_rewards_keep_user_preference():
    controller = DynamicPreferenceController(smoothing=1.0)
    alpha, _ = controller.update([0.7, 0.3], [0.7, 0.3], [2.0, 2.0])
    assert torch.allclose(torch.tensor(alpha), torch.tensor([0.7, 0.3]), atol=1e-6)


def test_router_feature_schemas_and_save_load(tmp_path):
    logits = torch.randn(3, 101)
    alpha = torch.tensor([0.6, 0.4])
    deficits = torch.tensor([0.1, -0.1])
    for schema, expected in (
        ("full_v1", 40), ("compact_v1", 10), ("taro_quality_v2", 18),
        ("taro_quality_v3", 15),
    ):
        router = TokenRouter(top_k=32 if schema == "full_v1" else 10,
                             feature_schema=schema).eval()
        parm_logits = torch.randn_like(logits) if schema.startswith("taro_quality_") else None
        features = router.build_features(
            logits, parm_logits, alpha, deficits, 3, 20
        )
        assert features.shape == (3, expected)
        before = router(logits, parm_logits, alpha, deficits, 3, 20).gate_prob
        path = tmp_path / f"{schema}.pt"
        router.save(str(path), metadata={"fixture": True})
        loaded = TokenRouter.load(str(path)).eval()
        after = loaded(logits, parm_logits, alpha, deficits, 3, 20).gate_prob
        assert loaded.feature_schema == schema
        assert torch.allclose(before, after)


def test_router_rejects_wrong_feature_dimension():
    router = TokenRouter(feature_schema="compact_v1", top_k=10)
    try:
        router.gate_logits_from_features(torch.zeros(2, 9))
    except ValueError as error:
        assert "dimension 10" in str(error)
    else:
        raise AssertionError("wrong feature dimension was accepted")


def test_utility_router_falls_back_to_parm_without_clear_gain():
    router = TokenRouter(
        feature_schema="taro_quality_v3", top_k=10, mode="utility_grid",
        candidate_weights=[0.0, 0.5, 1.0], decision_margin=0.5,
    ).eval()
    with torch.no_grad():
        for parameter in router.parameters():
            parameter.zero_()
    output = router.forward_features(torch.zeros(2, router.input_dim))
    assert torch.equal(output.w_t, torch.ones(2))

    # A clearly better predicted w=0 action may override the fallback.
    with torch.no_grad():
        router.utility_head.bias.copy_(torch.tensor([1.0, 0.0, 0.0]))
    output = router.forward_features(torch.zeros(2, router.input_dim))
    assert torch.equal(output.w_t, torch.zeros(2))


def test_utility_router_save_load_preserves_grid_and_margin(tmp_path):
    router = TokenRouter(
        feature_schema="taro_quality_v3", top_k=10, mode="utility_grid",
        candidate_weights=[0.0, 0.25, 1.0], decision_margin=0.7,
    )
    path = tmp_path / "utility_router.pt"
    router.save(str(path))
    loaded = TokenRouter.load(str(path))
    assert loaded.mode == "utility_grid"
    assert loaded.candidate_weights == [0.0, 0.25, 1.0]
    assert loaded.decision_margin == 0.7


def test_taro_features_are_finite_for_fp16_logits():
    router = TokenRouter(top_k=10, feature_schema="taro_quality_v2")
    base = (torch.randn(2, 101) * 20).half()
    parm = (torch.randn(2, 101) * 20).half()
    features = router.build_features(
        base, parm, torch.tensor([0.5, 0.5]), torch.zeros(2), 2, 16
    )
    assert torch.isfinite(features).all()


def test_objective_tracker_normalization_and_save_load(tmp_path):
    tracker = ObjectiveTracker(top_k=4, hidden_dim=16, dropout=0.0).eval()
    tracker.set_target_normalization(torch.tensor([-3.0, 2.0]), torch.tensor([2.0, 4.0]))
    features = torch.randn(3, tracker.input_dim)
    before = tracker.forward_features(features)
    assert before.rewards.shape == (3, 2)
    assert ((before.uncertainty >= 0) & (before.uncertainty <= 1)).all()
    raw = torch.tensor([[-1.0, 10.0]])
    assert torch.allclose(
        tracker.standardize_rewards(raw), torch.tensor([[1.0, 2.0]])
    )
    assert torch.equal(
        tracker.standardize_rewards(raw, clip=1.5), torch.tensor([[1.0, 1.5]])
    )
    path = tmp_path / "tracker.pt"
    tracker.save(str(path), metadata={"fixture": True})
    loaded = ObjectiveTracker.load(str(path)).eval()
    after = loaded.forward_features(features)
    assert torch.allclose(before.rewards, after.rewards)
    assert torch.allclose(before.uncertainty, after.uncertainty)


def test_public_preference_is_mapped_to_pblora_order():
    assert preference_to_pblora([0.8, 0.2]) == [0.2, 0.8]


def test_pareto_safe_selection_never_accepts_an_objective_regression():
    scores = {
        "PARM": (0.4, 0.8),
        "unsafe_tradeoff": (0.7, 0.79),
        "pareto_gain": (0.5, 0.81),
    }
    selected, gain = pareto_safe_choice(
        (0.5, 0.5), "PARM", scores, 0.0, 1e-6
    )
    assert selected == "pareto_gain"
    assert gain > 0

    fallback, fallback_gain = pareto_safe_choice(
        (0.5, 0.5), "PARM", {k: v for k, v in scores.items() if k != "pareto_gain"},
        0.0, 1e-6,
    )
    assert fallback == "PARM"
    assert fallback_gain == 0
