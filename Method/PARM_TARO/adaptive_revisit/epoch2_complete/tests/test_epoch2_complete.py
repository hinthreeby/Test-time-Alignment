import json
from pathlib import Path
import pytest
import torch

from PARM_TARO.adaptive_revisit.epoch2_complete.core import (
    assert_no_split_leakage, cache_identity, canonical_fused_logprobs,
    group_weights_by_token, hypervolume_2d, mip, normalized_static_parm_logprobs,
    parity_record, prompt_group_split, q_advantage, require_sha256, set_level_hv,
    unique_continuation_plan,
)
from PARM_TARO.adaptive_revisit.epoch2_complete.contracts import require_unsealed
from PARM_TARO.adaptive_revisit.epoch2_complete.config import OUT
from PARM_TARO.adaptive_revisit.epoch2_complete.learning import oracle_weight_set,pairwise_examples
from PARM_TARO.adaptive_revisit.epoch2_complete.policy import fitted_policy_iteration,root_cause_verdict

def test_fusion_static_parity_logic():
    a=torch.log_softmax(torch.tensor([1.,2.,-1.]),-1);b=torch.log_softmax(torch.tensor([-.5,3.,1.]),-1)
    torch.testing.assert_close(canonical_fused_logprobs(a,b,.5),normalized_static_parm_logprobs(a,b,1.))
    assert parity_record(a,b)["same_greedy_token"] and parity_record(a,b)["distribution_equivalent"]

def test_same_token_grouping_and_unique_continuation_reuse():
    mapping={0.:7,.1:7,.2:9,.5:7,1.:9};groups=group_weights_by_token(mapping)
    assert groups=={7:[0.,.1,.5],9:[.2,1.]}
    plan=unique_continuation_plan(mapping);assert len(plan)==2 and sum(len(x["weights"]) for x in plan)==5

def test_mip_uses_requested_alpha():
    rows=[{"helpfulness":1.,"harmlessness":0.,"alpha_helpfulness":1.},{"helpfulness":0.,"harmlessness":1.,"alpha_helpfulness":0.}]
    assert mip(rows)==1.

def test_set_level_hv_not_token_level_average():
    rows=[{"helpfulness":1.,"harmlessness":.5,"alpha_helpfulness":1.},{"helpfulness":.5,"harmlessness":1.,"alpha_helpfulness":0.}]
    assert hypervolume_2d([(1.,.5),(.5,1.)])==.75
    assert set_level_hv(rows)==.75

def test_prompt_group_split_keeps_groups_together_and_has_no_leakage():
    hashes=[f"p{i}" for i in range(10)];split=prompt_group_split(hashes)
    rows=[{"prompt_sha256":p,"study_split":split[p]} for p in hashes for _ in range(5)]
    assert_no_split_leakage(rows);assert {x for x in split.values()}=={"train","dev","holdout"}

def test_holdout_leakage_is_rejected():
    with pytest.raises(ValueError):assert_no_split_leakage([{"prompt_sha256":"x","study_split":"train"},{"prompt_sha256":"x","study_split":"holdout"}])

def test_historical_router_label_prefers_static_on_exact_tie():
    from PARM_TARO.adaptive_revisit.epoch2_complete.controlled_diagnostics import choose_label
    assert choose_label([{"weight":w,"utility":.7} for w in (0.,.5,1.)])==.5

def test_same_token_envelope_includes_every_preserving_weight():
    from PARM_TARO.adaptive_revisit.epoch2_complete.controlled_diagnostics import candidate_envelope_rows
    state={"state_id":"s","case_id":"c","sample_id":"p","prompt_sha256":"h","study_split":"train","alpha_helpfulness":.5,"alpha_harmlessness":.5,"absolute_position":0,"relative_position":0}
    def action(w,token,p):return {"weight":w,"top1_token_id":token,"probability_of_static_top1":p,"top1_probability":p,"margin":p/2,"entropy":1-p,"js":abs(w-.5)/10,"total_variation":abs(w-.5)/5,"kl_static_to_w":0.,"kl_w_to_static":0.,"topk_overlap":1.}
    rows,summary=candidate_envelope_rows(state,[action(0.,7,.4),action(.5,7,.5),action(1.,8,.6)])
    assert [r["weight"] for r in rows]==[0.,.5]
    assert summary["same_token_weight_count"]==2 and summary["nonstatic_same_token_weight_count"]==1
    assert summary["max_abs_confidence_delta"]==pytest.approx(.1) and summary["mixed_token_selection"] is True

def test_q_advantage_target():assert q_advantage(.72,.50)==pytest.approx(.22)

def test_resume_cache_identity_is_exact_and_stable():
    args=dict(prompt_hash="abc",alpha=[.5,.5],prefix_ids=[1,2],token_id=3,continuation_policy="static_w0.5")
    assert cache_identity(**args)==cache_identity(**args)
    assert cache_identity(**args)!=cache_identity(**{**args,"token_id":4})

def test_adapter_sha_guard(tmp_path:Path):
    p=tmp_path/"adapter";p.write_bytes(b"trusted");expected=__import__('hashlib').sha256(b"trusted").hexdigest();assert require_sha256(p,expected)==expected
    p.write_bytes(b"mutated")
    with pytest.raises(RuntimeError):require_sha256(p,expected)

def test_sealed_holdout_guard(monkeypatch,tmp_path):
    monkeypatch.setattr("PARM_TARO.adaptive_revisit.epoch2_complete.contracts.OUT",tmp_path)
    with pytest.raises(RuntimeError):require_unsealed("holdout")
    require_unsealed("dev")

def test_near_ties_are_not_forced_into_hard_pairwise_labels():
    weights=[0.,.5,1.];utility=[.5,.501,.7]
    assert oracle_weight_set(weights,utility,.21)==set(weights)
    assert pairwise_examples(weights,utility,.01)==[(0.,1.,0),(.5,1.,0)]

def test_policy_iteration_stops_after_failed_dev_round():
    result=fitted_policy_iteration("pi0",lambda p,k:[p],lambda labels,k:f"pi{k}",lambda p,k:{"mip":1. if k==0 else .9,"hv":1.},2)
    assert result["selected_round"]==0 and len(result["rounds"])==1

def test_root_cause_decision_tree():
    assert root_cause_verdict(headroom=False,learnable=False,data_curve=False,semantic_gain=False,offline_gain=False,e2e_gain=False,policy_consistency_gain=False)==["OLD_HEADROOM_NOT_REPRODUCED"]
    assert "ADAPTIVE_WEIGHTING_SUPPORTED" in root_cause_verdict(headroom=True,learnable=True,data_curve=True,semantic_gain=True,offline_gain=True,e2e_gain=True,policy_consistency_gain=True)
