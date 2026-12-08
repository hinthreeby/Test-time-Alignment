import numpy as np,torch
from PARM_TARO.adaptive_parm.fusion import adaptive_parm_logits,lambda_to_weight
from PARM_TARO.adaptive_revisit.exp1_headroom.analysis import actionable_rates,prompt_bootstrap
from PARM_TARO.adaptive_revisit.exp1_headroom.config import EVALUATED_WEIGHTS,FIXED_WEIGHT
from PARM_TARO.adaptive_revisit.exp1_headroom.generation import select_state_positions
from PARM_TARO.adaptive_revisit.exp1_headroom.manifest import prompt_hash
def test_fixed_mapping():
    assert FIXED_WEIGHT==.5 and float(lambda_to_weight(1.))==.5;a=torch.tensor([1.,3.]);b=torch.tensor([5.,1.]);torch.testing.assert_close(adaptive_parm_logits(a,b,.5),(a+b)/2)
def test_grid_control():assert EVALUATED_WEIGHTS==(0.,.2,.4,.5,.6,.8,1.)
def test_positions_cover_bins():
    bins=set()
    for case in range(3):
        positions=select_state_positions(100,case);assert len(positions)==2;bins.update("early" if x<34 else "middle" if x<67 else "late" for x in positions)
    assert bins=={"early","middle","late"}
def test_epsilon_rates():
    r=actionable_rates([0.,.0025,.0051,.02]);assert r=={"0.0":.75,"0.0025":.5,"0.005":.5,"0.01":.25}
def test_prompt_cluster_bootstrap():assert np.allclose(prompt_bootstrap({"a":.1,"b":.1,"c":.1},100),[.1,.1])
def test_hash():assert prompt_hash("x")==prompt_hash("x") and prompt_hash("x")!=prompt_hash("y")
