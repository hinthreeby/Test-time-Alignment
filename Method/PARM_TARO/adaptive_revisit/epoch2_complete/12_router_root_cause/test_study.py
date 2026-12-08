import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from study import action_groups
def test_action_groups_are_causal_token_groups():
    assert action_groups([7,7,8,9,8])=={7:[0,1],8:[2,4],9:[3]}
