"""Router architectures for phases 5--8; no backbone/PBLoRA parameters."""
from __future__ import annotations
import torch
from torch import nn

class SemanticActionQ(nn.Module):
    """Action-conditioned Q model with trainable semantic projections/history."""
    def __init__(self, scalar_dim:int, hidden_dim:int=4096, projection_dim:int=128, family:str="F4"):
        super().__init__();self.family=family
        self.base_projection=nn.Sequential(nn.Linear(hidden_dim,projection_dim),nn.GELU()) if family in {"F3","F4","F5"} else None
        self.parm_projection=nn.Sequential(nn.Linear(hidden_dim,projection_dim),nn.GELU()) if family in {"F4","F5"} else None
        self.delta_projection=nn.Sequential(nn.Linear(hidden_dim,projection_dim),nn.GELU()) if family in {"F4","F5"} else None
        self.history=nn.GRU(hidden_dim,projection_dim,batch_first=True) if family=="F5" else None
        semantic=projection_dim*(int(self.base_projection is not None)+int(self.parm_projection is not None)+int(self.delta_projection is not None)+int(self.history is not None))
        self.head=nn.Sequential(nn.Linear(scalar_dim+semantic+3,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,1))
    def forward(self,scalar,weight,base_hidden=None,parm_hidden=None,history=None):
        parts=[scalar,weight,weight.square(),weight*scalar.mean(-1,keepdim=True)]
        if self.base_projection is not None:parts.append(self.base_projection(base_hidden))
        if self.parm_projection is not None:parts.append(self.parm_projection(parm_hidden))
        if self.delta_projection is not None:parts.append(self.delta_projection(parm_hidden-base_hidden))
        if self.history is not None:parts.append(self.history(history)[1][-1])
        return self.head(torch.cat(parts,-1)).squeeze(-1)

class BestWeightClassifier(nn.Module):
    def __init__(self,input_dim:int,actions:int=11):
        super().__init__();self.network=nn.Sequential(nn.Linear(input_dim,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,actions))
    def forward(self,state):return self.network(state)
