"""Tie-aware targets and prompt-held-out learning-curve helpers."""
from __future__ import annotations
from collections import defaultdict
from typing import Any,Sequence
import numpy as np

def oracle_weight_set(weights:Sequence[float],utilities:Sequence[float],tolerance:float)->set[float]:
    maximum=max(utilities);return {float(w) for w,u in zip(weights,utilities) if maximum-float(u)<=tolerance+1e-12}

def pairwise_examples(weights:Sequence[float],utilities:Sequence[float],tolerance:float)->list[tuple[float,float,int]]:
    result=[]
    for i in range(len(weights)):
        for j in range(i+1,len(weights)):
            delta=float(utilities[i])-float(utilities[j])
            if abs(delta)<=tolerance+1e-12:continue
            result.append((float(weights[i]),float(weights[j]),int(delta>0)))
    return result

def grouped_learning_subsets(rows:Sequence[dict[str,Any]],sizes:Sequence[int],seed:int=42)->list[list[int]]:
    by_prompt=defaultdict(list)
    for index,row in enumerate(rows):by_prompt[str(row["prompt_sha256"])].append(index)
    rng=np.random.default_rng(seed);prompts=np.asarray(sorted(by_prompt));rng.shuffle(prompts);ordered=[i for p in prompts for i in by_prompt[str(p)]]
    return [ordered[:min(int(size),len(ordered))] for size in sizes]
