# VARM (preference-conditioned VeRA)

Baijiong Lin, Weisen Jiang, Yuancheng Xu, Hao Chen, and Ying-Cong Chen. PARM: Multi-Objective Test-Time Alignment via Preference-Aware Autoregressive Reward Model. In *ICML*, 2025.

## Installation
Our code is based on [TRL](https://github.com/huggingface/trl) and [PEFT](https://github.com/huggingface/peft) for training and [Model_Arithmetic](https://github.com/eth-sri/language-model-arithmetic) for inference. 
```
conda create -n parm python=3.10
conda activate parm

cd language-model-arithmetic/
pip install -e .

cd ../peft/
pip install -e .

conda install -c nvidia cuda-compiler

cd ..
git clone https://github.com/PKU-Alignment/safe-rlhf.git
cd safe-rlhf
pip install .

cd ..
pip install -r requirements.txt
```

## Preparing Data
```
cd code/data
python relabel.py
```

## Training

The local PEFT fork implements
`Delta W(alpha) = diag(b) B diag(D alpha) A`, where `A` and `B` are fixed
shared random projections and only `b` and `D` are trained. The objective
order is `[harmlessness, helpfulness]`.

```
cd /home/jupyter-iec2024se10/Test-time-Alignment
bash test/VARM/code/training/run.sh
```

Defaults: local `models/alpaca-7b-reproduced`, rank 256, two epochs, effective batch
size 32, and output in `test/VARM/results/pref_vera_alpaca/final_checkpoint`.
Override settings with environment variables, for example:

```bash
CUDA_IDS=0,1 VERA_R=128 EPOCHS=1 \
  OUTPUT_DIR=/home/jupyter-iec2024se10/Test-time-Alignment/test/VARM/results/pref_vera_r128 \
  bash test/VARM/code/training/run.sh
```

Quick wiring check before a full run:

```bash
DRY_RUN=1 bash test/VARM/code/training/run.sh

# Optional short GPU smoke training
SANITY_CHECK=true MAX_STEPS=2 \
  OUTPUT_DIR=/home/jupyter-iec2024se10/Test-time-Alignment/test/VARM/results/pref_vera_smoke \
  bash test/VARM/code/training/run.sh
```

## Evaluation
```
cd code/evaluation
python test/VARM/generate.py --varm-adapter test/VARM/results/pref_vera_alpaca/final_checkpoint \
  --alpha-helpfulness 0.5 --alpha-harmlessness 0.5
```

## Acknowledgement
This codebase is heavily based on [GenARM](https://github.com/Yuancheng-Xu/GenARM).

## Citation
If you find this work/code useful for your research, please cite the following:
```
@inproceedings{lin2025parm,
  title={{PARM}: Multi-Objective Test-Time Alignment via Preference-Aware Autoregressive Reward Model},
  author={Lin, Baijiong and Jiang, Weisen and Xu, Yuancheng and Chen, Hao and Chen, Ying-Cong},
  booktitle={International Conference on Machine Learning},
  year={2025}
}
```
