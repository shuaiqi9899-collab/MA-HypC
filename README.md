# MA-HypC

Official implementation of **"MA-HypC: Regional Parameter Search for Fidelity-Robust Hyperbolic Clustering via Multi-Agent Reinforcement Learning"**.

![MA-HypC Framework](assets/fig2.png)

## Requirements

Python 3.10 with CPU PyTorch 2.0:

```bash
pip install -r requirements.txt
```

## Usage

Seven static datasets from the paper are provided in `data/` (`r15`, `asymmetric`, `spambase`, `bbcsport`, `aloi`, `digit_product`, `yaleface`):

```bash
python main.py --base-algo dbscan --dataset asymmetric --seed 109
python main.py --base-algo ac --dataset asymmetric --seed 109
python main.py --base-algo dbscan --dataset yaleface --seed 109
```

Larger datasets, such as CIFAR-10, can be supplied locally with `--input sample.npz` (keys `X` and `y`).

## Acknowledgements

Part of the code is adapted from [AR-DBSCAN](https://github.com/RingBDStack/AR-DBSCAN) and [silearn](https://github.com/SELGroup/UnDBot). We thank the authors for their open-source contributions. This code is for academic research only.
