# WiRE-TPP

Wishart individual random effects in mixtures of neural temporal point processes.

Event sequences are clustered by a mixture of point processes, and a sequence may still differ
from the other sequences of its cluster. A sequence of cluster `k` draws its own random effects
once:

    eta_c ~ Dirichlet(kappa_kc m_kc)      mixing weights of event type c over L prototypes
    W     ~ Wishart(nu_k, Omega_k / nu_k) mixing matrix between event types
    g     ~ Gamma(a_k, a_k),  u_c ~ Gamma(b_k, b_k)    scales

and its events come with the intensity

    lambda_c(t) = g u_c [(1 - alpha_k) hbar_c(t) + alpha_k ((W^(1/2) sqrt(hbar(t)))_c)^2 + eps],
    hbar_c(t)   = sum_l eta_cl h_l(t).

The prototypes `h_l` are the outputs of one intensity network (COTIC or RoTHP), used as a black
box and shared by all clusters: with `L = C` it has the size of the same network without
clusters. The likelihood of a sequence is taken by Monte Carlo over `(eta, W)` with the scales
integrated exactly, and the model is trained by Adam on the marginal likelihood with
merge-and-split moves between clusters.

## Install

Python 3.11 or 3.12. Install the PyTorch build for your GPU first
([pytorch.org](https://pytorch.org/get-started/locally/)), then the package:

```bash
git clone https://github.com/VladislavZh/WiRE-TPP.git
cd WiRE-TPP
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e .
```

The runs of the paper were made with Python 3.11 and PyTorch 2.12 (CUDA 12.6) on one RTX 4090.

## Data

Download `wire_tpp_data.zip` from
[Google Drive](https://drive.google.com/drive/folders/1sI7bCz7oK1DVWl2D1YgRvJ55HYekLeO7) and
unpack it into the root of the repository. It holds the folder `data/` with the datasets of the
paper, one file `data/<name>/events.parquet` each:

| dataset | what it is | event types | sequences: train / val / test |
|---|---|---|---|
| `K5_C5`, `sin_K5_C5`, `trunc_K5_C5` | synthetic mixtures of Hawkes processes, 5 clusters | 5 | 1600 / 200 / 200 |
| `wishart_proto_K4_C5` | synthetic data generated from the model, 4 clusters | 5 | 1280 / 160 / 160 |
| `retweet` | Retweet | 3 | 23200 / 1450 / 1450 |
| `amazon` | Amazon | 8 | 6018 / 376 / 376 |
| `so` | StackOverflow | 22 | 5306 / 663 / 664 |

`wishart_proto_K4_C5` is generated from the model itself, with known parameters, and the
command below writes the same file:

```bash
wire-tpp generate --output data/wishart_proto_K4_C5
```

A file has a row per sequence:

| data      | columns                                         |
|-----------|-------------------------------------------------|
| synthetic | `source_id`, `label`, `horizon`, `times`, `marks` |
| real      | `split` (train / val / test), `source_id`, `times`, `marks` |

Synthetic data is split 80 / 10 / 10 at random with a fixed seed; real data comes with its split.
Times are divided by a scale fitted on the training sequences.

## Train

```bash
wire-tpp train --dataset K5_C5 --seed 0 --backbone cotic
```

trains the model on `data/K5_C5` with the settings of the paper for this dataset
(`protocols.py`) and writes the run to `runs/wire_tpp/full_cotic_K5_C5_s0`. After every
validation it prints the step, the validation NLL per unit of time, the ARI of the clusters
against the labels (-1 where the data has none) and the seconds since the last validation; at the
end it prints the test scores of the state with the least validation NLL.

| option | meaning |
|---|---|
| `--dataset` | `K5_C5`, `sin_K5_C5`, `trunc_K5_C5`, `wishart_proto_K4_C5`, `retweet`, `amazon`, `so` |
| `--backbone` | the intensity network: `cotic` or `rothp` |
| `--model` | `full` (default): the model; `no_matrix`: without the matrix `W`; `none`: the mixture without random effects; `plain`: the network without clusters (real data only) |
| `--seed` | seed of the run; the paper uses 0, 1, 2 |
| `--steps`, `--validate-every` | optimizer steps and steps between validations, if not the paper's; the first must be a multiple of the second |
| `--device` | `cuda` (default) or `cpu` |
| `--gpu-fraction` | share of the GPU memory for this run, e.g. `0.45` for each of two runs on one card |
| `--data`, `--runs`, `--output` | where the data lies (`data`), where runs are written (`runs/wire_tpp`), or the directory of this run |


## Layout

```text
src/wire_tpp/
  model.py         WireTPP: the cluster laws, the sampling of the random effects, log p_k(X);
                   PlainTPP: the same network without clusters
  likelihood.py    what a draw of the effects costs: event sums, compensators, exact scales
  wishart.py       Wishart draws, the parametrization of Omega, the matrix square root
  trainer.py       Trainer: fit() loops over epochs and calls step() (forward, backward, Adam)
                   and validate()
  split_move.py    the merge-and-split move between clusters
  split_scores.py  its choices: which cluster to free, how to cut another in two
  evaluation.py    likelihood and clustering scores of a partition
  logger.py        what a run writes down          checkpoint.py   the state it continues from
  protocols.py     settings of the paper's runs, assembly of a run
  data.py          reading, splitting and time normalization of event sequences
  networks/        intensity networks behind one interface: COTIC, RoTHP, THP; quadrature rules
  synthetic.py     generator of the heterogeneous synthetic data
  tables.py        tables of the paper from finished runs
  seeds.py         random streams from the seed of a run     files.py   atomic writes
  cli.py           command line
tests/             unit tests and short end-to-end runs on CPU
```

## Tests

```bash
CUDA_VISIBLE_DEVICES=-1 python -m unittest discover -s tests
```
