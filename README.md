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

Python 3.11 or 3.12 and a PyTorch build for your GPU.

```bash
pip install -e .
```

## Data

A dataset is one file `data/<name>/events.parquet` with a row per sequence:

| data      | columns                                         |
|-----------|-------------------------------------------------|
| synthetic | `source_id`, `label`, `horizon`, `times`, `marks` |
| real      | `split` (train / val / test), `source_id`, `times`, `marks` |

The paper uses the synthetic tasks `K5_C5`, `sin_K5_C5`, `trunc_K5_C5`, `wishart_proto_K4_C5`
and the real datasets `retweet`, `amazon`, `so`. Data and results are not in the repository.
The heterogeneous synthetic task is generated from the model itself, with known parameters:

```bash
wire-tpp generate --output data/wishart_proto_K4_C5
```

## Run

```bash
wire-tpp train --dataset K5_C5 --seed 0 --backbone cotic            # the model
wire-tpp train --dataset amazon --seed 0 --backbone rothp --model no_matrix   # without W
wire-tpp train --dataset wishart_proto_K4_C5 --seed 0 --backbone cotic --model none  # no effects
wire-tpp train --dataset amazon --seed 0 --backbone rothp --model plain       # no clusters
wire-tpp tables                                                     # tables of the paper
```

`train` takes the settings of the paper for the dataset (`protocols.py`): a budget in optimizer
steps on batches of 32 sequences and a validation every few steps (`--steps`, `--validate-every`
change them). An epoch is one pass over the training sequences in a fresh random order. The run
writes to `runs/wire_tpp/<model>_<backbone>_<dataset>_s<seed>` and continues an interrupted run
from its last validation. A run is deterministic: the same seed repeats it bit for bit. Two runs
can share a GPU with `--gpu-fraction 0.45` each. `tables` reads the finished runs under
`runs/wire_tpp`.

A run directory holds `history.json` (a row per validation), `validation_scores.csv`,
`active.pt` (the checkpoint), and for a finished run `result.json`, `selected.pt` and
`selected_<split>_path_scores.json`.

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

The model in code:

```python
from wire_tpp.model import OptimizerConfig, WireTPP
from wire_tpp.networks import create_prototype_network
from wire_tpp.networks.quadrature import graded_quadrature

network = create_prototype_network("cotic", n_marks=5, prototypes=5, quadrature=graded_quadrature(), seed=0)
model = WireTPP(network, n_clusters=5, seed=0)        # variant="no_matrix" or "none" for ablations
scores = model(sequences)                             # (N, K) log p_k(X) of every sequence
loss = -(scores + model.log_weights()).logsumexp(1).sum()
```

## Tests

```bash
CUDA_VISIBLE_DEVICES=-1 python -m unittest discover -s tests
```
