# QALSH4C: Chamfer Distance Estimation with a Certified Sample Size

This repository holds the code and the experiment scripts of the paper
*QALSH4C: Adapting Query-Aware Locality-Sensitive Hashing for Chamfer Distance Estimation*.

The directed Chamfer distance from a set of source vectors A to a set of target vectors B is
C(A -> B) = sum over a in A of d(a, B), where d(a, B) is the distance from a to its nearest vector in B, under the
l1 or l2 norm. Computing it exactly needs one nearest-neighbor search per source vector. The importance sampling
estimator of Bakshi et al. needs exact searches only for T sampled source vectors, but T has so far been set by hand.
QALSH4C fixes T before it reads any data: T = 983 for l1 and 1,065 for l2 at error tolerance 0.1 and failure
probability 0.1, for every A and B.

## How it works

1. **Crude distances.** QALSH-CrudeNN, an adapted Query-Aware LSH (QALSH) search, returns for every source vector a a
   crude distance D_a >= d(a, B). It processes the projection entries of all m random lines in non-decreasing
   projection distance, has no limit on the number of candidates, and stops once the best distance found is at most
   gamma times the search radius (gamma = c^1.5 by default).
2. **Sample size.** E[D_a] <= kappa_exp d(a, B), where the overestimation degree kappa_exp is an integral of
   binomial tail probabilities that depends only on the QALSH parameters and gamma. The program computes a certified
   upper bound on kappa_exp by interval arithmetic (`src/kappa.cc`) and sets
   T = ceil((kappa_exp - 1) / (delta epsilon^2)).
3. **Sampling.** It draws T source vectors with probability D_a / D, where D is the sum of all D_a, computes their
   exact nearest-neighbor distances in one blocked scan of B, and returns eta = (1/T) sum D d(x, B) / D_x.

Everything the estimator does runs in C++. The Python and shell scripts only run the binary and the baselines (FAISS,
HNSW, IVF) and turn the results into the tables and figures of the paper.

## Build

Requirements: CMake 3.28.3 or newer, Ninja, and GCC 13 or newer (we used GCC 15.2). CLI11, Eigen and nlohmann-json
are vendored under `third_party`. OpenMP is used when CMake finds it.

```bash
cmake --workflow --preset release   # build/release/qalsh4c (-O3 -DNDEBUG -march=native)
cmake --workflow --preset dev       # build/dev/qalsh4c with ASan/UBSan and the tests
ctest --preset dev
```

## Quick start

`data/federalist` is a small dataset that the tests also use.

```bash
B=build/release/qalsh4c

# Certified overestimation degree and sample size for l1 at c = 2, for epsilon = 0.3 and 0.1.
$B kappa -p 1 -c 2 -e 0.3 0.1

# QALSH4C with the certified T (epsilon and delta default to 0.1).
$B -T 24 estimate -p 2 -d data/federalist --direction ab sampling qalsh -c 2

# Exact Chamfer distance by the blocked linear scan.
$B -T 24 estimate -p 2 -d data/federalist --direction ab ann linear_scan
```

## Data format

A dataset is a directory with `A.bin` and `B.bin`, the source and target vectors as row-major float32 matrices, and
`metadata.json`:

```json
{"num_dimensions": 300, "num_points": {"a": 1880, "b": 1178},
 "chamfer_distances": {"l1": {"ab": 37563.8, "ba": 22028.1}, "l2": {"ab": 2719.1, "ba": 1597.5}}}
```

The Chamfer distances are optional. When they are present, the program also prints the relative error.

## Datasets of the paper

The eight datasets of the paper are in a public
[Google Drive folder](https://drive.google.com/drive/folders/13na-dELV3mqMd3BNitE5K8OZpvVf7BpP). Each archive holds one
dataset directory. Unpack it with `zstd -d -c NAME.tar.zst | tar -x` (on macOS, `brew install zstd` first).
`SHA256SUMS` in the same folder lists the checksums of the archives.

| Dataset | d | \|A\| | \|B\| | Source | Archive |
|---|---:|---:|---:|---|---|
| P53 | 5,408 | 15,526 | 15,527 | p53 mutants from the UCI repository (Lathrop, 2009), split at random | `p53.tar.zst` (376 MiB) |
| Trevi | 4,096 | 20,000 | 80,801 | image patches of the Trevi Fountain (Winder and Brown, 2007), split at random | `trevi.tar.zst` (433 MiB) |
| COCO->Flickr | 4,096 | 123,287 | 31,014 | VGG-16 features of COCO (A) and Flickr30K (B) released by Karpathy and Fei-Fei | `coco2flickr.tar.zst` (879 MiB) |
| StyleGAN2 | 2,048 | 50,000 | 100,000 | CIFAR-10 training images (A) and StyleGAN2-ADA images (B) of dgm-eval, FID Inception-v3 features | `cifar10-stylegan2.tar.zst` (1.0 GiB) |
| iDDPM | 2,048 | 50,000 | 100,000 | as above, with iDDPM images | `cifar10-iddpm.tar.zst` (1.0 GiB) |
| WGAN-GP | 2,048 | 50,000 | 100,000 | as above, with WGAN-GP images | `cifar10-wgangp.tar.zst` (1.0 GiB) |
| DBpedia | 3,072 | 50,000 | 950,000 | OpenAI text-embedding-3-large embeddings of DBpedia entities (Supabase), split at random | `dbpedia.tar.zst` (10.6 GiB) |
| Enron | 1,369 | 20,000 | 75,287 | bigram vectors of Enron emails (Li et al., 2019), split at random | `enron.tar.zst` (56 MiB) |

The datasets are derived from the sources above, whose terms of use apply.

To build them from the original releases instead: `scripts/vldb/prepare_karpathy.py` (COCO->Flickr),
`scripts/vldb/prepare_dbpedia1m.py` (DBpedia) and `scripts/vldb/prepare_dgm_cifar10.py` (StyleGAN2, iDDPM and
WGAN-GP). Each script describes its inputs in its header.

## Reproducing the paper

We ran every experiment on one machine with an AMD Ryzen 9 5900X (12 cores, 24 threads) and 121 GiB of memory. The
scripts need Python 3 with numpy. The ANN baselines also need faiss and hnswlib, and `prepare_dgm_cifar10.py` needs
torch, torchvision and pytorch-fid on a GPU.

The drivers in `scripts/vldb` run the experiments phase by phase into a results directory. They contain the paths of
our machine (the results directories at the top of each driver, and the dataset directories in `common.sh`). Change
them before running.

1. `v3.sh` runs every phase on the original datasets.
2. `nofilter.sh` (v4) reruns every timed QALSH4C phase with the default settings of the binary. The times in the paper
   come from this run.
3. `v5.sh` runs the StyleGAN2, iDDPM and WGAN-GP datasets through every phase with the settings of v4.
4. `merge_final8.py` merges the three runs into one directory for the eight datasets of the paper.

| Paper | Script |
|---|---|
| Table 7, running time (Sect. 5.2) | `realcost.sh`, summarized by `scripts/dasfaa/summarize_cost.py` |
| Table 8, observed error (Sect. 5.3) | `randomness.sh` |
| Figure 6, alternative ANN indexes (Sect. 5.4) | `ann.sh`, `anncmp.py` and `ann_weights.py`, plotted by `make_ann_figure.py` |
| Figure 7, uniform and quadtree sampling at equal time (Sect. 5.4) | `equaltime.sh`, plotted by `make_equal_time_figure.py --column` |
| Table 9, stopping rules (Sect. 5.5) | `ablation.sh` |
| Table 10, speed parameters (Sect. 5.5) | `ablation.sh` (gamma), `csweep.sh` (c) and `betaabl.sh` (beta), tabulated by `make_param_table.py` |
| Figure 8, error tolerance (Sect. 5.6) | `epsweep.py`, plotted by `make_epsweep_figure.py --column` |
| Table 11, memory (Sect. 5.7) | `memory.sh` |
| Plain heap search (Sect. 4.3) | `refnf.sh` |

`scripts/dasfaa` holds helpers that the drivers reuse, such as the FAISS scan (`faiss_exact.py`) and the equal-time
calibration (`runs/final/recalib.py`).

## Command-line options

`qalsh4c estimate -p {1,2} -d DIR --direction {ab,ba} sampling [options] METHOD`, where METHOD is `qalsh`, `uniform`,
`quadtree` or `precomputed`:

| Option | Meaning |
|---|---|
| `-n T` | Sample size (by default, `qalsh` takes the certified T from `-e` and `--delta`) |
| `--use-cache` | Reuse or write the crude distances in the dataset directory. The file does not record c, gamma or the stopping rule, so delete it after changing them |
| `--repeats R` | Draw R independent samples from the same crude distances |
| `--exact-distances FILE` | Look up d(a, B) of the sampled vectors in a float64 file written by `ann --save-distances` |
| `precomputed -f FILE` | Use crude distances from a float32 file, for example those of an ANN index |
| `quadtree --max-levels L` | The quadtree crude distances of Bakshi et al.'s code |

Global options: `-T` threads, `--seed N` or `--use-fixed-seed`, and `--qalsh-continuous-ratio` (the stopping ratio
gamma, where the default 0 means c^1.5). The stopping rules compared in the paper are selected by
`--qalsh-stop-rule round --qalsh-scan-order quanta --qalsh-advance-check false`, with `--qalsh-mid-round-ratio 0` for
the round-end rule of QALSH and `--qalsh-stop-within-round` for the within-round rule. `kappa` takes the same options
and certifies the overestimation degree of the selected rule.

## Repository layout

| Path | Contents |
|---|---|
| `src` | the estimator, the exact scan and the certified bound (`kappa.cc`) |
| `src/qalsh` | the QALSH index and QALSH-CrudeNN ([README](src/qalsh/README.md)) |
| `tests` | unit and regression tests |
| `scripts/vldb` | the experiments, tables and figures of the paper |
| `scripts/dasfaa` | helpers reused by `scripts/vldb` |
| `data/federalist` | a small example dataset |

Other files (`scripts/*.local.*`, `openspec`, `slides`, and the scaling and thread scripts in `scripts/vldb`) come from
earlier stages of the project and are not needed to reproduce the paper.

## License

MIT, see [LICENSE](LICENSE).
