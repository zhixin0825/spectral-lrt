# Rate-Optimal Spectral Likelihood-Ratio Clustering in Stochastic Block Models

**Zhixin Zhou · Revision v23 · December 12, 2026**

[Read the paper](paper/sbm/main.pdf) · [Download the source package](paper/sbm/spectral-lrt-v23-source.zip) · [Browse the manuscript](paper/sbm/README.md)

Zhou and Li established the sharp Bernoulli testing benchmark in their [2018 preprint](https://arxiv.org/abs/1812.11269) and [2020 paper](https://doi.org/10.1214/20-EJS1686). This article asks whether the original degrees and one regularized eigensystem suffice to attain that benchmark after discarding the adjacency matrix.

Theorem 4.1 treats same-graph initialization. Corollaries 4.2 and 4.3 give complete procedures using repeated k-means++ or radius counts. Proposition 4.4 compares the error exponent with that of the particular spectral clustering procedure analyzed by Zhang (2024). Figure 1 shows how the gap depends on the smaller community's proportion.

This revision brings together the [October preprint](https://arxiv.org/abs/2610.40531) and the v22 manuscript. The [earlier EM manuscript](paper/current/main.pdf) studies a different procedure. Its [sources](paper/current/latex-source.zip) remain available. Older ZIP files and files with names beginning with `sbm_spectral_likelihood` are historical snapshots.

Build the current paper in a POSIX shell with

```sh
cd paper/sbm
sh build.sh
```
