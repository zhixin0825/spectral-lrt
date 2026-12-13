# Rate-Optimal Spectral Likelihood-Ratio Clustering in Stochastic Block Models

**Zhixin Zhou · Revision v23 · December 12, 2026**

## Reading the paper

Section 2 works through an oracle likelihood ratio for two communities. Section 3 uses the same numbers to illustrate how the observed degree corrects the reconstructed counts. Algorithm 1, Theorem 4.1 and Corollaries 4.2–4.3 specify the procedure and its guarantees.

The sharp testing scale is due to [Zhou and Li (2020)](https://doi.org/10.1214/20-EJS1686), first circulated in [2018](https://arxiv.org/abs/1812.11269). Section 4.1 explains the overlap with their earlier SBM result. Section 4.2 proves an exponent gap for two communities of unequal limiting sizes compared with the estimator in [Zhang (2024), Theorem 1](https://doi.org/10.1109/TIT.2024.3425581). Section 4.3 outlines the risk proof.

The entry point is `main.tex`. The main exposition is in `article.tex`, followed by `experiments.tex`. The appendix files are listed in reading order.

| Appendix | File | Purpose |
| --- | --- | --- |
| A | `sharp_tail.tex` | Stability of the Zhou–Li testing bound under score perturbations |
| B | `geometry.tex` | Spectral concentration and weighted projections |
| C | `row_tail.tex` | Energy and counts of large spectral rows |
| D | `local_loo.tex` | Stability after deleting the tested vertex |
| E | `fitting.tex` | Both initializers, probability estimates and repeated updates |
| F | `high_range.tex` | Exponential probability bounds above the logarithmic scale |
| G | `risk_proof.tex` | Conditioning, local exceptions, averaging and initialization |

## Building the paper

Open `main.tex` in a TeX editor or run the following in a POSIX shell.

```sh
sh build.sh
```

The script uses PDFLaTeX and BibTeX and produces `main.pdf`. It uses the included `main.bbl` if BibTeX is unavailable. Both figures are included. The accompanying PDF was compiled with Tectonic and BibTeX. Line breaks can vary with the TeX distribution.

## Figures and data

- Figure 1 is computed analytically. Run `python experiments/exponent_gap.py` with NumPy and Matplotlib to reproduce the exponent curves.
- Table 1 reports the repeated k-means++ results from Table 1 of [arXiv:2610.40531v1](https://arxiv.org/abs/2610.40531v1). The 18 rows have been checked against the published table. The per-replicate data for this series are outside this package.
- Table 2 and Figure 2 use the original radius-initialization summaries in `experiments/production/summary.csv`. Run `python experiments/make_figure.py` with pandas and Matplotlib to reproduce Figure 2.
- Table 3 reports the earlier, separate stress test with the radius initializer. The two primary series and the stress test are reported separately. No simulations were rerun for this revision.
