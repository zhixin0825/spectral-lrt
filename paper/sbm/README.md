# Rate-Optimal Spectral Likelihood-Ratio Clustering in Stochastic Block Models

**Zhixin Zhou · Revision v22 · December 12, 2026**

## Reading the paper

Start with the two-community example in Section 2. The count correction in Section 3 continues the example and Algorithm 1 describes the general case. Theorem 4.1 bounds the expected misclassification proportion by a constant times the risk of the oracle classifier. The comparison assumes the structural bounds in Section 2, diverging np and bounded np². Section 4.2 summarizes the proof.

The entry point is `main.tex`. The main exposition is in `article.tex`, followed by `experiments.tex`. The appendix files are listed in reading order.

| Appendix | File | Purpose |
| --- | --- | --- |
| A | `sharp_tail.tex` | Sharp Bernoulli testing bounds and perturbations |
| B | `geometry.tex` | Spectral concentration and weighted projections |
| C | `row_tail.tex` | Energy and counts of large spectral rows |
| D | `local_loo.tex` | Stability after deleting the tested vertex |
| E | `fitting.tex` | Initialization, probability estimates and repeated updates |
| F | `high_range.tex` | Exponential probability bounds above the logarithmic scale |
| G | `risk_proof.tex` | Conditioning, local exceptions and averaging |

## Building the paper

Open `main.tex` in a TeX editor or run the following in a POSIX shell.

```sh
sh build.sh
```

The script uses PDFLaTeX and BibTeX and produces `main.pdf`. It uses the included `main.bbl` if BibTeX is unavailable. The source package includes the figure, so building the paper requires no Python packages. The accompanying PDF was compiled with Tectonic and BibTeX. Line breaks may vary with the TeX distribution.

## Reproducing Figure 1

Run `python experiments/make_figure.py` with Python 3, pandas and Matplotlib installed. The script reads `experiments/production/summary.csv` and writes `figures/risk_ratios.pdf`. The 18 summary rows are the original v21 primary simulation results. Table 1 reports the mean misclassification at K = 3 and n = 8,000 as 0.001078 after rounding 0.0010775 to four significant figures.

The package contains aggregate results for the primary experiments. It omits individual graphs, stress-test replicates and simulation code.
