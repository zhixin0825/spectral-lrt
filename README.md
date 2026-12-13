# Rate-Optimal Spectral Likelihood-Ratio Clustering in Stochastic Block Models

**Zhixin Zhou · Revision v22 · December 12, 2026**

[Read the paper](paper/sbm/main.pdf) · [Download the source package](paper/sbm/spectral-lrt-v22-source.zip) · [Browse the TeX files](paper/sbm/README.md)

The paper asks how accurately we can classify vertices after discarding the adjacency matrix and keeping only the raw degrees and a regularized eigensystem. Section 2 works through a two-community likelihood ratio. Section 3 uses the same example to show how the degree correction changes the counts and the final decision. Section 4 states the oracle bound and explains its proof.

To build the manuscript from the repository, run

```sh
cd paper/sbm
sh build.sh
```

The [earlier manuscript](paper/current/main.pdf) analyzes a different decoding procedure. Its [source package](paper/current/latex-source.zip) includes the fitted-profile assumption and proof correction in Lemma B.1. The two manuscripts use different oracle definitions and parameter ranges.

Earlier dated archives and the files named `sbm_spectral_likelihood.pdf` and `sbm_spectral_likelihood_source.zip` are historical snapshots. Use the links above for v22.
