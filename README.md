# \# Reproduction: Pretraining Recurrent Networks without Recurrence (SMT \& DMT)

# 

# Research project reproducing and analyzing \*\*"Pretraining Recurrent Networks without Recurrence"\*\* (Akarsh Kumar \& Phillip Isola, MIT, 2026 — \[arXiv:2606.06479](https://arxiv.org/abs/2606.06479)).

# 

# \## Team

# \- Georgescu David (`<david.georgescu@s.unibuc.ro>`)

# \- `Cojanu Denis Gabriel` (`<email-institutional>`)

# \- `Ciobanu Robert Valentino`

# 

# 

# \## Repository Structure \& Attribution

# \- `src/` (`model.py`, `train\_smt.py`, `train\_dmt.py`, `experiment\_utils.py`, `util.py`, `main.ipynb`, `my\_datasets/`): Reference code from the official repository (`akarshkumar0101/smt`, Apache-2.0 License).

# \- `notebooks/01\_eda.ipynb`: \*(Ours)\* Exploratory Data Analysis on synthetic tasks, MNIST, and TinyStories.

# \- `src/train\_bptt.py`: \*(Ours — planned)\* Matched BPTT baseline for direct comparison with SMT/DMT.

# \- `src/eval.py`: \*(Ours — planned)\* Evaluation, drift analysis, and qualitative comparisons.

# \- `docs/`: Preliminary plan, final report, and presentation slides.

# \- `results/figures/`: Generated EDA plots and training curves.

# 

# \## Mid-Term Plan (December 18)

# 1\. Related work synthesis (BPTT, SMT/DMT, NextLat, PSRs, DAgger).

# 2\. Preliminary EDA on synthetic benchmarks, MNIST (pixel sequences), and TinyStories (byte-level text).

# 3\. Compute-aware modeling plan \& smoke-test benchmark (Teacher vs. BPTT vs. SMT vs. SMT+DMT).

# 4\. Bottlenecks and open questions for mentor feedback.

