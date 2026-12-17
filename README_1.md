# smt-reproduction

Reproducere experimentală și evaluare comparativă pentru lucrarea ***Pretraining Recurrent Networks without Recurrence*** (Akarsh Kumar & Phillip Isola, MIT, 2026 — [arXiv:2606.06479](https://arxiv.org/abs/2606.06479)).

Ideea centrală a metodei este antrenarea unui RNN neliniar fără propagarea secvențială a gradienților prin timp (BPTT): un Transformer (*Teacher*) generează în paralel stările de memorie optime din trecut, iar RNN-ul învață supervizat tranziția pe un singur pas (**SMT — Supervised Memory Training**), urmat de un fine-tuning *on-policy* cu rollout (**DMT — DAgger Memory Training**) pentru corectarea derivei (*drift*) la inferență.

---

## Echipa

- **Georgescu David** (`david.georgescu@s.unibuc.ro`)
- **Cojanu Denis Gabriel**
- **Ciobanu Robert Valentino**

---

## Structura Repository-ului

Codul de bază din `src/` (`model.py`, `train_smt.py`, `train_dmt.py`, `experiment_utils.py`, `util.py`, `my_datasets/`) este preluat din repository-ul oficial al autorilor (`akarshkumar0101/smt`, licență Apache-2.0).

Contribuțiile și componentele adăugate în acest proiect:
- `notebooks/` — notebook-uri Google Colab pentru EDA, antrenare SMT, fine-tuning DMT, baseline BPTT (LSTM) și evaluare comparativă (`05_evaluare_comparatie.ipynb`).
- `results/figures/` — graficele generate din EDA, curbele individuale de antrenare, comparația de eficiență, heatmap-ul cantitativ și completările condiționate MNIST.
- `docs/` — referatul științific complet (format PDF și proiect LaTeX / Overleaf).

---

## Articole Conexe

1. **Kumar & Isola (2026)**, *Pretraining Recurrent Networks without Recurrence* (`arXiv:2606.06479`) — lucrarea reprodusă (SMT + DMT).
2. **Bengio, Simard & Frasconi (1994)**, *Learning Long-Term Dependencies with Gradient Descent is Difficult* — demonstrează dispariția și explozia gradienților în BPTT pe secvențe lungi.
3. **Hochreiter & Schmidhuber (1997)**, *Long Short-Term Memory* — arhitectura LSTM cu porți multiplicative, folosită ca baseline BPTT în evaluarea noastră.
4. **Littman & Sutton (2001)**, *Predictive Representations of State* — conceptul de stare predictivă (PSR), operaționalizat de obiectivul de decodare al profesorului din SMT.
5. **Ross, Gordon & Bagnell (2011)**, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* — algoritmul DAgger, baza teoretică pentru corectarea drift-ului în etapa DMT.
6. **Vaswani et al. (2017)**, *Attention Is All You Need* — arhitectura Transformer cu paralelism temporal $\mathcal{O}(1)$, dar memorie $\mathcal{O}(T)$ la inferență.
7. **Orvieto et al. (2023)**, *Resurrecting Recurrent Neural Networks for Long Sequences* (`arXiv:2303.06349`) și **Gu & Dao (2023)**, *Mamba* — paralelizarea RNN-urilor prin recurență liniară; SMT urmărește paralelismul păstrând recurența neliniară.
8. **Lim et al. (2024)**, *Parallelizing Non-Linear Sequential Models over the Sequence Length (DEER)* — paralelizare prin puncte fixe, care aproximează tot BPTT.

---

## Date și Analiză Exploratorie (EDA)

Reproducerea completă a fost realizată pe **MNIST (pixel-cu-pixel / Attneave's task)**:
- **Format:** imaginile clasice $28 \times 28$ grayscale (LeCun & Cortes, 1998) sunt aplatizate de `mnist.py` în ordine *raster-scan* într-un singur vector 1D `uint8` (valori `0–255`), fără tokeni de separare între cifre.
- **Dimensiune:** `47,040,000` tokeni în train (60.000 imagini, 45 MB) și `7,840,000` tokeni în test (10.000 imagini, 7.5 MB).
- **Distribuția pixelilor:** raritate accentuată — **80,88%** dintre pixeli sunt `0` (fundal negru) și doar **19,12%** sunt activi (`> 0`), cu un vârf pronunțat spre `255`.
- **Structură intrinsecă (PCA pe 5.000 imagini):** primele 2 componente principale explică **16,7%** din varianță (separând clar cifre precum `0` și `1`), **86 de componente** acoperă **90%** din varianță, iar **150 de componente** ating **95%**, justificând compresia într-o stare de memorie fixă.

*(Repository-ul oficial include și scripturi pentru **TinyStories** byte-level și task-uri sintetice `ParityDataset`/`StackDataset`, însă experimentele noastre comparative s-au concentrat pe MNIST din motive de buget computațional pe T4.)*

---

## Modele Comparate

Pentru o comparație echitabilă pe un GPU **NVIDIA T4 (15 GB)**, am scalat arhitecturile păstrând un număr aproape identic de parametri (**~1,64–1,65M**):

1. **SMT Encoder\* (Teacher):** Transformer Encoder–Decoder (`d_model=128`, 4 capete, 8 tokeni de memorie, `mem_size=1024`) — referința superioară (1,65M parametri).
2. **SMT-only RNN:** Transformer-RNN (`depth=4`, `decoder=2`, 1,64M parametri) antrenat doar cu `train_smt.py`, evaluat la iterația 0 a DMT (înainte de corectarea drift-ului).
3. **SMT → DMT RNN:** varianta completă — preantrenare SMT (2.000 iterații) + fine-tuning *on-policy* DMT (150 iterații).
4. **BPTT RNN (LSTM):** baseline clasic cu 2 straturi LSTM (`emb=128`, `hidden=336`, `seq_len=320`, `batch=64`, AdamW `lr=1e-3`, 1,65M parametri), antrenat 2.000 iterații prin BPTT.

---

## Rezultate Experimentale pe NVIDIA T4

### 1. Evaluare Cantitativă (Next-Token Prediction pe Test)

Pentru comparabilitate strictă, am izolat exclusiv pierderea Cross-Entropy de predicție a următorului pixel (`loss_decoder_test` / `loss_readout_test`) pentru SMT și DMT, identică cu `loss_test` pentru BPTT.

| Model | Parametri (M) | Iterații | Timp Total (T4) | Best Test Loss | Perplexity ($\exp(\mathcal{L})$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SMT Encoder\* (Teacher)** | 1,65 | 2.000 | 12,40 min | 0,5265 | 1,69 |
| **SMT-only RNN** | 1,64 | 2.000 | 12,40 min | 4,3429 | 76,93 |
| **SMT → DMT RNN** | 1,64 | 2.000 + 150 | 45,57 min | **0,6536** | **1,92** |
| **BPTT RNN (LSTM)** | 1,65 | 2.000 | **3,42 min** | 0,6979 | 2,01 |

**Concluzii cantitative:**
- **SMT → DMT depășește BPTT** la același buget de parametri (`0,6536` vs. `0,6979` Test Loss; `1,92` vs. `2,01` Perplexity).
- **Rolul critic al DMT:** fără fine-tuning *on-policy*, `SMT-only` suferă un drift sever (`4,3429`, PPL `76,93`), pe care DMT îl reduce de aproape **7×** în doar ~110 iterații.
- **Compromis temporal:** pe T4, BPTT este cel mai rapid în timp real (`3,42 min`), în timp ce rularea recurentă din DMT domină costul pipeline-ului (`33,17 min` pentru 150 iterații).

### 2. Evaluare Calitativă (Completare Condiționată MNIST)

Am testat generarea autoregresivă (temperatură $\tau = 0,9$) pe cifra `7` din setul de test, oferind modelului primii **25%**, **50%** și **75%** dintre pixeli (zona ascunsă mascată cu gri):
- **BPTT (LSTM):** la `50%` și `75%` context, 5 din 6 completări continuă coerent panta cifrei `7`, beneficiind de antrenarea end-to-end pe predicția recurentă a pixelilor.
- **SMT → DMT:** deși superior la Test Loss pe un singur pas (*teacher forcing*), în generare liberă pe sute de pași prezintă încă **drift rezidual** (alunecare în blocuri albe la `25%` context fără pixeli activi, respectiv întrerupere prematură în negru la `50%–75%`). Aceasta confirmă că un buget mic pe T4 (2.000 SMT + 150 DMT față de 150.000 iterații pe H200 în lucrare) optimizează predicția locală, dar necesită un fine-tuning mai lung pentru stabilizarea generării libere pe orizont lung.

---

## Rulare Rapidă (Google Colab)

```bash
git clone https://github.com/Davidhater55/smt-reproduction.git
cd smt-reproduction
pip install tyro einops einop x_transformers xarray datasets

# Generare set de date MNIST (1D uint8)
cd src
python my_datasets/mnist.py
```

Pentru reproducerea graficelor de evaluare și a completărilor MNIST pe baza checkpoint-urilor salvate, rulați notebook-ul `notebooks/05_evaluare_comparatie.ipynb` (funcționează atât pe GPU T4, cât și pe CPU).
