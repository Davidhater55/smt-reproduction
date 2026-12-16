# smt-reproduction

Reproducere pentru paper-ul *Pretraining Recurrent Networks without Recurrence* (Akarsh Kumar & Phillip Isola, MIT, 2026 - [arXiv:2606.06479](https://arxiv.org/abs/2606.06479)).

Ideea de bază e să antrenăm un RNN neliniar fără BPTT clasic: un Transformer (Teacher) scoate stările de memorie optime din trecut, iar RNN-ul învață în paralel tranziția de la un pas la următorul (SMT), urmat de un finetuning scurt cu rollout (DMT) ca să nu deriveze la inferență.

## Echipa
- Georgescu David (`<email>`)
- `<Coleg 2>` (`<email>`)
- `<Coleg 3>` (`<email>`)
- `<Coleg 4>` (`<email>`)

## Ce e în repo
Codul de pornire din `src/` (`model.py`, `train_smt.py`, `train_dmt.py`, `experiment_utils.py`, `util.py`, `main.ipynb`, `my_datasets/`) e preluat din repo-ul oficial al autorilor (`akarshkumar0101/smt`, licență Apache-2.0).

Pe lângă codul lor, adăugăm noi:
- `src/train_bptt.py` - baseline clasic cu BPTT pe aceeași arhitectură RNN din `model.py` (lipsește din repo-ul oficial)
- `src/eval.py` - evaluare comparativă, măsurare de drift și generări
- `notebooks/` - notebook-uri de EDA și rulare pe Colab
- `results/figures/` - graficele scoase din EDA și antrenări
- `docs/` - raport și prezentare

## Articole conexe
1. **Kumar & Isola (2026)**, *Pretraining Recurrent Networks without Recurrence* (`arXiv:2606.06479`) - lucrarea pe care o reproducem (SMT + DMT).
2. **Bengio, Simard & Frasconi (1994)**, *Learning Long-Term Dependencies with Gradient Descent is Difficult* - arată de ce BPTT se blochează pe secvențe lungi din cauza vanishing/exploding gradients.
3. **Littman & Sutton (2001)**, *Predictive Representations of State* - conceptul de stare predictivă, adică păstrarea din trecut doar a informației utile ca să prezici viitorul.
4. **Ross, Gordon & Bagnell (2011)**, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* - algoritmul DAgger, de unde vine ideea DMT-ului ca să corecteze erorile acumulate la rollout.
5. **Orvieto et al. (2023)**, *Resurrecting Recurrent Neural Networks for Long Sequences* (`arXiv:2303.06349`) - paralelizarea RNN-urilor prin recurență liniară (LRU); SMT încearcă să obțină paralelism păstrând recurența neliniară.
6. **NextLat (2025/2026)**, *Next-Latent Prediction Transformers Learn Compact World Models* (`arXiv:2511.05963`) - o abordare apropiată care antrenează tranziții direct în spațiul latent.

## Date și EDA

Lucrăm cu datele din repo-ul oficial:

**MNIST (pixel cu pixel)**
- Datele clasice LeCun et al. (1998), colectate inițial de NIST (cifre scrise de mână de angajați ai US Census Bureau și elevi de liceu), redimensionate la 28x28 grayscale.
- Scriptul `mnist.py` lipește toate imaginile într-un singur vector 1D `uint8` (valori 0-255), fără tokeni de separare între cifre.
- Dimensiune: `47,040,000` tokeni în train (45 MB, 60k imagini) și `7,840,000` în test (7.5 MB, 10k imagini).
- Din EDA: 80.88% din pixeli sunt 0 (fundal negru) și doar 19.12% sunt >0, cu un vârf mare aproape de 255. Pentru că batch-urile se taie din poziții aleatorii în vectorul 1D, ferestrele eșantionate prind de multe ori bucăți din două cifre consecutive.

**TinyStories**
- Eldan & Li (Microsoft Research, 2023 - `arXiv:2305.07759`), povești scurte în engleză generate cu GPT-3.5/GPT-4 pe un vocabular simplu, făcute special pentru antrenat modele mici de limbaj.
- Se descarcă din Hugging Face prin `tinystories.py` și se lucrează byte-level (`vocab_size=256`).

**Task-uri sintetice (`my_datasets/synthetic.py`)**
- Conține `ParityDataset` și `StackDataset` generate procedural, utile pentru testat memoria pe termen lung.
- Nu merg direct cu `train_smt.py` pentru că dau perechi `(x, y)` și necesită o variantă modificată a forward-pass-ului SMT (care nu e publicată încă în repo-ul oficial).

## Modele comparate

Ca să putem rula pe GPU-urile pe care le avem (Colab T4 / resurse locale), scalăm modelul din paper la o variantă mai mică: `d_model=128`, `mem_size=1024`, `mem_tokens=8`, `depth=4` (~1.64M parametri pentru RNN). Pe aceeași arhitectură comparăm 4 variante:

1. **Teacher (Encoder-Decoder Transformer)** - referința superioară (1.65M parametri, același bottleneck de memorie).
2. **BPTT RNN** - același RNN antrenat clasic, secvențial prin timp.
3. **SMT-only RNN** - antrenat doar cu `train_smt.py` (ca să vedem cum se comportă fără corectarea drift-ului).
4. **SMT + DMT RNN** - varianta completă din paper (`train_smt.py` + finetuning cu `train_dmt.py`).

## Cum evaluăm și comparăm

- **Loss / Bits-per-Byte (BPB)** pe setul de test pentru MNIST și TinyStories (și acuratețe în funcție de lungimea secvenței dacă includem task-urile sintetice).
- **Drift la rollout**: diferența dintre eroarea pe un singur pas (cu memoria de la Teacher) și eroarea acumulată când RNN-ul rulează singur mai mulți pași (SMT vs. SMT+DMT).
- **Viteză și resurse**: iterații/secundă, VRAM folosit și comparație la timp egal de antrenare pe același GPU.
- **Verificare calitativă**: generări autoregresive de cifre MNIST și continuări de text pe TinyStories, puse una lângă alta pentru cele 4 modele.

## Primele teste pe Tesla T4 (15 GB)

Am făcut un test scurt pe MNIST cu varianta mică (1.64M parametri RNN) ca să vedem dacă merge pipeline-ul și cât durează pe un T4:

| Rulaj | Parametri antrenați | Batch | Iterații | Timp | Viteză | Loss final |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SMT | 3,289,600 (RNN + Teacher) | 16 | 500 | 1m 10s | 7.13 it/s | 0.6914 |
| DMT (`Td=256`) | 1,644,288 (doar RNN) | 8 | 100 | 18m 40s | 11.21 s/it | 7.2498 |

Două observații rapide din testul ăsta:
- Loss-ul de la DMT nu se compară direct cu cel de la SMT pentru că se schimbă ponderile din funcția de cost (`coef_dyn` urcă de la 0.1 la 10.0, `coef_unif` de la 0.001 la 0.01, plus termenul de readout).
- Diferența de viteză se simte imediat: chiar și cu Teacher-ul înghețat și batch-ul înjumătățit, unroll-ul recurent pe 256 de pași din DMT a fost de ~80x mai lent pe iterație decât SMT.
