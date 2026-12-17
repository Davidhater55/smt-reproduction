## Metode de evaluare și comparație a modelelor

Ca să vedem dacă metoda din paper (**SMT + DMT**) chiar își face treaba și cum stă față de un RNN antrenat clasic (cu BPTT) sau față de Transformer-ul *Teacher*, vom evalua modelele folosind următoarele metode:

### 1. Cât de bine ghicește cifrele (Loss și Acuratețe)
Ne uităm pur și simplu la **Cross-Entropy Loss** și **Acuratețe** pe pozele din MNIST (cifrele 0–9). Ca să știm exact unde stăm, comparăm patru variante:
1. **Transformer (Teacher)** – reperul de sus, modelul după care ne ghidăm.
2. **RNN antrenat doar cu SMT (fără rollout)** – ca să vedem ce iese când învață tranzițiile strict în paralel.
3. **RNN după SMT + DMT** – ca să arătăm cât de mult repară acel finetuning scurt cu rollout erorile care se adună.
4. **RNN antrenat clasic cu BPTT** – varianta standard, drept *baseline*.

### 2. Stabilitatea pe secvențe lungi (Error Drift / Rollout Error)
* **Cum funcționează:** Deoarece un RNN antrenat fără recurență (SMT) vede la antrenare doar stări „curate” de la Teacher, la inferență micile erori se pot aduna de la un pas la altul. Măsurăm eroarea (de ex. **MSE** sau **Cosine Similarity**) între starea internă a RNN-ului și starea optimă a Teacher-ului pe măsură ce crește lungimea secvenței ($t = 1, 2, \dots, T$).
* **Ce comparăm:** Verificăm cât de repede „derapează” modelul doar cu **SMT** față de varianta **SMT + DMT** pe secvențe mai lungi decât cele văzute la antrenare.

### 3. Eficiența computațională (Timp de antrenare & Viteză la inferență)
* **Metrici:** Timpul per epocă / *throughput* (tokeni pe secundă) atât la antrenare, cât și la inferență, plus memoria GPU consumată (VRAM).
* **Ce comparăm:**
  * **La antrenare:** Arătăm câștigul de viteză al pretraining-ului paralel (SMT) față de antrenarea secvențială (BPTT clasic).
  * **La inferență:** Arătăm că RNN-ul rămâne rapid și are consum **constant** de memorie pe măsură ce crește lungimea secvenței, spre deosebire de Transformer.
