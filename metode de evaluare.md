## Metode de evaluare și comparație a modelelor

Ca să vedem dacă metoda din paper (**SMT + DMT**) chiar își face treaba și cum stă față de un RNN antrenat clasic (cu BPTT) sau față de Transformer-ul *Teacher*, vom evalua modelele folosind următoarele metode:

### 1. Evaluarea performanței pe task (Loss & Acuratețe / Perplexity)
* **Metrici:** *Cross-Entropy Loss*, *Perplexity* (pentru modelare de limbaj / secvențe) și *Acuratețea* (pentru task-uri de tip *state tracking* sau clasificare de secvențe).
* **Ce comparăm:** Comparăm scorul obținut de:
  1. **Transformer (Teacher)** – limita superioară (modelul de referință).
  2. **RNN antrenat cu SMT (fără rollout)** – ca să vedem cât de bine învață tranziția pas-cu-pas în paralel.
  3. **RNN după SMT + DMT** – ca să arătăm cât de mult ajută finetuning-ul scurt cu rollout la eliminarea erorilor cumulative.
  4. **RNN antrenat clasic cu BPTT** – ca *baseline* direct.

### 2. Stabilitatea pe secvențe lungi (Error Drift / Rollout Error)
* **Cum funcționează:** Deoarece un RNN antrenat fără recurență (SMT) vede la antrenare doar stări „curate” de la Teacher, la inferență micile erori se pot aduna de la un pas la altul. Măsurăm eroarea (de ex. **MSE** sau **Cosine Similarity**) între starea internă a RNN-ului și starea optimă a Teacher-ului pe măsură ce crește lungimea secvenței ($t = 1, 2, \dots, T$).
* **Ce comparăm:** Verificăm cât de repede „derapează” modelul doar cu **SMT** față de varianta **SMT + DMT** pe secvențe mai lungi decât cele văzute la antrenare.

### 3. Eficiența computațională (Timp de antrenare & Viteză la inferență)
* **Metrici:** Timpul per epocă / *throughput* (tokeni pe secundă) atât la antrenare, cât și la inferență, plus memoria GPU consumată (VRAM).
* **Ce comparăm:**
  * **La antrenare:** Arătăm câștigul de viteză al pretraining-ului paralel (SMT) față de antrenarea secvențială (BPTT clasic).
  * **La inferență:** Arătăm că RNN-ul rămâne rapid și are consum **constant** de memorie pe măsură ce crește lungimea secvenței, spre deosebire de Transformer.
