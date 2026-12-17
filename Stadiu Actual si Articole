## Ce s-a mai făcut până acum (Related Work)

Ideea de bază pe care o urmărim în proiect (după lucrarea *Pretraining Recurrent Networks without Recurrence* de la MIT, 2026) vine ca o soluție la o problemă veche: RNN-urile sunt super rapide și eficiente la inferență, dar sunt un coșmar de antrenat din cauza BPTT-ului clasic, care merge pas cu pas și nu profită de GPU.

Mai jos sunt principalele direcții încercate până acum și câteva articole cheie:

### 1. S-a renunțat la neliniaritate ca să meargă paralel
Cea mai populară abordare din ultimii ani a fost să linearizeze recurența (adică să scoată funcțiile neliniare din actualizarea stării), astfel încât totul să se poată calcula în paralel cu *parallel scan*.
* **Mamba** (Gu & Dao, 2023 – `arXiv:2312.00752`): Arată că modelele SSM cu spații de stare selective pot rula liniar și se antrenează rapid, dar rămân limitate la recurențe liniare.
* **RWKV** (Peng et al., 2023 – `arXiv:2305.13048`): Combină antrenarea paralelă de tip Transformer cu inferența de tip RNN și a demonstrat că se poate scala și pe modele mari de limbaj.
* **xLSTM** (Beck et al., 2024 – `arXiv:2405.04517`): Readuce LSTM-ul în atenție cu memorii matriciale (mLSTM). Merge antrenat paralel, dar doar pentru că sacrifică o parte din neliniaritatea clasică.
* **LRU** (Orvieto et al., 2023 – `arXiv:2303.06349`): Explică destul de clar de ce RNN-urile clasice au probleme pe secvențe lungi și propune unități liniare ca alternativă.

**Problema:** Când tai neliniaritatea, modelul pierde din expresivitate și începe să scârțâie pe task-uri care chiar cer *state tracking* serios.

### 2. S-a păstrat neliniaritatea, dar prin metode numerice grele
* **Parallelizing Non-Linear Sequential Models over the Sequence Length** (Lim et al., 2023 – `arXiv:2309.12252`): Încearcă să antreneze RNN-uri neliniare în paralel folosind iterații numerice (de tip *fixed-point* / metoda Newton).

**Problema:** Funcționează în teorie, dar converge greu și mănâncă foarte multe resurse la antrenare.

### 3. Distilare dintr-un Transformer într-un model recurent
* **Transformers to SSMs** (Bick et al., 2024 – `arXiv:2408.10189`): Folosește un Transformer drept *Teacher* ca să antreneze un model recurent/SSM (*Student*).

**Problema:** De obicei, distilarea se face doar pe ieșiri (*logits*) sau pe hărți de atenție și tot ai nevoie de rollout/BPTT ca să iasă bine.

---

### Unde intră lucrarea noastră (SMT + DMT)
În loc să linearizeze RNN-ul sau să folosească iterații numerice lente, metoda din paper folosește un **Transformer (Teacher)** care generează direct stările interne de memorie optime. Așa, RNN-ul neliniar învață în paralel tranziția de la un pas la altul (**SMT**) fără BPTT clasic, iar la final i se face un finetuning scurt cu rollout (**DMT**) doar ca să nu o ia pe arătură la inferență.
