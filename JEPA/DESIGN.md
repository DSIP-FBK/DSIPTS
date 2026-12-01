# JEPA-AC: forecaster JEPA condizionato dalle covariate (azioni) — design

Nuovo modello dsipts `JEPA` (file `dsipts/src/dsipts/models/JEPA.py`). Applicazione di riferimento: AI-grids
(global forecasting, LianderPower, 15 min, target `load`, 4 variabili meteo past + future, calendario opzionale,
nessuna variabile statica, `global_forecaster=True`). AI-grids NON va modificato in questa fase.

## Come dsipts passa i dati (verificato nel codice)

- Batch: `x_num_past (B,L,Cp)`, `x_cat_past (B,L,Kp)`, `x_num_future (B,H,Cf)`, `x_cat_future (B,H,Kf)`, `y (B,H,Ct)`,
  `idx_target` (posizione dei target tra le past). `idx_target_future` compare SOLO se un target è anche future
  (`silly_model`) → per noi è leakage, assert.
- Il modello riceve solo i conteggi (`past_channels`, `future_channels`, `embs_past`, `embs_fut`), mai i nomi.
  L'ordine delle colonne è `ts.past_variables` (ordinate da `load_signal`) e `ts.future_variables`, salvato con il
  TimeSeries → identico in training e inferenza.
- Per sapere quale colonna future corrisponde a quale colonna past si usa il meccanismo di Timestral:
  `train.py` costruisce dai NOMI `future_num_in_past = [ts.past_variables.index(v) or -1 ...]` e
  `future_cat_in_past`. Faremo lo stesso (`conf.model.type in ['timestral','grouped_transformer','jepa']`).
- `shift>0` sfasa `x_num_future` rispetto a `y` → assert `x_num_future.shape[1]==future_steps` e shift 0.

## Architettura (patch di lunghezza P; L e H multipli di P, altrimenti padding a sinistra del passato)

Divisione delle variabili, fatta con le mappe sopra:
- **osservazione** o_k: target (+ covariate note, valori della patch k) → ciò che definisce lo stato;
- **azione** a_k: covariate note nel futuro (num + cat) della patch k;
- **contesto** c: covariate solo-passate (nessuna in AI-grids, ma dsipts le supporta).

1. **State encoder E (causale sulle patch)**: token_k = Emb_obs(o_k) + Emb_act(a_k) + pos_k → transformer con
   maschera causale → s_k = stato dopo aver visto le patch ≤ k.
   - online: sul passato → z_0 = s_ultimo (eventualmente gli ultimi m token).
   - target (EMA di E, stop-grad, solo in training): su [passato ∪ futuro] → z_h = s_h per h = 1..H/P.
2. **Predittore F (causale, one-shot)**: sequenza [z_0 (+ token di contesto c), a_1, …, a_{H/P}] con maschera
   causale → ẑ_h dipende solo da z_0, c, a_≤h. Opzione `rollout='recurrent'`: ẑ_h = f(ẑ_{h-1}, a_h).
3. **Decoder D**: ẑ_h → ŷ della patch h (P passi × target × quantili; usa la head standard di dsipts → l1, mse,
   quantili funzionano come negli altri modelli).
4. **Normalizzazione per istanza** (RevIN, opzionale, default on per AI-grids): media/std calcolate SOLO sulla
   finestra passata, applicate anche al futuro (per il target encoder) e invertite sull'uscita.

Loss (training): `compute_loss(ŷ, y)` (standard dsipts) + `λ_jepa · ||ẑ − sg(z)||` (L1 o smooth-L1, per patch)
+ opzionale `λ_var · VICReg/SIGReg(z)` contro il collasso. Validazione / early stopping: SOLO la loss su y
(nessun termine latente, nessun uso di y nel forward).

## Leakage: regole e test automatici

1. Il forward (quello usato in validazione e inferenza) non legge mai `batch['y']`; il target encoder gira solo in
   `_compute_step_loss` in modalità training. **Test**: perturbare `y` → predizioni identiche.
2. Causalità: perturbare `x_num_future` / `x_cat_future` dalla patch k in poi → uscite delle patch < k identiche.
   Il target encoder è causale, quindi z_h non contiene y delle patch > h.
3. RevIN: statistiche dal solo passato. **Test**: perturbare y futuro non cambia le statistiche.
4. Assert: niente `idx_target_future`, niente shift, lunghezza del futuro = H.
5. EMA aggiornata solo nei passi di training (mai in validazione).
6. Fuori dal modello (da ricordare nei risultati): in AI-grids si allena sul meteo misurato e si testa sulle previsioni
   meteo emesse → il predittore guidato dalle azioni potrebbe fidarsi troppo delle covariate. Possibile rimedio
   futuro: rumore sulle azioni in training.

## Prime prove (sul cluster, mai sul portatile)

- Toy sintetico con stato nascosto guidato da covariate (verifica che il latente impari la dinamica).
- AI-grids: P = 16 (4 h), L = 2976 (186 patch), H = 96 / 288; confronto con GroupedTransformer, Timestral,
  Chronos-2 e con l'ablazione "stesso backbone senza loss JEPA" (λ_jepa = 0).
