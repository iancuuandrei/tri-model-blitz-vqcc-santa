<!-- SPDX-License-Identifier: Apache-2.0 -->
# `neon_delta` — Factorizarea în două forfecări a actualizării de grad doi (`jump2.py`)

**Verdict (pe scurt):** **NEGATIV** pentru reducerea bugetului de porți $T$ față de două trepte $E$ ordinare (`max_hmr`: $84m+1192$ T/sens), dar **POZITIV** structural și constructiv: demonstrăm o **teoremă algebrică de imposibilitate (no-go)** pentru orice factorizare fără ramificare în două forfecări pe întreg domeniul $\Delta \neq 0$, demonstrăm **unicitatea gauge-ului fără scară înaltă** (care coincide exact cu gauge-ul canonic `ag`) și construim + verificăm **circuitul cuantic complet reversibil de 889 qubiți** (`tau_pair`) care absoarbe simultan ramura ordinară $(1,1)$ și toate salturile $h=2$ ($e_0=0, \Delta\neq 0$) la lățimea exactă $Q=889$ și costul exact **$96m+2786$ T/sens** ($+12m$ T liniar minim inevitabil $+1594$ T constant față de `max_hmr`).

Reproducere deterministă (CPU, 1 fir): `python -I -B ..\guard.py check.py` din directorul `neon_delta`.

---

## 1. Rezultate algebrice VERIFICATE (Obstrucția și Unicitatea Gauge-ului)

Actualizarea din `jump2.py` la gradul atins $m$ (cu $a_0 = A_0 \neq 0$, $\Gamma = AE/(1+z^2BE)\bmod z^4$, $\Delta = \Gamma_1^2 + \Gamma_0\Gamma_2 \neq 0$) are forma matricială:
$$\begin{pmatrix} D \\ Q \end{pmatrix} = M(z)\begin{pmatrix} A \\ B \end{pmatrix}, \qquad M(z) = \begin{pmatrix} H(z) & z^2 L(z) \\ g(z) & z^2 e_0^2 \end{pmatrix}, \qquad e_0^2 H(z) + L(z)g(z) = z^2, \qquad \det M(z) = z^4.$$

### Teorema 1 (Imposibilitatea factorizării fără ramificare în două forfecări pe $\Delta\neq 0$)
Pentru **orice** gauge scalar de ieșire nenul $(\sigma_1 D, \sigma_2 Q)$ (chiar fără restricția $\sigma_1\sigma_2=1$) și **orice** rețele liniare statice (independente de date, rotații $2\times 2$, permutări, deplasări în $z$, ordine LU/UL sau inversate) $U_0(z), U_1(z), U_2(z) \in M_2(\mathbb{F}_{4096}[z])$, **nu există** nicio factorizare în două forfecări elementare
$$M_{\sigma_1,\sigma_2}(z) = U_2(z)\begin{pmatrix} 1 & P_2(z) \\ 0 & 1 \end{pmatrix} U_1(z)\begin{pmatrix} 1 & 0 \\ P_1(z) & 1 \end{pmatrix} U_0(z)$$
validă pe întregul domeniu nesingular $\Delta \neq 0$ (incluzând $e_0 = 0$ și $e_0 \neq 0$).

**Schita demonstrației și martori negativi reproductibili (`receipt.json: algebraic_theorem_witnesses`):**
- Într-un produs de două forfecări, intrarea $(2,2)$ a lui $W(z) = U_2^{-1} M_{\sigma_1,\sigma_2} U_0^{-1} = r^T(z) M_{\sigma_1,\sigma_2}(z) c(z)$ trebuie să fie un polinom fix $u(z)$, independent de $(A, B, E)$.
- Toate cele 4 ordine directe eșuează:
  1. **LU ($B\to Q'$, apoi $A\to D'$)**: intrarea $(2,2) = z^2\sigma_2 e_0^2$ se anulează identic la $e_0=0, \Delta\neq 0$. Martor: $A=(1,0), B=(1), E=(0,1,0,0) \Rightarrow \Delta=1, e_0^2=0, L=z, g=z$.
  2. **LU-inversat, UL, UL-inversat**: generic $\deg H=2$, $\deg L=1$, $\deg g=1$ și niciuna dintre $H, L, g$ nu este monom și nu divide intrarea pereche. Martor: $A=(1,0), B=(0), E=(1,1,0,2) \Rightarrow \Delta=1, H=(1,2,2), L=(1,3), g=(1,1)$.
- Pentru rotații statice generale $r^T M_{\sigma_1,\sigma_2} c$:
  - Pe felia $e_0=0$, $A=(1,0), B=(0), E=(0,1,0,\gamma_3)$ ($\Delta=1$ pentru toate cele $4096$ valori $\gamma_3\in\mathbb{F}_{4096}$), $H = 1 + \gamma_3 z^2, L=z, g=z, e_0^2=0$, forțând $r_1=0$ sau $c_1=0$ (sau $z^3 c_2 = (1+\lambda z^2)c_1$).
  - Pe felia $e_0=1$, $A=(1,0), B=(0), E=(1,0,1,\gamma_3)$ ($\Delta=1$ pentru toate cele $4096$ valori $\gamma_3$), avem $l_0=1$ și $l_1=\gamma_3$ parcurge întreg corpul $\mathbb{F}_{4096}$: pentru orice combinație statică $(\alpha,\beta)$, există un $\gamma_3^*$ unde $\beta l_0 + \alpha l_1 = 0$ cu $\Delta=1$ (martori expliciți: $l_1=0$ la $\gamma_3=0$, $l_0=l_1=1$ la $\gamma_3=1$).

### Teorema 2 (Unicitatea gauge-ului fără scară înaltă și pre-forfecarea $\tau$ minimă)
Pentru a păstra ambele forfecări cu coeficient **unitar $1\cdot z^2$** pe registrul țintă (fără multiplicarea scalară separată a vectorului de lungime $m$, care ar costa $\ge 42m$ T și s-ar anula la $e_0=0$), singura punte de cost minim este o **pre-forfecare controlată pe 1 bit** $\tau = C\cdot[e_0=0]$:
$$\tilde{A}(z) = A(z) + \tau z B(z) \qquad (\text{cost: } 12m\text{ CCX} = 12m\text{ T}).$$
Atunci $\tilde{M}(z) = M(z)\begin{pmatrix} 1 & \tau z \\ 0 & 1 \end{pmatrix}$ are intrarea $(2,2)$ egală cu $\omega z^2$, unde $\omega = e_0^2 + \tau (e_1/a_0) \neq 0$ pe întreg $\Delta \neq 0$. Eliminarea scării $\omega$ de pe $B$ determină **unic** gauge-ul de ieșire $(\tilde{D}, \tilde{Q}) = (\omega D_{\text{jump2}}, \omega^{-1} Q_{\text{jump2}})$, care coincide **identic cu gauge-ul canonic `ag`** pe ambele ramuri ($(1,1)$ și $h=2$)! Factorizarea exactă este:
1. **Pre-forfecare ($12m$ T):** $\tilde{A} = A + \tau z B$.
2. **Forfecarea 1 (grad 1, $42m+210$ T):** $\tilde{Q} = F_1(z)\tilde{A} + z^2 B$, unde $F_1 = e_0^{-2}g$ ($\tau=0$) și $F_1 = z$ ($\tau=1$) — executată **identic** de rutina nemodificată `max_hmr.high()`.
3. **Forfecarea 2 (grad 2, involuție):** $\tilde{D} = z^2\tilde{A} + (k_{-1}z^{-1} + k_0 + k_1 z)\tilde{Q}$, unde $k_{-1}\tilde{Q}_0 \equiv 0$ identic (deci produsul are grad $\le m+2$ și cere doar $m+3$ puncte Vandermonde: **$42(m+3)$ T**).
4. **Reversibilitate completă fără istoric:** la ieșire, $\tau = C\cdot[\tilde{Q}_0 = 0]$ exact pe ambele ramuri, iar selectorul de retur rămâne $A_0(\tilde{D}, \tilde{Q}) \neq 0$.

**Consecință critică asupra avantajului `jump2.py`:** evitarea împărțirii la $e_0$ în `jump2.py` se plătește prin împingerea factorului $e_0^2$ în fața lui $B$ ($Q = gA + z^2 e_0^2 B$). Eliminarea scării înalte de pe $B$ re-introduce inevitabil reciprocă $1/e_0$ pe ramura $e_0\neq 0$ (revenind la gauge-ul `ag` cu două reciproce pe pasul regulat) și adaugă inevitabil cel puțin $12m$ T pentru a transfera informația lui $B$ în $A$ pe ramura $e_0=0$ (deoarece $\partial \tilde{Q}/\partial B = 0$ la $e_0=0$, în timp ce $\partial \tilde{Q}/\partial B = z^2 I_m$ la $e_0\neq 0$).

---

## 2. Circuitul cuantic verificat la $Q=889$ (`tau_pair`) și comparația de buget

Circuitul `tau_pair` folosește exact același port ca `max_hmr/check.py` (852 qubiți de date + 1 bit de control `C` + pachet purtat de 12 biți $p=C/A_0 \to C/\tilde{D}_0$ pe pinii `853..864`, lățime de vârf **exact $Q = 889$**, 0 ancile murdare, 0 erori de valoare/fază). Pentru a rămâne strict la $Q\le 889$ cu 3 coeficienți simultani $(k_1, k_0, k_{-1})$ în Forfecarea 2, circuitul reutilizează firele de date `w` prin `hmr(w, release=False)`, permută temporar `C <-> tau` folosind `[L0!=0]==C_act` și `[v!=0]==C_act`, și folosește un test zero pe 10 ancile împrumutate (`zero_dirty`, 40 CCX, 0 ancile curate, verificat exhaustiv pe toate cele 4.096 valori).

### Verificări VERIFIED (`receipt.json`, `handoff.json`)
- **Lanț pe cuvinte (103.078 rânduri, toate 3 cohorte `historical`/`directed`/`weighted`):** toate amprentele terminale `pk` și toate statisticile `jump_*` coincid exact cu `free_width_arch_07/receipts/chain.json`.
- **Circuit de stres (`m=3` și `m=9`, 10.750 rânduri fiecare):** 4.095 salturi forțate $e_0=0, \Delta\neq 0$ ($e_1=1..4095$), 4.095 blocuri singulare forțate $\Delta=0, e_0\neq 0$, 2.048 cazuri regulate $(1,1)$, 512 ramuri genuin zero ($A_0=0$, $E=0$, rânduri complet zero, $C=0$) — 0 erori de valoare, 0 erori de fază, 0 ancile necurățate, $Q_{\max}=889$.
- **Toate cele 13 tăieturi impare $m=9,11,\dots,33$ pe toate cele 103.078 rânduri din bandă (`j.data6()`):**
  - **1.104.725** treceri active executate pe porți: **1.104.451** regulate $(1,1)$ + **274** salturi $h=2$ absorbite direct în porți (254 în cohorta ponderată + 20 în cea dirijată), plus **100.551** blocuri $\Delta=0$ și **134.738** tăieturi incomplete verificate ca identitate exactă.
  - **1.964.460.524** perechi semn-bandă HMR verificate (`19.058` măsurători HMR totale pe ambele sensuri), `failed_values = 0`, `failed_phases = 0`, `unclean_scratch = 0`, $Q_{\max} = 889$.
  - Amprentele `pk` terminale reconstruite după cele 13 treceri de porți coincid exact pe toate cele 3 cohorte.

### Comparație exactă de buget $T$ (13 tăieturi $m=9..33$, ambele sensuri)

| Schemă (port fix `p=C/A0 -> C/D0`, $Q_{\max}=889$) | Lege internă / sens | Intern (ambele sensuri) | $\Delta$ vs `max_hmr` | Acoperire salt $h=2$ în porți |
|---|---:|---:|---:|---|
| `max_hmr/check.py` (2 pași E ordinari) | $84m + 1192$ | **76.856 T** | $0$ | Nu (numai $(1,1)$) |
| `remask.py` (pași E + selectori + remask) | $84m + 1198$ (+273) | **84.110 T** (închis) | $+7.254$ T | Nu (fallback cuvinte) |
| **`neon_delta` `tau_pair` (2 forfecări + $\tau$)** | **$96m + 2786$** | **124.852 T** | **$+47.996$ T** | **Da (toate 274 salturi $h=2$)** |

**Descompunerea exactă a costului intern `tau_pair` pe sens ($96m + 2786$ T, identic dus și întors):**
- Pre-forfecare + $\tau$: $12m + 24$ T (dus) / inclusă în $12m+163$ (întors) $\Rightarrow$ **$+6.552$ T** pe ambele sensuri față de $84m$ din `max_hmr`.
- Forfecarea 1 (`max_hmr.high`): $42m + 210$ T (identic cu `max_hmr`).
- Primul cap + mijloc (`diagonal`, `carry`, `denominator`, `first_clear`): $169 + 288 + 223 = 680$ T (dus).
- Al doilea cap unificat (incluzând $e_3 \leftrightarrow \tilde{D}_2$ și eliberarea lui $v$): $408$ T.
- Forfecarea 2 (interpolare Vandermonde grad 2: $42m+126$ T + gestionare 3 coeficienți la $Q=889$ și `zero_dirty` $\times 2$): $42m + 1312$ T.
- Închidere/deschidere pachete ($t, v$): $152$ T.
- Diferența constantă față de `max_hmr`: $+1594$ T/sens $\times 26 = \mathbf{+41.444}$ T (total $+47.996$ T).

---

## 3. PROJECTED și costuri nerezolvate

- `build = false`, `net_saving = null`, `full_T = null`, `full_Q = null`, `new_score = null`.
- Economie locală izolată față de `max_hmr`: **$-47.996$ T** (creștere de cost, nu economisire; pragul pentru a sparge 300 B de la #76 certificat 306.231.705.417,759 la $Q=889$ cere economii $> 6.619,0653$ T).
- **Costuri nerezolvate (neincluse în `inside_T`):** selectorii coerenți `[A0!=0][Delta!=0]` și `[A0(D,Q)!=0]`, ramura de rezervă pentru $\Delta=0$ și tăieturile incomplete ($h\ge 3$ / opriri), proiecțiile și conversia reversibilă $B \leftrightarrow R$, alinierea gradului, prefixul $0\to 9$, terminalul, Chien și scorul complet integrat.

---

## 4. Concluzie și recomandare pentru decodor

Deși `jump2.py` elimină algebric împărțirea la $e_0$ la nivel de cuvinte, **nu poate fi factorizat în două forfecări fără scară înaltă la cost $\le 84m$ T**: obstrucția algebrică (Teorema 1) impune un transfer controlat pe 1 bit de cel puțin $+12m$ T/sens ($+6.552$ T global), eliminarea scării înalte re-impune unic gauge-ul canonic `ag` (cu două reciproce pe ramura regulată), iar unificarea forfecării de grad 2 la $Q=889$ adaugă $+41.444$ T cost constant — plătind $+47.996$ T pe 100% din ramuri pentru a absorbi doar $274 / 1.104.725$ ($\approx 0{,}025\%$) salturi $h=2$. Pentru reducerea scorului sub 300 B, perechea ordinară E (`84m+1192`) trebuie **păstrată** pe traseul regulat, iar unificarea `jump2` nu reprezintă o cale de economisire $T$ în interiorul pivotului.
