<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Splicing in-place din coeficientul central $C_{i,0}$ la 888 Q

**VERIFIED, pereche izolată pe porți la 888 Q.** Transformarea reversibilă in-place $(C_{0,0},\dots,C_{34,0}) \leftrightarrow (F^{(35)},G^{(35)})$ costă **34.566 T la dus și 43.746 T la retur, în total 78.312 T la 888 Q** ($\le 889$ Q), reducând cu **1.872 T** varianta de bază (`80.184 T`, `flip` + `R16/right.py` + `unflip`). Pe toate cele **102.944** de intrări fizice simple (`14` istorice, `530` dirijate fără salt, `102.400` ponderate) și **4.608** intrări sintetice (toate gradele $0\dots 35$), am verificat valoarea finală (amprentă identică octet cu octet cu [R16/right.json](../../free_width_arch_16/receipts/right.json)), proba de fază pe 852 Q, **1.064.764.800** perechi semn HMR–intrare (`1.019.145.600` fizice + `45.619.200` sintetice), zero erori și zero fire auxiliare murdare. Separat, pe toate cele **63** de salturi naturale $h=3$ (`57` dirijate + `6` holdout), splicing-ul blocului central $(0,C_{i,1},C_{i,2}) \leftrightarrow (F',G')$ trece la **888 Q** cu **28.728** perechi semn–intrare și economisește **255 T/salt**.

**VERIFIED pe cuvinte (103.732 intrări).** Identitatea centrală fără numărător $C_{i,k}=\sum_{j=0}^i F_j^2 Z_{i+k-2j}$ din [BRIEF](../BRIEF.md), relația de absorbție $\widetilde{C}_i(t)F'(t)\equiv F(t)\pmod{t^{e+1}}$ și returul complet până la cele 70 de momente brute au trecut pe toate cele `103.732` de cazuri (`14` istorice, `664` dirijate inclusiv cele `134` cu salturi $h\in\{3,5,7\}$, `102.400` ponderate, `648` sintetice cu toate salturile $h=1,3,\dots,35$ și `6` holdout), cu amprente și histograme identice cu [R13/odd.json](../../free_width_arch_13/receipts/odd.json).

**PROJECTED.** Nu revendicăm niciun scor global (`build=false`, `net_saving=null`, `new_score=null`). Calculul reversibil al lui $C_{i,k}$ din prefixul brut $S$ și polinoamele stocate $(F,G)$ este separat și aparține celuilalt fir Astra; nu îl credităm cu cost zero.

[Program](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json)

## 1. Absorbția lui $C_{i,0}$ în $F'\bmod t$ și separarea prefixului $S$

Fie $R_i(t)=(F^{(i)}S+A^{(i)})/t^i$. Din definiția [BRIEF](../BRIEF.md),
$$C_i(t)=\sum_{k\ge 0} C_{i,k}t^k = [t^{\ge i}](F^2S+FA)/t^i = F^{(i)}(t)\,R_i(t).$$
Pentru orice salt impar $e=\mathrm{ord}_t C_i(t)$ ($h=2e+1$), notând $\widetilde{C}_i(t)=C_i(t)/t^e$ și $\widetilde{R}_i(t)=R_i(t)/t^e$, actualizarea $F'=D F+t^{e+1}G$ cu $D\equiv \widetilde{C}_i^{-1}\pmod{t^{e+1}}$ satisface exact:
$$F'(t)\equiv \widetilde{C}_i(t)^{-1} F(t) \equiv \widetilde{R}_i(t)^{-1} \pmod{t^{e+1}}, \qquad \widetilde{C}_i(t)\,F'(t)\equiv F(t) \pmod{t^{e+1}}.$$
La $e=0$ rezultă $C_{i,0}=F_0^{(i)}R_{i,0}$ și $F'_0=F'\bmod t=C_{i,0}^{-1}F_0^{(i)}=R_{i,0}^{-1}$. Separarea față de datele brute este strictă: în $C_{i,0}=(F_0^{(i)})^2 S_i + \sum_{j=1}^i (F_j^{(i)})^2 Z_{i-2j}$, doar termenul $j=0$ citește un cuvânt brut proaspăt $S_i$, restul depinzând de prefixul $S_0,\dots,S_{i-1}$ deja suprascris de coeficienții stocați ai perechii $(F^{(i)},G^{(i)})$.

Analiza celor trei opțiuni de absorbție directă la un ceas simplu $m\ge 1$:
- **Dus standard (`flip` + `advance`)**: `192 + 42(m+2) = 42m + 276 T` (o singură inversă de 12 biți; $F'_0=d_m F_0$ rezultă din 2 evaluări în $\mathrm{GF}(4096)$ = `84 T`).
- **Absorbție explicită $F_0\cdot d_m$ la dus** (`evalmul(quo=True)` + `mul_digit`): `192 + 42m + 99 = 42m + 291 T`, mai scump cu **+15 T/ceas** deoarece produsul în $K$ (`99 T`) depășește două evaluări de bază (`84 T`).
- **Interfață redusă $E_m=C_{m,0}/F_0^{(m)}=R_{m,0}=(F_0^{(m+1)})^{-1}$**: impune împărțire la $F_0$ încă de la dus (**+243 T/ceas** pe splicing) și adaugă împărțire la $F_0$ pe partea lui $S$.

## 2. Rigiditatea scalării proiective și bariera de 888 Q vs. 900 Q

Pentru o scalare proiectivă arbitrară $(\widehat{F}^{(i)},\widehat{G}^{(i)})=(\sigma_i F^{(i)},\tau_i G^{(i)})$ cu $\sigma_i,\tau_i\in\mathbb{F}^\times$ (singura care păstrează palindromia conjugată și lățimea de $2i+1$ cuvinte), discrepanța se scalează pătratic $\widehat{C}_i=\sigma_i^2 C_i$, iar recurența devine
$$\widehat{F}^{(i+1)}=A_i(\overline{\widehat{C}_i}+\widehat{C}_i t)\widehat{F}^{(i)} + B_i t\,\widehat{G}^{(i)},\qquad \widehat{G}^{(i+1)}=\Gamma_i\widehat{F}^{(i)},$$
cu $\Delta_i=\sigma_i\tau_i$, $B_i/A_i=N(\widehat{C}_i)/\Delta_i$ și $\Delta_{i+1}=A_i\Gamma_i N(\widehat{C}_i)$. Am verificat numeric pe 256 de cazuri ponderate de grad 35 toate cele trei regimuri canonice:
1. **Fără împărțire la dus** ($A_i=\Gamma_i=1$, $B_i=N(\widehat{C}_i)/N(\widehat{C}_{i-1})$): $B_i\neq 1$ la toate cele 34 de ceasuri $i\ge 1$, impunând scalarea lui $\widehat{G}^{(i)}$ (**+49.980 T** dus+retur și anularea lui $\widehat{G}$ pe zerourile terminale).
2. **Normalizare de normă 1** ($N(\widehat{F}_0^{(i)})=1$, $\sigma_i=N(F_0^{(i)})^{-1/2}$ prin rădăcina pătrată liniară în caracteristica 2): elimină inversarea lui $F_0$ la retur, dar impune $B_i=\sqrt{N(C_i)N(C_{i-1})}\neq 1$ (**+49.980 T**).
3. **Scară globală constantă** ($\sigma_i=\tau_i=N(C_0)$ pentru $i\ge 1$, eliminând cei `420 T` ai ceasului 0): pătratul $\widehat{C}_i=N(C_0)^2 C_i$ cere înmulțire cu $N(C_0)^2$ la fiecare ceas $i\ge 2$ (**+1.386 T** $>$ `420 T`).

Prin urmare, $\sigma_i=\tau_i=1$ ($\Delta_i=1$) este **unicul punct fix fără scalare** al recurenței pătratice.

**Telescopare pe norme între ceasuri adiacente.** Cu $\pi_m=1/N(F_0^{(m)})$ (și $0^{-1}=0$), identitățile $\pi_{m+1}=\pi_m N(C_m)$ și $N(C_m)=N(F_0^{(m)})\pi_{m+1}$ sunt verificate exact pe toate cele `3.619.726` de ceasuri (inclusiv zerourile terminale). Păstrarea lui $\pi_{m+1}$ pe retur elimină a doua inversă de 12 biți (`549 -> 495 T/ceas`), dar necesită simultan 4 cuvinte auxiliare (`pi_prev`, `nc`, `pc`, `y` = 48 fire $\Rightarrow$ **900 Q** $> 889$ Q), crescând $Q^2T$ cu $+2{,}72\%$ ($\approx 8.160$ T echivalent față de `1.782 T` economisiți).

## 3. Reduceri constructive verificate pe porți la 888 Q

În bugetul exact de `37` fire auxiliare (`852 + 36 = 888 Q`), obținem trei reduceri constructive pe retur:
1. **Împărțire 24-bit pe lățimea disponibilă** (`make/clear` în locul lui `pt.narrow`): scade de la `372 T` la `327 T` (`-45 T/ceas`, **-1.530 T**).
2. **Împărțire cu turn parțial GF(64) fără `clear` (`scale_inv12_clean`)**: folosind $x^{-1}=\overline{x}/N_{12/6}(x)$ în $\mathrm{GF}(64)[\omega]$, păstrăm turnul de 6 biți viu (`852 + 12 + 18 + 6 = 888 Q`), scalăm jumătățile de 6 biți cu `inv6` și eliberăm întregul turn cu **0 T** (`36 + 72k` T față de `102 + 42k` T; economisește **36 T** la $k=1$ și **6 T** la $k=2$, ducând împărțirea la `321 T` pe cele 33 de ceasuri $m=2\dots 34$: **-198 T**).
3. **Partajarea normei la granița ceasurilor $1 \to 0$**: la $m=1$, $F_0^{(1)}=d_0$ este simultan divizorul lui $F_0^{(2)}$ și operandul inversat la $C_0$; păstrarea perechii $(N(d_0),1/N(d_0))$ peste `evalmul(len=1)` (`876 Q`) și eliberarea lui `e` economisesc un întreg `norm + make + clear` (**-144 T**).

| Variantă splicing 35 ceasuri, VERIFIED @ 888 Q | Dus T | Retur T | Total T | Economie T |
|---|---:|---:|---:|---:|
| Referință (`pt.narrow` + `unflip`) | 34.566 | 45.618 | 80.184 | — |
| Împărțire largă (`make/clear` + `unflip`) | 34.566 | 44.088 | 78.654 | 1.530 |
| **Optimizat (`scale_inv12_clean` + partajare $1\to 0$)** | **34.566** | **43.746** | **78.312** | **1.872** |

Pentru salturile impare izolate $h=3$ ($e=1$) din blocul central $(0,C_{i,1},C_{i,2})$, conversia liniară `chart(2,3)` (`0 T`), partajarea lui $p_0=1/N(F_0)$ pe ambele cifre în `close_step` (`-111 T` față de [R13/blocks.py](../../free_width_arch_13/chair/blocks.py)) și partajarea normei lui $d_0$ la recuperarea simultană a lui $C_{i,1}=d_0^{-1}$ și $C_{i,2}=d_1/d_0^2$ (`-144 T`) obțin `291 + 42(r+4)` T dus și `411 + 42r + 693` T retur ($r>0$), adică **-255 T/salt** la **888 Q**.

## 4. Proveniență și reproducere

Primitivele citite doar în mod read-only provin din `free_width_arch_01..16` (Apache-2.0): aritmetica și mapările `data6` din [R11/fold.py](../../free_width_arch_11/chair/fold.py), simulatorul `ExactGateSim` și `inv_into` din [R01/pivot.py](../../free_width_arch_01/chair/pivot.py), normele pe 6 biți din [R03/pivot_scale.py](../../free_width_arch_03/chair/pivot_scale.py), `rcpt/unrcpt` din [R04/astra_pivot](../../free_width_arch_04/astra_pivot/check.py), tensorul de 24 biți și `flip` din [R12/digit.py](../../free_width_arch_12/chair/digit.py) și [R13/head.py](../../free_width_arch_13/chair/head.py), iar sinteza în ordine directă și blocurile din [R13/blocks.py](../../free_width_arch_13/chair/blocks.py) și [R16/right.py](../../free_width_arch_16/chair/right.py). Demonstrația de rigiditate proiectivă, identitatea de absorbție, `scale_inv12_clean`, partajarea $1\to 0$ și splicing-ul $h=3$ sunt contribuții originale clean-room Apache-2.0. Reproducere deterministă din `neon_splice` cu prefixul CPU din sarcină și `python -I -B ..\guard.py check.py` (vârf măsurat `158,6 MB` RSS $< 400$ MB).
