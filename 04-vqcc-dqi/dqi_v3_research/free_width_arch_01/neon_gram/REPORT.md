<!-- SPDX-License-Identifier: Apache-2.0 -->
# Raport `neon_gram`: Harta de payload 35-dimensională Horner-Bezoutian și obstrucții structurale

## 1. Rezumat executiv

Am investigat înlocuirea hărții de payload 35-dimensionale $J$ din `../chair/chart.py` ($31\,584\text{ T}$, $Q=840$, $0\text{ HMR}$) și fuzionarea ei cu baza de continuante $U$ a problemei de urmă $H(F)w=\mu$, $F(t)=L'(t)/L(t)=A(t^2)/(B(t^2)+tA(t^2))$ peste $\mathrm{GF}(4096)$, prin patru mecanisme algebrice distincte:

1. **Rezultat pozitiv verificat la nivel de porți — Harta Horner-Bezoutian $\widetilde{J}=J(1\oplus E\oplus E)$**:
   - Elimină complet seria $h=B/A$ (`series_in` și `series_out`, $9\,912\text{ T}$), păstrând $D=(A,B)$ strict read-only.
   - Cost verificat pe porți exacte (`TestSim`, ambele direcții, $102\,400$ cazuri ponderate + $14$ martori istorici, $0$ erori): **$26\,544\text{ T}$**, **$Q=840$** ($0$ ancile), **$0\text{ HMR}$**.
   - **Economie verificată pe hartă: $5\,040\text{ T}$** ($31\,584 \to 26\,544\text{ T}$), cu $0$ excepții de salt pe toate cele $102\,414$ cazuri.
   - Decuplează $H(F)$ în $1\oplus \begin{pmatrix}0 & B_{17}\\ B_{17} & 0\end{pmatrix}$ cu $B_{17}=J_{\text{flip}}\,\mathrm{Bez}(A,B)\,J_{\text{flip}}$, oferind exact interfața de intrare/ieșire pentru rezolvitorul Bezout `../chair/euclid17.py` (tarif separat $82\,824\text{ T}$). Total proiectat în tariful scalar separat: **$109\,368\text{ T}$** față de $125\,160\text{ T}$ (`chart.py` + `price.py`), o reducere proiectată de **$15\,792\text{ T}$** (însă cu scor proiectat $322{,}56\text{ B} > 300\text{ B}$ la $Q=889$ și rezolvitor intermediar neconstruit).
2. **Trei obstrucții concrete și cuantificate (rezultate negative delimitate)**:
   - **Baza directă de polinoame ortogonale (continuante 35-dim) $W=J(1\oplus U\oplus U)$**: distruge structura Toeplitz a lui $J$ și dublează polinoamele continuante ($P_k$ și $\widetilde{R}_k$); costul de bază crește de la $95\,256\text{ T}$ la **$128\,016\text{ T}$** ($+32\,760\text{ T}$ penalizare).
   - **Nucleul Christoffel-Darboux / Bezoutian $H(F)^{-1}=B(L,M)$ în baza Cauchy cu puncte disjuncte**: reduce aplicarea întregului operator $H(F)^{-1}$ dat $(L,M)$ la exact **$140$ înmulțiri ($5\,880\text{ T}$)** fără nicio ramificare pe toate cele $102\,414$ cazuri ($0$ erori), dar impune **obstrucție severă de lățime și reversibilitate**: coexistarea $(L,M,\mu,w)$ cere minimum $139$ cuvinte = **$1\,668$ qubiți** ($+828$ qubiți față de $840$, factor $Q^2/889^2=3{,}52\times$, scor $>773\text{ B}$ chiar la $0\text{ T}$ în mijloc), iar factorizarea diagonală eșuează deoarece $L(\xi_r)=0$ pe $24\,158$ cazuri și $L(\eta_i)=0$ pe $24\,005$ cazuri.
   - **Factorizarea wavelet ortogonală structurată $C_M$ ($M=2k+1$) și familia Padé cu bandă $J_{P_8}$**: deși out-of-place $C_{17}$ ($k=8$) ar economisi $25\,200\text{ T}$ ($342$ vs $492$ înmulțiri/jumătate), implementarea reversibilă in-place fără ancile explodează de la $96$ la $273$ înmulțiri ($519$ vs $492$, **$+4\,536\text{ T}$ mai slab**), cere $+17$ cuvinte ($+204$ qubiți) pentru coexistarea $(\widetilde{R}_8,\widetilde{R}_7)$ cu $(P_8,P_7,a_8,b_8)$, pierde raritatea de paritate pas-$2$ din caracteristică $2$ pentru orice $k\ge 1$, și ratează tăietura normală pe $17\text{--}33$ cazuri pentru fiecare $k\in\{1,\dots,16\}$ ($26$ cazuri la $k=8$, $409$ total, față de $0$ la $k=0$). Familia cu bandă $J_{P_8}$ scade costul de aplicare doar cu $8$ înmulțiri ($150$ vs $158$, $1\,344\text{ T}$ brut), mult sub costul de pregătire și stocare ($+17$ cuvinte, $26$ rateuri).

---

## 2. Harta verificată Horner-Bezoutian $\widetilde{J}$ (porți exacte)

Fie $L(t)=\sqrt{D}(t)=B(X)+tA(X)$ ($X=t^2$, $A$ monic de grad $17$) și $E=T_{\text{up}}(A^{\text{rev}})$ matricea Toeplitz superior-triunghiulară unitară a polinoamelor Horner $e_k(X)=[A(X)/X^{17-k}]_+$. Deoarece $[e_k(X)B(X)/A(X)]_+=[B(X)/X^{17-k}]_+=f_k(X)$, coloanele matricei $\widetilde{J}=J(1\oplus E\oplus E)$ sunt:
$$\tilde{\phi}_0=1, \qquad \tilde{\phi}_{2k}(t)=\left[\frac{L(t)}{t^{34-2k}}\right]_+, \qquad \tilde{\phi}_{2k+1}(t)=t\,\tilde{\phi}_{2k}(t) \quad (0\le k\le 16).$$
Identitățile verificate exact ($19$ matrice $35\times 35$ explicite incluzând toți cei $14$ martori istorici + cazuri cu salt `#360`, `#39023` + `k=35` `#99582`, și $102\,414$ cazuri pe flux complet):
$$\widetilde{J} = \begin{pmatrix}1 & 0 \\ 0 & T_{34}(L^{\text{rev}})\end{pmatrix}\begin{pmatrix}1 & \mathbf{c}^T \\ 0 & I_{34}\end{pmatrix}, \qquad \widetilde{J}^T H(F)\widetilde{J} = 1 \oplus \begin{pmatrix}0 & B_{17}\\ B_{17} & 0\end{pmatrix},$$
unde $L^{\text{rev}}=(L_{34},L_{33},\dots,L_2)$ ($33$ cuvinte deja prezente în $q[2..34]$), $\mathbf{c}^T=(b_{17},0,b_{16},0,\dots,b_1,0)$ ($17$ cuvinte în $q[2..34:2]$), iar $B_{17}=E^T H_{17}(h)E=J_{\text{flip}}\,\mathrm{Bez}(A,B)\,J_{\text{flip}}$.

### Costuri disjuncte, interfețe și registri (`receipt.json`)

- **Registri și suprapunere**: $70$ cuvinte live ($840$ qubiți): `q[0..34]` = $D[0..34]$ (strict read-only; $D_{35}=1$ implicit), `q[35..69]` = $\mu \leftrightarrow \tilde{r} \leftrightarrow \tilde{y} \leftrightarrow w$ (in-place). Suprapunere auxiliară: **$0$ qubiți**, **$0$ HMR**.
- **Interfața interioară exactă**: după `mu_to_bez` ($\widetilde{J}^T$), `rhs[0]` păstrează $\mu_0$ invariant, `rhs[1::2]` conține $p_1^{\text{rev}}$ (17 cuvinte) și `rhs[2::2]` conține $\tilde{p}_0^{\text{rev}}=(p_0+\mu_0 A)^{\text{rev}}$ (17 cuvinte) — exact intrarea rezolvitorului `euclid17.visit` (referință de cuvânt necreditată ca porți). După rezolvarea $B_{17}$, `rhs[1::2]` primește $f_0^{\text{rev}}$ și `rhs[2::2]` primește $f_1^{\text{rev}}$; `bez_to_scan` ($\widetilde{J}$) produce exact $w=\sqrt{K_{\text{raw}}}$ cu digest `monic_D_K_sha256 = 6ab14120529e0ef4a7568f9fbf2299f90385a4297ee078345277e72cbac9a5a3`.
- **Defalcare porți exacte**:

| Sub-etapă (porți verificate `TestSim`) | Înmulțiri $\mathrm{GF}(4096)$ | Cost T |
|---|---:|---:|
| `mu_to_bez`: `tri(34)` ($141$) + rank-1 $\mathbf{c}$ ($17$) | $158$ | $6\,636$ |
| `bez_to_scan`: rank-1 $\mathbf{c}^T$ ($17$) + `tri(34)` ($141$) | $158$ | $6\,636$ |
| **Total direct (forward)** | **$316$** | **$13\,272$** |
| `from_scan`: `tri(34)^-1` ($141$) + rank-1 $\mathbf{c}^T$ ($17$) | $158$ | $6\,636$ |
| `bez_to_mu`: rank-1 $\mathbf{c}$ ($17$) + `tri(34)^-T` ($141$) | $158$ | $6\,636$ |
| **Total retur (return)** | **$316$** | **$13\,272$** |
| **TOTAL HARTA $\widetilde{J}$ (ambele sensuri)** | **$632$** | **$26\,544$** |
| Comparativ `../chair/chart.py` ($J$ + `series_in/out`) | $752$ | $31\,584$ |
| **Economie verificată pe porți exacte** | **$-120$** | **$-5\,040$** |

---

## 3. Comparație completă a celor 4 familii de hărți 35-dimensionale

| Variantă 35-dim | Statut | Cost hartă / bază (ambele sensuri) | Total proiectat (tarif separat) | $Q$ minim | Obstrucție / Limitare |
|---|---|---:|---:|---:|---|
| Referință `chart.py` ($J$) + `price.py` ($H_{17}$) | Hartă verificată; mijloc tarif | $31\,584\text{ T}$ (hartă); $95\,256\text{ T}$ ($J+U$) | $125\,160\text{ T}$ ($337{,}43\text{ B}$ @ $Q889$) | $840$ (hartă) | Necesită `series_in/out` ($h$) și continuante $U$ ($153$ cuvinte). |
| **Horner-Bezoutian $\widetilde{J}$ + `euclid17` ($B_{17}$)** | **Hartă verificată**; mijloc tarif | **$26\,544\text{ T}$** ($-5\,040\text{ T}$ verificat) | **$109\,368\text{ T}$** ($-15\,792\text{ T}$; $322{,}56\text{ B}$ @ $Q889$) | **$840$** (hartă) | Mijlocul $B_{17}$ neconstruit; necesită $<58\,859\text{ T}$ în mijloc la $Q889$ pt $<300\text{ B}$. |
| Continuante directe $W=J(1\oplus U\oplus U)$ | Verificat algebric (negativ) | $128\,016\text{ T}$ ($+32\,760\text{ T}$ vs $J+U$) | $>157\text{k T}$ | $>840$ | Distruge Toeplitz-ul lui $J$; dublează continuantele ($P_k,\widetilde{R}_k$). |
| Christoffel-Darboux Cauchy $B(L,M)$ | Verificat $102\,414$ cazuri (obstrucție) | $5\,880\text{ T}$ / sens out-of-place (dat $L,M$) | $773{,}06\text{ B}$ chiar la $0\text{ T}$ mijloc | **$1\,668$** ($+828$) | Non-triunghiular; cere $(L,M,\mu,w)$ simultan; $L(\xi)=0$ pe $24\,158$ cazuri. |
| Wavelet ortogonal $C_{17}$ ($k=8$) | Verificat algebric + recensământ tăieturi (obstrucție) | Out-of-place: $-25\,200\text{ T}$; **in-place: $+4\,536\text{ T}$** | Mai slab in-place | $+204$ ($17$ cuv. $\widetilde{R}$) | Pierde pas-$2$ pentru $k\ge 1$; blowup in-place $96\to 273$; $26$ rateuri la $k=8$. |
| Bandă Padé $J_{P_8}$ ($k=8$) | Verificat algebric (obstrucție) | $25\,200\text{ T}$ brut ($-1\,344\text{ T}$ vs $\widetilde{J}$, fără setup) | Mai slab cu setup | $+204$ ($17$ cuv.) | Cere semi-Euclid + stocare $(P_8,\widetilde{R}_8)$ + $26$ rateuri tăietură. |

## 4. Limitări explicite și concluzie

- **Verificat**: circuitul reversibil exact de porți pentru $\widetilde{J}$ ($\widetilde{J}^T, \widetilde{J}, \widetilde{J}^{-1}, \widetilde{J}^{-T}$) la $26\,544\text{ T}$, $Q=840$, $0\text{ HMR}$, pe toate cele $102\,400$ cazuri ponderate și $14$ martori istorici, cu reluare deterministă (`--replay`) a `receipt.json` (vârf RSS $150{,}8\text{ MB} < 400\text{ MB}$).
- **Neverificat / lipsă pentru `<300 B`**: rezolvitorul reversibil complet de mijloc $B_{17}$ (inversiuni, corecția $q_1$, manipularea coerentă a celor $409$ cazuri de salt, HMR, integrarea cu frontul $S\to D$). Chiar în tariful optimist `euclid17` ($82\,824\text{ T}$), totalul $S\to(D,K)$ cu $\widetilde{J}$ la $Q=889$ dă $322{,}56\text{ B} > 300\text{ B}$; o eventuală intrare sub $300\text{ B}$ prin ruta $D,K$ cere un rezolvitor intermediar $<58\,859\text{ T}$ (la $Q=889$) sau reducerea masivă a frontului $S\to D$. De aceea `build = false` și `net_saving = null`.
