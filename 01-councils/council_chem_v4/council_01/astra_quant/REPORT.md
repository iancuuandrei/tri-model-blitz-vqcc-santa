<!-- SPDX-License-Identifier: Apache-2.0 -->
# Pista A · De unde vine eroarea de cuantizare

**NO-GO pentru promisiunea de 8–10 mHa pe toată tabela. GO pentru un test la 10/127/43.** Pe #78, permutarea frunzelor reduce eroarea valului restrâns cu 52,5% și 52,3%. Pe #83, câștigul local devine pierdere la rotunjirea întregii tabele. Nu am obținut o nouă tabelă completă sub prag.

**CERTIFIED** se referă exclusiv la reperul #86 din mandat, 274.279.553,92 puncte (3/3). **VERIFIED** mai jos înseamnă reconstrucție numerică locală în baza simetrică izometrică, cu decodorul oficial și formulele lui pentru H₁, ori calcul explicit al tangentei indicate. Fără circuite și fără săruri. Erorile sunt în mHa.

## VERIFIED · Eroarea măsurată

e_c urmează corecției de gap, e₂ este reconstruit din cuvinte. Pentru reziduul inițial E și variația ΔM, q² = e₂² − e_c² = ‖ΔM‖² + 2⟨E,ΔM⟩. Ultima coloană este **PROJECTED** la e_c constant.

| caz | R/B/C | e_c | e₂ | q | q maxim la e₂=20 | e₂ la −30% q |
|---|---|---:|---:|---:|---:|---:|
| #78 D | 11/127/37 | 12,522 | 18,968 | 14,247 | 15,595 | 16,008 |
| #78 A | 11/127/42 | 11,276 | 17,304 | 13,126 | 16,518 | 14,546 |
| #83 B83 | 10/127/43 | 12,931 | 22,344 | 18,223 | 15,258 | 18,164 |
| #60 R10 | 10/127/41 | 12,594 | 21,044 | 16,859 | 15,537 | 17,259 |
| #78 B, probă scurtă | 10/127/47 | 11,906 | 21,956 | 18,447 | 16,070 | 17,564 |
| #78 C, probă scurtă | 9/127/53 | 13,189 | 24,381 | 20,506 | 15,035 | 19,493 |
| #60 B26 | 26/63/25 | 11,946 | 20,780 | 17,003 | 16,040 | 16,863 |
| #60 B28 | 28/63/24 | 11,845 | 19,009 | 14,867 | 16,115 | 15,768 |

**14,9 corespunde mai bine lui B28.** La B83, 22,394 este SHL320, 22,344 este varianta finală null2, cu e₁ = 16,858. La e_c fix ar ajunge o reducere de **16,27%** din q. Probele scurte B și C au e₁ provizoriu peste 106. Nicio proiecție de e₂ nu garantează e₁ sau λ.

### Unde se acumulează pierderea

Valorile brute provin din stările SHL. Intrarea urmează ajustării la arbore, deci diferă ușor de e_c.

| intrare SHL | e inițial | val 80 | 120 | 160 | 240 | 320 |
|---|---:|---:|---:|---:|---:|---:|
| D | 12,506 | 12,855 | 13,711 | 14,564 | 18,413 | 19,241 |
| A | 11,279 | 11,827 | 12,785 | 13,695 | 16,937 | 17,766 |
| B83 | 12,927 | 13,136 | 13,706 | 14,669 | 19,049 | 22,394 |

La 240 sunt blocate abia 10,67% din unghiuri, dar 96,8%, 96,3% și 90,8% din ΣH₂ inițial. La B83 rămân 9,2% din sensibilitate, iar ultimele 80 de valuri consumă 138,64 mHa² (41,46% din creșterea totală, față de 14,58% și 15,27% la D și A). Pentru 20 mHa bugetul rămas este 37,13 mHa², cu 73,2% mai puțin. Arborele protected, R, C și soluția inițială diferă simultan. Seria localizează pierderea, fără să izoleze cauzal arborele.

## VERIFIED · Geometria

Scriu pᵢ = pack(uᵢuᵢᵀ), Xρ = WρᵀPρ, E = XᵀX − M și aᵢ = WᵢXρ. Folosesc √2 în afara diagonalei și M cu deplasarea fixă. Pentru v = ∂uᵢ/∂θᵢₖ, d = pack(uᵢvᵀ + vuᵢᵀ), ‖v‖² este masa subarborelui. Atunci

    Jᵢₖ = d aᵢᵀ + aᵢ dᵀ
    H₂ᵢₖ = ‖Jᵢₖ‖² = 4 ‖aᵢ‖² ‖v‖² + 2 (aᵢᵀd)²
    Gρ = (Uρ Uρᵀ) ⊙ (Uρ Uρᵀ),   ‖Xρ‖² = tr(Wρᵀ Gρ Wρ).

Am folosit intrările SHL native D, refined A, protected B83 și native C. Cei 127 de vectori nu pot fi ortogonali în ℝ⁷⁶. κ(G) afectează problema inversă. Propagarea directă folosește W și a, fără inversa lui G.

| pre-SHL | κ maxim G | ‖W‖F / ‖X‖F | mediana Σᵦ abs(w)/‖Xρc‖ | ΣH₂ | ‖δX‖F/‖δθ‖₂ | e₂ la rotunjire directă |
|---|---:|---:|---:|---:|---:|---:|
| D | 31.526 | 0,660 | 3,03 | 362,34 | 0,05198 | 281,734 |
| A | 129.833 | 0,667 | 2,99 | 352,92 | 0,05160 | 264,560 |
| B83 | 21.370 | 0,677 | 3,05 | 394,15 | 0,05251 | 258,388 |
| C | 22.131 | 0,698 | 3,12 | 431,41 | 0,06174 | 303,089 |

La pas π/64 și W fix, δθ merge spre cel mai apropiat cuvânt. Amplificarea este direcțională. A are κ maxim de patru ori mai mare decât D și amplificare ușor mai mică. Termenul omis de SHL reprezintă circa 0,1% din ΣH₂.

Pe D/A nicio pereche privată nu are Gᵢⱼ > 0,99. Maximele individuale abs(wᵢc)/‖Xρc‖ sunt 0,827/0,877. Pierderea relativă prin anulare de semn, 1 − Σρc abs(Σᵦ w)/Σρbc abs(w), este sub 0,000035% în ambele. Modurile cu valoare proprie < 0,01 conțin 4,10%/3,35% din energia W și doar 0,0074%/0,0071% din energia X. **Nu se observă ponderile compensatoare uriașe presupuse.**

Abaterea RMS de rotunjire este 0,01419/0,01415 rad pe D/A. Mediana H₂ este 1,15·10⁻⁵/1,53·10⁻⁵, percentila 99 este 0,0885/0,0859. Cele mai rigide 5% din coordonate însumează 85,45%/85,14% din ΣH₂. Înainte de reoptimizare, diagonala prezice 264,63/255,18, tangenta completă 281,06/264,08. După SHL și finisare, ‖ΔM‖ față de intrarea SHL este 16,502/15,790 și termenul încrucișat −68,95/−77,09 mHa². De aici rezultă 14,261/13,123 față de acea intrare.

**Intervenții locale.** Câte un pas de gradient negativ, fiecare scalat la ‖δM‖ liniar de 1 mHa, fără refacerea ajustării. Penalizarea Σᵢ≠ⱼ Gᵢⱼ² în U, Σρc‖wρc‖₁², ‖W‖F² și ΣH₂ exact în W reduc predicția RMS uniformă pe D cu 0,0016%, 0,0065%, 0,0082%, 0,0077%. Pe A maximul este tot 0,0082%. Aceasta testează un pas local, nu convergența unui antrenament regularizat.

**Separarea pierderii de spațiu.** Cu Q având rânduri ortonormale care generează span(P), partea ireductibilă la vectori fixați are pătratul ‖E‖² − ‖Q E Qᵀ‖². Limita crește de la 4,866 la 9,697 pe D, de la 4,785 la 9,134 pe A și de la 5,605 la 13,728 pe B83. Creșterea explică **34,6%, 35,2%, 47,3%** din creșterea totală în pătrat de la intrarea SHL. Restul rămâne în spațiul proiectoarelor. Impunerea suplimentară a pozitivității și rangului RC ridică limitele finale la 10,320, 9,307 și 13,958. Relaxarea încă permite cuplaje între grupuri.

## VERIFIED · Testul restrâns pe 76 de orbitali

Fixez W și cuantizez 75 de unghiuri pentru i = argmax_b ‖aρb‖² din fiecare ρ. Restul vectorilor rămân continui, fizic identici. Pe arborele comun aleg în fiecare din 20 de iterații cel mai bun schimb din 600 de perechi de frunze (seed 711), minimizând Σ 4‖aᵢ‖²‖vᵢₖ‖² dist(θᵢₖ, πℤ/64)². Reorientez pentru rădăcina 0.

Controlul păstrează prioritățile și fracțiile SHL, comasează blocările identice și minimizează exact ‖Jδ‖² pe unghiurile libere F, fără ghidaj periodic. Gramul tangent are intrări 2[(dᵢ·dⱼ)(aᵢ·aⱼ) + (dᵢ·aⱼ)(aᵢ·dⱼ)]. OBQ folosește 1/diag((J_FᵀJ_F)⁻¹). Aleg minimul tangent între rotunjire, SHL și OBQ, apoi încerc ±1 sau ±2 pași pe coordonată. Validez q pe tensorul neliniar față de intrarea SHL.

| caz | SHL tangent inițial | OBQ inițial | SHL neliniar inițial | arbore aliniat, neliniar | reducere | toate rândurile, direct, q vechi → nou |
|---|---:|---:|---:|---:|---:|---:|
| D | 56,840 | 56,841 | 56,812 | 26,960 | 52,54% | 281,456 → 257,985 |
| A | 52,435 | 52,435 | 52,328 | 24,958 | 52,30% | 264,320 → 257,021 |
| B83 | 54,308 | 54,308 | 54,387 | 32,716 | 39,85% | 258,064 → 273,895 |

OBQ singur are efect neglijabil. Câștigul provine din repartizarea frunzelor. B83 arată limita transferului de la 750 la 95.250 de variabile.

## Ce permite fiecare formă

- **VERIFIED · 9/127/45.** Cu U de la #78 C, am ortonormalizat fiecare spațiu privat, trunchiat la 45 de moduri PSD și refăcut pe rând fiecare bloc prin proiecția PSD optimă la rang 45 a țintei reziduale. La 0/1/4/12/24 treceri am obținut 26,664/24,097/22,664/21,926/**21,507**. Chiar înainte de cuantizare această inițializare ratează pragul. Calculul relaxează λ. Nu exclude alte soluții cu U liber. Existența soluției externe din mandat rămâne neverificată aici.
- **VERIFIED · Rang.** Cea mai bună matrice PSD liberă de rang k=R min(B,C) lasă toate valorile proprii negative și coada pozitivă după k. Pragul este 290 la q=0, 295 la q=8 și 298 la q=10. Așadar 6/127/48, 7/127/41 și 8/127/36 sunt excluse chiar continuu. 6/127/49 ratează și cu q=8. Pentru 5/127/81, 6/127/68, 7/127/58, 8/127/50 și 9/127/45 limitele sunt 3,895/3,761/3,851/4,125/3,895. Rangul permite investigația, fără a dovedi realizabilitatea.
- **PROJECTED · Praguri.** q=8/10 cere e_c ≤ 18,330/17,321. B26 necesită −5,66% q la e_c fix, B28 trece deja. Pentru 28/47/24 și 31/47/22, Q=389 în ambele, T_nl=5.149/5.183 și limitele de rang sunt 0,371/0,359. Nu există aici o măsurare a soluției continue pentru B=47 sau R=5…8. Nu transfer q de la B=63.
- **PROJECTED · Buget sub 200M.** La λ_eff=46,935, J=5, 7 biți, χ=10 și încărcătoare legale de până la 128 qubiți, bugetul întreg CCX/pas este 2.049 la 9/127/45, 1.940 la 10/127/43, 2.520 la 28/63/24 și 2.902 la 28/47/24. Costurile fără încărcare provin din SpinFreeData_V1. Niciun cost de circuit nu a fost demonstrat.

## NEXT-COUNCIL · Protocol propus pentru V8-OMEGA, PROJECTED

1. **10/127/43 înainte de R9.** Repornește din phase5 B83, cu același seed 42 și aceeași cale de inițializare PSD din FCIDUMP. A/B pe același U,W. Control cu arborele protected, tratament cu 20 runde a câte 600 de propuneri pe aceeași topologie. Păstrează numai propunerile care trec din nou verificarea de semn. În fiecare rundă recalculează unghiurile pentru toate rândurile cu o singură permutare comună.
2. **Adaptează arborele la rândurile care rămân scumpe.** Pentru F libere, estimează sⱼ = 1/[(J_FᵀJ_F + ε diag H_F)⁻¹]ⱼⱼ pe blocuri cu câte un rând din fiecare ρ, ε = 10⁻⁶. Recalculează după fiecare bloc de 250 pași. Pentru costul unui schimb folosește Σ sⱼ dist(θⱼ, πℤ/64)² pe blocurile de antrenare. Păstrează 20% dintre rânduri pentru validare rotativă. Nu permite înrăutățirea pe validare.
3. **Optimizare comună U,W.** 8 × 250 pași Block-Kronecker L-BFGS cu normalizare pe rând, obiectiv ‖E‖²/4 + 10⁻⁵ τ(W) + α Σ sⱼ sin²(64θⱼ)/(4·64²), τ = ½ Σρc[(Σb √(w²+10⁻⁸))² − (Σb w)²]. Ține s fix în interiorul blocului, α ∈ {0,001 | 0,003 | 0,01 | 0,03} câte două blocuri. Păstrează corecția de gap, controlul λ și același buget în ambele brațe.
4. **Blocare.** Folosește fracțiile geometrice din SHL320, 246 valuri de la 0,1% la 12%, apoi 74 până la 100%. Pe tratament ordonează cu sⱼ(1,03 − 2 dist(θⱼ/Δ, ℤ))^(0,64), Δ = π/64. Reoptimizează toate variabilele libere și W după fiecare val. Verifică și propunerea pe coordonate, acceptă numai la câștig fizic. Salvează e₂ brut la 80/120/160/240/320. Pentru a izola efectul arborelui, testează separat doar permutarea, apoi adaugă ghidajul și abia la final OBQ. Păstrează rezultatul la e₁,e₂ ≤ 20, Λ > 49, 3,914898 < gap < 2Λ, apoi compară costul efectiv. Ținta de reducere cu 30% se evaluează față de același e_c inițial, inclusiv deriva produsă de regularizare.

5. **R9.** Antrenează 9/127/45 direct din inițializarea PSD supraparametrizată, seed 42, și compară cu o continuare 53→51→49→47→45 care eliberează U după fiecare scădere. La buget egal, trimite la blocare numai starea cu e_c ≤ 17,321 pentru ipoteza q=10. Dacă e_c depășește 18,330, nici q=8 nu ajunge.

## Reproducere

În directorul astra_quant, în mediul impus în BRIEF.md, rulează `python -I -B ..\guard.py check.py`. Un nucleu, fără GPU. Vârful RSS a fost **530.939.904 octeți**. `receipt.json` conține 194 de SHA-256 de intrare, metricile pe ρ și pe muchie, stările SHL, pragurile și permutările. `angle_spectra.npz` conține pentru D, A, B83 și C tablourile theta, dtheta, H2 și edges în ordinea de la intrarea SHL. Unghiurile sunt în radiani. Testul integral nou, cu reantrenare și toate blocările alternative, rămâne pentru Consiliul 2.
