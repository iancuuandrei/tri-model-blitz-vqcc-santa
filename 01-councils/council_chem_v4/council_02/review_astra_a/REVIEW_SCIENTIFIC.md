<!-- SPDX-License-Identifier: Apache-2.0 -->
# V8-OMEGA · Revizie științifică oarbă

**[CERTIFIED]** #89, `11/127/37`, 3/3 ALL-GREEN, **267.477.822,73494348**, 3.817 CCX, e₁/e₂ = 19,8321/19,9274 mHa. Rezultat preluat din C1.

**[PROJECTED]** Nicio rulare GPU completă acum. KILL respinge combinația la ținta publicată. REVISE permite testul restrâns.

| Stivă | Verdict | Prag de continuare |
|---|---|---|
| 1A · 255,809 M | **REVISE** | Protejează 76–79. Verifică două tranziții adiacente, apoi 12. Bugetul celor trei lideri este 760 CCX la r=8 sau 556 la r=6. |
| 2A · 194,606 M | **REVISE** | Test la rece pe `22/63/26`. Cere e_c ≤ 12 mHa, apoi e₁,e₂ ≤ 20 pe toată grila de 7 biți înainte de compresie. |
| 2B · 207,224 M | **KILL** | Redeschide după un test comun Split-L + parități pe două tranziții adiacente, cu QR recalculat și toate cele 15 circuite bugetate. |
| 2C · 190,694 M | **KILL** | Redeschide la aceleași praguri ca 2A măsurate pe `28/47/28`. Rezultatele pe `14/95/31` nu se transferă. |

## [VERIFIED] D19 nu validează compunerea

**Banca 4 este mixtă.** La `h=a>>4`, 64–75 aparțin termenului cu un corp, 76–79 celui cu două corpuri. Un offset comun atinge toate cele patru rânduri protejate. Legătura D19–D11 presupune eronat bănci disjuncte. Păstrează 4+7 fixând banca sau impunând editări nule la `l=12..15`. În exemplul sintetic la r=8 rămân 81 de grade binare din 169. D11 a obținut e₁=11,2539 liber și 19,6635 cu codul păstrat. D19 a măsurat 41,93/18,40 la două blocări.

**„12” numără blocările.** D19 păstrează 15 moduri MSB. Seria r5_A cu 12 blocări este pe `11/127/42`. Pe `/37` apar explicit doar 19,63 la două și 21,79 la șase. Lista QR separată indică 22,653 pentru r5_A, 27,054 pentru r5_H și 35,603 pentru r8_A. Toate exclud recuperarea exclusiv prin W la dicționarele respective. Costul de 230 CCX aparține r8_H, cu m=22. `odd_m20` cere m=20.

În modelul afin D7, cu ancora și funcțiile fixate, dimensiunea neconstantă pe bancă este `15 L_MSB + (15−r) L_LSB`. Trecerea (15,15) → (7,6) reduce **375 → 165** la r=5 și **330 → 147** la r=8. Se pierd 120 de grade numai pe MSB.

Contraexemplul exact din `check.py` folosește două bănci cu modificări LSB nule. Prima are MSB nule, a doua are rândurile `0,e₁,…,e₁₅`. Diferențierea între bănci și față de rândul zero lasă identitatea de rang 15. Șapte funcții comune dau rang ≤ 7. O editare de bit schimbă rangul cu cel mult unu. Sunt necesare minimum opt editări. **2B combină nejustificat eroarea unui cod cu costul altuia.**

QR pe `/37` cu Split-L rămâne nemăsurat. Pentru tensorul K scalat și Q baza ortonormală a coloanelor `svec(u_b u_bᵀ)`, pragul la U fix este `√(‖K‖²_F−‖QᵀKQ‖²_F)`. Alte unghiuri schimbă subspațiul. Fișierele permise nu conțin K sau tabelul Split-L.

La 12 blocări există minimum nouă perechi adiacente. Cu parități constante pe bancă, la mijloc rămân `15−rang([H₁;H₂])` dimensiuni LSB variabile, posibil zero la r=8. D15 verifică un singur B14 la 149 CCX, cu a șaptea funcție cuplată și 17,3944/19,7287 mHa.

**[PROJECTED]** `2240−14×149=154` CCX pentru B0. Exemplul D16 de 407 ar duce la 2.493 CCX. Cu lideri de 407, 273, 273 din D16/D20, 1A ar costa 3.713. Aceste exemple nu stabilesc minime.

## [VERIFIED] Rang și capacitate

F24a exclude ranguri ≤ 289 la 20 mHa. #89 atinge sub 20 cu rang ≤ 407. 2A/2C admit 572/784, dar fiecare `Xρc=Σ_b wρcb uρb uρbᵀ` are rang ≤ 63/47 și împarte baza cu celelalte copii. Dimensiunea maximă a nucleelor PSD `R[BC−C(C−1)/2]` scade de la 34.608 la #60 la 28.886/26.264.

Pentru V de normă Frobenius 1, f_B însumează pătratele primelor B valori singulare. Atunci `|⟨V,X⟩|² ≤ f_B ‖X‖²_F`. Numai dacă κ₁₆(V₀)=0,339 înseamnă exact f₁₆, mediile ordonate dau 0,85678 ≤ f₆₃ ≤ 1 și 0,68051 ≤ f₄₇ ≤ 0,9958125. Lipsesc spectrul și convenția κ.

**[PROJECTED]** Calibrând `e₂ ∝ 1/(RB²)` separat pe 19,01 (#60) și 20,78 (`26/63/25`, din mandat), rezultă **24,19–24,56** pentru 2A (87.318) și **34,16–34,67 mHa** pentru 2C (61.852). Ar trebui reduceri de 17–19% și 41–42% pentru 20. Riscul crește sub B=63. Sunt estimări ale erorii finale. Formula D21 ar da 12,23 pe #89 față de 19,9274 real. e_c rămâne necunoscut.

## [VERIFIED] Pornirea din soluția continuă nu garantează recuperarea

D16 compară cinci evaluări pe 20 de coloane șterse, cu praguri deja la 211–228 mHa. Pierderea de 15,53% privește blocarea de la pasul zero. Lipsește comparația cu metoda cuplată după convergență. Chiar la gradient nul, rotunjirea poate alege soluția discretă mai slabă.

În D22 pe `10/127/43`, `lockR` economisește 104,345 mHa² față de `protected83` după unda 240, dar plătește 20,564 înainte. Din 19,5814 rămân 16,570 mHa². Saltul este 34,294, până la 20,4383. La aceeași intrare trebuie eliminat **51,68%** din salt. Toate cele patru brațe depășesc 20. Rezultatul final separat din C1, 20,2556, depășește bugetul cu 10,2893 mHa².

**[PROJECTED]** Compară metodele cu aceleași U,W inițiale, arbore, pregătire, cod și buget. Recalculează după reblocare `Δe₂²=2⟨Kfit−K,ΔK⟩+‖ΔK‖²_F`, inclusiv `ΔXΔXᵀ`. La e_c=12 rămân 256 mHa². Dacă QR depășește 20, redeschide unghiurile. Extinde numai dacă metoda cuplată egalează sau bate proiecția secvențială și e₁,e₂ ≤ 20 simultan. Pentru D10 cere e₂ < 19,95 înainte de rescalare. Recitește după rescalare toate adresele în ambele sensuri, cu zero erori, Q local ≤ 128, λ și costuri reale.

**[VERIFIED]** Rulare CPU prin `python -I -B ..\guard.py check.py`, 0,313 s, RSS maxim 23.986.176 octeți. Cele 27 de amprente SHA-256 au fost verificate. În `receipt.json`, câmpul `guard_observed_after_exit` consemnează separat măsurătoarea finală a procesului.
