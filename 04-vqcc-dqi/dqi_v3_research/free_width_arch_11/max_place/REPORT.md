<!-- SPDX-License-Identifier: Apache-2.0 -->
# Un singur produs pentru ambele intrări, la un loc pătratic fix

**VERIFIED pe cuvinte.** Pe interfața internă din [DUAL.md](../../free_width_arch_09/chair/DUAL.md), harta de mai jos și inversa costă împreună **2.232 M + 54 I**. Reconstrucția Sylvester integrală pe aceleași porturi cere **2.492 M + 54 I**. Diferența de 260 M provine exclusiv din centru. Programul compară cele două rezultate cuvânt cu cuvânt în ambele sensuri.

## Congruența și pasul comun

Lucrez peste GF(4096). Fie Q=X²+X+2048, ireductibil fiindcă urma absolută a lui 2048 este unu. Pun W=Q⁸, R=XW+1, C=A+(A₁₇/B₁₇)B, H=Bez(B,C)=Bez(B,A). Folosesc S=[B,C] și Φ=[W,R] în sens Sylvester, cu coloanele grupate pe polinom. Notez prin E(L) matricea cu L în ambele blocuri secundare și zero pe diagonală. Generalizarea [identității din R10](../../free_width_arch_10/chair/NO_PROJECTION.md) este

    S E(G) Sᵀ = Φ E(H) Φᵀ,     G = Bez(W,R) = Bez(W,1) + W Wᵀ.

Ambele părți reprezintă (B(X)C(Y)+C(X)B(Y))G(X,Y). În ultimul produs exterior W este vectorul celor 17 coeficienți. Pentru cazul regulat aplic Φᵀ S⁻ᵀ E(G⁻¹) S⁻¹ Φ. Intrarea este (U,V), ieșirea (Yᵥ,Yᵤ). T trece intact.

Împachetez **o singură dată** F=WU+RV. Salvez η=F₃₃/B₁₇ și adun ηWB la F. Rămâne ecuația Bx+Cz=F cu x de lungime 16 și z de lungime 17. La un pas obișnuit, de lungimi m−1 și m, fac

    α = B/C mod Q,    γ = F/C mod Q,
    z = γ + α x + Q z′,
    B′ = (B+α C)/Q,    F′ = (F+γ C)/Q.

Urmează Cz′ + B′x = F′. La m=1 rămâne un singur scalar F/C. Lucrez permanent în baza 1,X,Q,XQ,…, deci împărțirea la Q scoate primele două cuvinte. Pentru date, **unicul produs trunchiat** este câtul lui γC la Q. Termenul constant în X al lui C nu contribuie. Formele liniare de interpolare citesc direct coordonatele în baza fixă. Cele m evaluări ale lui (C−C(0))/X și inversa cifrei C mod Q sunt comune cu actualizarea numitorului, al cărei produs îl plătesc separat. La m=2 ajunge un produs pe actualizare.

## De ce ajung 17 cuvinte în centru

Descompun p și q în baza (1,…,X¹⁵,W). Forma G⁻¹ în coordonatele inițiale este

    [X¹⁵] (pq mod W) + p₁₆ q₁₆.

Înmulțirea directă arată că inversa lui Bez(W,1) de ordin 16 are intrările [X¹⁵](Xⁱ⁺ʲ mod W). La produsul alternant dintre două copii independente ale lui (x,z), termenii cu α se anulează. Fiecare pas lasă perechea γ cu x și multiplică restul formei prin Q. După opt pași, Q⁸ anulează restul modulo W. În plus, η se împerechează doar cu z₁₆ la intrarea Sylvester.

Astfel, reconstruiesc numai cifrele interioare de la m=1 la 9. Pentru m=10,…,17 pun p=m−9 și Lₚ(f)=[X²ᵖ⁻¹](f mod Qᵖ). Salvez (Lₚ(x), Lₚ(Xx)), care înlocuiesc pozițiile 2p−2, 2p−1 ale lui x, cu o matrice inversabilă dacă partea superioară rămâne disponibilă. În z păstrez numai pozițiile ≥2p. Cifra γ are grad sub 2 și dispare din această fereastră. Cele opt perechi rezultate și coeficientul final se schimbă cu γ₁₀,…,γ₁₇,η. Aplic apoi transpusa. La retur folosesc inversa transpusei și inversa fiecărei operații.

## Pivoți nuli

- Dacă C este nul, perechea este (λXˢ,0) la m=s. Înlocuiesc temporar C cu 1 și salvez poziția. Pentru F multiplu de Xˢ, soluția unică a noii ecuații are z=0 și x=F/(λXˢ). La urcare refac C. Pe imaginea lui E(H), orice două ridicări prin S diferă prin nucleul (C/Xˢ,B/Xˢ)t al lui S inițial. Acest nucleu este izotrop pentru E(G⁻¹), deoarece forma este o funcțională a produsului de polinoame. Ridicările E(G)Sᵀy sunt ortogonale nucleului pentru aceeași formă. Astfel rezultatul poate diferi de soluția canonică doar în prefixul liber.
- Dacă C este nenul și Q divide C, inversez rolurile. B este unitate modulo Q deoarece factorul comun divide Xˢ. Atunci α=0, C devine C/Q, iar multiplicatorul lui B pierde două poziții. Reordonez perechea după lungimi și folosesc mai departe același Q. În general, aleg drept pivot polinomul cu multiplicatorul mai lung, cu excepția de mai sus. În centru folosesc lungimile efective. La pasul exterior m, fiecare lungime înaintea reducerii este cel puțin 16−2(17−m)=2p, deci ambele ferestre există.

## Măsurători

M este o înmulțire între cuvinte variabile din corpul de bază, iar I este inversarea unui cuvânt nenul. Pentru c=a+bX, norma a²+ab+2048b² și aplicarea inversei normei la cele două componente cer 3 M + I. Fiecare produs în extensie folosește 3 M. Ridicarea la pătrat, înmulțirile cu constante și schimbările publice de bază sunt liniare pe biți. Testele, rutarea și spațiul fizic rămân separat de prețul de corp.

| Nucleu pe datele reale | Dus | Retur |
|---|---:|---:|
| Numitor și date, cozile la locul pătratic | 302+302 M | 302+302 M |
| Cifrele α,γ și formarea inverselor pătratice | 288 M + 32 I | 240 M + 16 I |
| Reducerea de cap și ultima cifră | 74 M + 4 I | 74 M + 2 I |
| Centru cu ferestre înalte | 174 M | 174 M |
| **Total** | **1.140 M + 36 I** | **1.092 M + 18 I** |
| Control cu centru integral de 304 M | 1.270 M + 36 I | 1.222 M + 18 I |

Centrul cere 44 M pentru m=2…9 și 43 M pentru ferestre, apoi încă atât pentru transpusă. Controlul cere 2·(2+…+17)=304 M. Aceste tarife corespund traseului fără schimbări excepționale de rol, întâlnit pe toate cele 103.078 de date reale.

**Verificări.** 14 istorice, 664 dirijate și 102.400 ponderate. Pe lotul ponderat, K diferă în 90.078 de cazuri. Zero diferențe modulo `D*/Xʰ`, zero erori ale aplicației independente S J Sᵀ și zero erori la refacerea lui `(D*,P*)` pornind din `(D*,K)`. Amprentele canonice coincid cu R09. Cazurile suplimentare cu schimbări de rol includ un locator cu șapte rădăcini nenule, C=X¹⁴Q, și 64 de perechi artificiale. Cele 2.275 de coloane acoperă de la una la opt schimbări, fără erori.

**PROJECTED.** Nu am măsurat porți sau vârf Q. Lipsesc împărțirea reversibilă în extensie, comenzile coerente pentru schimbările de rol și opriri, plata semnelor HMR, pregătirea benzii și integrarea scanării. O comparație cu cele 132.382 T ale [nucleului R10](../../free_width_arch_10/receipts/carry17.json) cere măsurarea tuturor acestor operații la nivel de porți. Build dezactivat, economie netă necunoscută.

[Program](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json). Reproducere din directorul alocat, cu prefixul CPU convenit, prin `python -I -B ..\guard.py check.py`. Aritmetica și verificarea independentă folosesc ajutoarele Apache-2.0 din [no_projection.py](../../free_width_arch_10/chair/no_projection.py).
