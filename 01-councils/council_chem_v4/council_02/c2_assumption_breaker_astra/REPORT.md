<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul 2 · Locul 4 · FeMoCo76o113e

**GO pentru refitul comun după o schimbare locală a arborelui și pentru testarea golirii mixte la J=4. NO-GO pentru înlocuirea lui #89, compresia directă și salvarea lui #90 prin acest refit.**

**CERTIFIED · reper din brief.** #89 are 267.477.822,73494348 puncte, 3.817 CCX pe trecere și Q=405. Nicio certificare nouă.

## VERIFIED · D-CHEM-0027 · O schimbare reală de arbore trece ambele praguri

Pe #78, în tripleta {7, 12, 14} am schimbat perechea (7, 14) în (7, 12), cu indici de la zero. Recodarea simplă dă e₁/e₂ = 88,412 / 26,017 mHa. După 335 de modificări nete ale unghiurilor cu două corpuri și refitul ponderilor obțin 23,030 / 19,337 mHa. **Reparația comună ajunge la 18,610993 / 19,835596 mHa**, cu 130 de cuvinte modificate la un corp, Λ=288,1344 și E_gap=4,145649. λ_eff crește cu 3,76%, la 48,701355. Costul ANGLE al acestui tabel nou rămâne nemăsurat.

Pentru fiecare grup aleg v proporțional cu (XXᵀ + 2·10⁻⁶ I)⁻¹W, normalizat la v·W=1. Astfel, w_b ← w_b + t_b v schimbă contracția cu un corp cu t_b u_b u_bᵀ. După mutări întregi de ±1 la un corp, ajustez simultan t și offsetul W. Penalizez schimbarea liniarizată a termenului cu două corpuri și verific din nou ambele erori exacte. Pe #89 schimbarea (33, 40) în (31, 40) ratează pragurile simultane la toate cele trei penalizări. La penalizare 1 obțin 19,651 / 20,714 mHa.

## VERIFIED · J=4 contra J=5

Același model oficial SpinFreeData_V1 dă T fix = 335 + 4.154 + 1.950 = 6.439, Q = 83 + 287 + 7J. Bugetul întreg la 243,73 M și λ_eff(#89) = 46,929515276 este cu **113 CCX** mai mare la J=4. Diferența înainte de rotunjire este 112,77. La 3.817 CCX, cei șapte qubiți economisesc 4,62 M.

| J | K | Ancile libere | Vârf ANGLE | Q | Buget CCX #89 | CCX #78 | CCX #89 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 25 | 96 | 119 | 391 | 3421 | 9150 | 9150 |
| 4 | 19 | 89 | 126 | 398 | 3305 | 8664 | 8664 |
| 5 | 15 | 82 | 128 | 405 | 3192 | 9480 | 9390 |
| 7 | 11 | 68 | 128 | 419 | 2978 | 11242 | 11242 |
| 8 | 10 | 61 | 128 | 426 | 2876 | 12170 | 12170 |
| 9 | 9 | 54 | 128 | 433 | 2777 | 12702 | 12702 |
| 10 | 8 | 47 | 128 | 440 | 2682 | 11863 | 11860 |

Tabelul arată CCX pe trecere pentru încărcări exacte cu M=16 în acest compilator. Parametrul QROAM interior este k₂=4. Am propagat semnele invers pe arbore pentru a păstra 6 biți utili pe cuvânt în registre de 7 biți. Eroarea maximă de componentă după corecția semnului global este 7.77e-16. La J=4 încap toate cele 91 de coloane superioare active pentru produsele mixte. La J=5 trebuie două grupe de 86 și 5. Rangul binar al fiecărei matrice de coeficienți determină numărul de produse mixte.

Pe **biții originali** din #89, J=5 coboară la 8.520 CCX, J=4 rămâne la 8.664. Scorurile calculate sunt 446,253 M și 443,919 M. Pe #78 sunt 9.480 și 8.664 CCX. Cu M=32 exact pe loturile complete de după primele 20 de unghiuri, #89 cere 13.302 și 13.266 CCX, iar #78 cere 13.484 și 13.266. Avantajul local al lui J=4 depinde de compilator. Toate variantele exacte depășesc reperul.

**Verificare simbolică locală.** Am generat 30 de familii, 466 de circuite cu X, CX, CCX, HMR și CZ condiționat. Coloanele de adevăr acoperă 2.048 de adrese și coeficienții formali ai ieșirii arbitrare. Am verificat toate cele 1.473 de rânduri valide în ambele sensuri, inclusiv umplerea cu zero. La fiecare HMR, funcția măsurată coincide exact cu produsul controalelor corecției. Selecția se păstrează, memoria revine la zero, Z_POW=0. Modulul kickmix lipsește în Python izolat. Am folosit simulatorul simbolic din check.py.

## VERIFIED · Golirea ultimului cuvânt

În proba cu pierderi am păstrat exact primele 20 de unghiuri. Pentru fiecare cuvânt următor am ajustat funcții separate de h și l plus L produse binare de forma u(h)v(l) pe câte un bit, cu h=a>>5 și l=a mod 32. Aceasta este definiția locală a lui L.

La J=4, ultimul lot conține trei cuvinte noi și unul de golit. Cum h₁₆ = 2h₃₂ + bit₄(a), reutilizez cele 40 de monoame superioare, adaug 45 impare, 11 inferioare și 90 de produse. **Golirea exactă adaugă 146 CCX.** O încărcare M=16 separată ar costa 85+11+90=186. Refolosirea celor 40 de produse reduce diferența totală J=4 minus J=5 de la +136 la **+96 CCX**. Astfel, diferența intră în bugetul suplimentar de 113 CCX. Ultimul circuit are 233/248 CCX pentru L=7/12, 122 HMR și 127 qubiți.

| L | CCX J=4 / J=5 | e₂ #89 în mHa, J=4 / J=5 | PROJECTED la λ_eff fix, M |
|---:|---:|---:|---:|
| 7 | 3735 / 3639 | 7002,836 / 7577,129 | 259,792 / 260,712 |
| 12 | 4010 / 3914 | 6339,417 / 6470,805 | 270,064 / 271,165 |

**PROJECTED · NEXT-COUNCIL.** Toate cele opt proiecții pe #78 și #89 pică pragurile. Scorul efectiv este infinit. Pentru aceleași 55 de cuvinte, costul după prefix este 1.070 + 55L la J=4 și 726 + 55L la J=5. La plafonul de 243,73 M, prefixul J=4 trebuie să economisească cel puțin **231 CCX** ca să lase aceeași marjă. Aici economisește 248. La 200 M, bugetele totale sunt 2.134 și 2.041 CCX. La L=7 mai rămân doar 679 CCX pentru cinci loturi J=4 și 930 pentru patru J=5. Verificați întâi costul primelor 20 de unghiuri în compilatorul competitiv.

## VERIFIED · Sensibilitate pe #78 înainte de reparația comună

Pentru fiecare separare am măsurat masa subarborelui, egală cu norma pătrată a derivatei lui U în radiani. Am ponderat rândurile cu ‖w_b X_ρ‖². Coloanele de sensibilitate folosesc aceiași vectori inițiali. Un lot este „moale” dacă fiecare dintre cele cinci mase ponderate este ≤1/16, adică o deplasare de patru pași are cel mult amplitudinea liniarizată a unui pas la rădăcină.

| Arbore | Pondere primii 20 | Moi / 11 | e₂ inițial | Cuvinte U schimbate la refit | e₁ | e₂ |
|---|---:|---:|---:|---:|---:|---:|
| Inițial | 69,5% | 8 | 18,968 | 0 | 19,647 | 18,968 |
| Aceleași partiții, reordonate | 71,1% | 10 | 18,968 | 0 | 19,647 | 18,968 |
| O tripletă schimbată | 71,1% | 10 | 26,017 | 335 | 23,030 | 19,337 |
| Patru triplete | 71,1% | 10 | 37,546 | 357 | 33,332 | 20,329 |
| Huffman ponderat | 71,9% | 10 | 271,745 | 430 | 415,320 | 117,416 |
| 12 separări în stea, apoi Huffman | 86,6% | 9 | 378,191 | 310 | 681,135 | 175,342 |
| Pieptene complet | 56,1% | 1 | 482,076 | 352 | 1091,778 | 257,093 |

Pentru U și ponderile de referință, suma minimă a maselor ultimelor 55 de separări este **1,720656**. Citite invers, separările formează o pădure cu 21 de rădăcini. Două frunze de masă minimă pot fi puse surori la adâncime maximă fără creșterea costului. Prin contracție repetată rezultă primele 55 de fuziuni Huffman. Astfel, trei biți pe toate cele 55 ar cere ≤55/64=0,859375, imposibil în această măsură la U fix.

Erori în mHa. Reordonarea echivalentă păstrează chimia. Pe arborii schimbați am alternat refitul ponderilor și mutări întregi ale lui U, cu recalcularea completă a lui e₂. Pe #89 schimbarea unei triplete duce e₂ de la 20,463 la 19,715 mHa, dar e₁ ajunge la 28,531 mHa. Chiar și după refit, anularea obligatorie a unuia sau a doi biți inferiori pe ultimele 55 de unghiuri dă 124,447 / 202,993 mHa pe tripleta #78 și 178,977 / 226,634 pe Huffman. Niciun test nu demonstrează 11 loturi ieftine care păstrează simultan chimia.

## VERIFIED · 2-opt și ponderi

Pe #90, e₂ scade de la 20,255641 la 20,177732 mHa după primul refit al ponderilor și la **20,174288 mHa** după patru runde. Finalul are e₁=16,556408, λ_eff=48,157866 și T fix=6.641. Primul refit explică 95,8% din câștigul de 3,289129 mHa². Mai lipsesc 7,001877 mHa².

Am evaluat exact 1.276.284 de perechi între rânduri și 640 în același rând, după preselecție pe gradient. Loturile acceptate includ 175 și respectiv 112 perechi, cu 913 cuvinte diferite la final. O singură pereche între rânduri a îmbunătățit eroarea când ambele mutări individuale o creșteau sau o păstrau. Am verificat fiecare lot integral și cea mai bună pereche între rânduri din fiecare rundă printr-o nouă matrice Gram, cu abatere sub 10⁻¹⁸ Ha². Offsetul nativ schimbă e₁ și normalizarea, iar e₂ depinde de U și ponderile w. Pe #89, refitul liber dă e₁/e₂ = 27,64079 / 19,50046 mHa, λ_eff=48,95960. Reparația comună ulterioară pe acest control dă 19,50320 / 20,41548 la penalizare 1. Nu am impus codul inițial al loturilor. Rezultatele sunt locale, fără concluzie de optimalitate sau extrapolare la B=63.

**Reproducere.** Din directorul locului 4, cu variabilele din brief, rulați `python -I -B ..\guard.py check.py`. Am folosit cache-ul indicat și perechile simetrice cu factor √2 pe elementele extradiagonale. Fișierul receipt.json conține SHA-256 pentru intrări, seriile de măsurători, costurile și vârful RSS de 609.132.544 octeți. Execuția măsurată de guard a durat 146,629 s după preluarea mutexului.
