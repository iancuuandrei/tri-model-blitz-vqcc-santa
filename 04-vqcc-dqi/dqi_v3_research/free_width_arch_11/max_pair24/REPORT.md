<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două cifre de 24 de biți cu un singur numitor

**VERIFIED pe porți.** Varianta cu **24 de qubiți auxiliari** încape la 876 Q, cu toate cele 852 de fire de date ocupate. Dacă integrarea rezervă 10 qubiți din cei 37 pentru alte comenzi, varianta de **27** costă 603 T la primele trei apeluri și 519 T la ultimul. T este numărul de porți Toffoli din simulator.

| Apel din `max_place` | B | F | 24 auxiliare | 27 auxiliare | 36 auxiliare |
|---|---|---|---:|---:|---:|
| `forward_down` | M⁻¹ | M⁻¹ | 609 | 603 | 564 |
| `forward_up` | M | M⁻ᵀ | 609 | 603 | 564 |
| `return_down` | M⁻¹ | Mᵀ | 609 | 603 | 564 |
| `return_up` | M | M | 525 | 519 | 480 |
| **Un apel din fiecare mod, T** | | | **2.352** | **2.328** | **2.172** |
| **Vârf cu datele, Q** | | | **876** | **879** | **888** |

În [check.py](check.py), apelul este `pair24(s, c, b, f, *MODES[name], spare=27)`. Fiecare argument de date conține două liste disjuncte de câte 12 fire, începând cu bitul de ordin mic. C rămâne la locul lui, B și F primesc rezultatele. Celelalte 780 de fire nu sunt folosite. La coborâre apelul precede actualizarea cozilor, la urcare o urmează.

## Calculul și semnele

Pentru C=a+bX și Q=X²+X+2048, pun d=2048, C̄=a+b+bX și N=a²+ab+db². Este obligatoriu ca **C mod Q ≠ 0**. Urma absolută a lui d este 1, deci N este nenul chiar și când a, b sau a+b se anulează separat. Cu J schimbul celor două coordonate,

    M(C) = [[a, db], [b, a+b]]
    M(C)⁻¹ = M(C̄)/N
    M(C)ᵀ = J M(C̄) J.

Pentru fiecare rând calculez produsul cu C sau C̄ în două cuvinte libere, prin trei înmulțiri de câte 42 T. Schimb rezultatul cu intrarea și măsor prin HMR vechile coordonate. Astfel refolosesc aceleași 24 de fire pentru celălalt rând. Cele două produse cer 252 T.

Formez o singură dată p=1/N. Înmulțesc cu p fiecare coordonată care cere împărțire. Corectez semnul valorii dinaintea scalării prin N înmulțit cu rezultatul. Semnele intrărilor inițiale ale acestor rânduri se obțin direct din C și ieșiri. Pentru rândurile care cer înmulțire, inversele necesare semnelor folosesc ap și bp. Le formez pe rând, o singură dată pentru toate semnele, apoi le șterg prin HMR din factorii disponibili. Aceste operații cer 168 T în primele trei moduri și 84 T în ultimul.

Pentru semnul fiecărui produs formez o singură dată paritățile celor doi operanzi pe fiecare termen al tensorului. Aplic toate corecțiile CZ cerute de acel termen, apoi refac operanzii. La `forward_down` cu 27 de fire auxiliare am măsurat 27.145 CX, 162 HMR și 3.521 CZ condiționate.

La 36 de fire, formarea normei costă 42 T, inversa și ștergerea ei încă 102 T. La 24 sau 27 de fire cobor din GF(4096) în GF(64) și GF(8). Notez t=Norm(N), q=1/Norm(t), u=1/t. Formez u=conj(t)q și p=conj(N)u pe jumătăți. Măsor fiecare jumătate consumată și îi plătesc semnul la refacerea lui N și t cu aceeași schimbare de bază. Relațiile Norm(p)=u și Norm(u)=q permit ștergerile intermediare. La 27 de fire păstrez q peste scalări. La 24 refac u din p și q din t. Costul comun al normei și inversei, cu toate ștergerile, este 183 T la 27 și 189 T la 24.

## Verificare și limită

Am extras cifrele reale de la **m=17**, înaintea primei actualizări de coadă, prin transformările din [max_place](../max_place/check.py). Am verificat independent resturile prin Horner, inclusiv F mod Q = V mod Q deoarece W=Q⁸. Am aplicat fiecare mod acelorași perechi de la această intrare, apoi inversa după o probă externă de fază. Am comparat rezultatele cu matricea 2×2 și cu funcția `ext` a apelantului.

Cele **115.941** de perechi includ 102.400 ponderate, 14 istorice, 660 dirijate și 12.867 suplimentare. Am exclus patru opriri dirijate cu C nul. Martorii includ toate cele 4.095 de valori nenule x pentru (x,0), (0,x), (x,x), rânduri nule și fiecare dintre cele 48 de direcții binare ale perechii. Am verificat individual **436.865.688** de perechi semn HMR–intrare. Zero erori de valoare, fază, refacere sau curățare.

**PROJECTED.** Comenzile pentru opriri și schimbări de pivot, cozile, centrul, cadrele și pregătirea benzii rămân în afara măsurătorii locale. Build dezactivat, economie netă necunoscută.

[Recipisă](receipt.json) · [Predare](handoff.json). Reproducere din directorul alocat, cu prefixul CPU convenit, prin `python -I -B ..\guard.py check.py`. Aritmetica și simulatorul Apache-2.0 sunt importate prin [no_projection.py](../../free_width_arch_10/chair/no_projection.py).
