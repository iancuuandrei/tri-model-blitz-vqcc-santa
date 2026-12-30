<!-- SPDX-License-Identifier: Apache-2.0 -->
# Derivarea circuitului la locul pătratic

[Identitatea de la care pornim](../../free_width_arch_11/max_place/REPORT.md) folosește un singur rând pentru cele două părți drepte. [Codul](quadratic.py) factorizează toate schimbările de bază în operații de rând, cu inversare exactă. Această notă explică partea nouă de control, cost și domeniu.

## Recursia de grad 17

Fie D*=A²+XB², P*=U²+XV², cu A,B,U de grad cel mult 17 și V de grad sub 17. B₁₇ este nenul. Separăm T=U₁₇/B₁₇, J=U+TB și C=A+(A₁₇/B₁₇)B. La acest port rezolvăm sistemul cu Bez(B,A) pentru J și V, cu libertatea prefixului dovedită în [studiul 10](../../free_width_arch_10/chair/NO_PROJECTION.md).

Punem q=X²+X+2048, W=q⁸ și R=XW+1. Pentru matricile Sylvester S=[B,C] și Φ=[W,R], dacă E(H) are H în cele două blocuri nediagonale și zero în rest, avem

    S E(Bez(W,R)) Sᵀ = Φ E(Bez(B,C)) Φᵀ.

Înmulțirea nucleelor în două variabile produce în ambele cazuri produsul celor doi numărători împărțit prin X+Y. După împachetarea WJ+RV și eliminarea coeficientului superior, avem de ridicat rândul F prin Bx+Cz=F. În baza publică 1,X,q,Xq,… luăm

    α = B/C mod q,    γ = F/C mod q,
    z = γ + αx + qz′,
    B′ = (B+αC)/q,    F′ = (F+γC)/q.

Înlocuirea dă Cz′+B′x=F′. Calculul folosește primele două cuvinte ale fiecărui rând. Apoi trunchierea produsului cu C actualizează atât numitorul cât și datele. Sunt 151 de evaluări pe fiecare rând și pe trecere. Cele patru treceri cer 4×2×151×42 = **50.736 T**. La mijloc, forma alternantă anulează contribuția a două copii ale lui α. După opt pași, q⁸ dispare în calculul modulo W. În [middle](quadratic.py) folosim numai 17 poziții de reconstrucție, opt perechi de coordonate de sus și cuvântul de capăt. Costul este 2×174×42 = **14.616 T** cu transpunerea și întoarcerea incluse.

## O oprire păstrată într-un singur bit

Pe suportul valid, singurul factor comun este Xˢ, până la scară. La C=0, m=s, B=λXᵐ și Xᵐ divide F. Putem înlocui temporar C cu λ. Soluția noii ecuații are z nul prin reducere modulo Xᵐ și x=F/(λXᵐ). Restabilim C la întoarcere. Kernelul sistemului inițial este izotrop pentru forma alternantă, astfel ieșirea poate schimba numai reprezentantul permis la [granița de ieșire](../../free_width_arch_11/chair/FOLD.md).

Pe coborâre calculăm e=[C mod q=0], inversăm indicatorul permanent f cu e, apoi adunăm eBₘ în C₀. Aici indicii sunt în baza q. La primul pas după înlocuire, cu kₘ termenul constant al lui Xᵐ mod q, avem

    C₀ + Bₘ + 2(B₀+kₘ Bₘ) = 0.

Pentru f=1, acest test identifică exact locul înlocuirii. Toate perechile ulterioare sunt multipli cu λ ai traseului de scară 1, fiindcă raportul între coeficienții din cap nu se schimbă la scalare. [Testerul](marker.py) parcurge 153 de stări de sufix pentru fiecare dintre cele 4.095 de scări. Toate cele **626.535** de cazuri trec. La urcare inversăm ordinea. Cele două vizite costă împreună 2×(16×47+35) = **1.574 T** pe rezolvare.

**Condiție de domeniu.** Implicația e=1 ⇒ C=0 este falsă în general. Pentru C nenul divizibil prin q, circuitul măsurat nu implementează schimbarea de roluri. [Contraexemplele](EXCEPTIONS.md) arată de ce nu certificăm acest control global.

## Două produse la aceeași normă

Pentru c=a+bX scriem c̄=a+b+bX și N=a²+ab+2048b². Produsul în extensie folosește gradul 6 peste GF(16), 11 puncte de evaluare și 9 porți neliniare pe produs în corpul mic. [Tensorul](digit.py) este verificat la toate cele 24² perechi de vectori ai bazei. Pentru transpusă folosim schimbări publice de bază. Versiunea cu 36 de fire de lucru și indicatorul permanent ajunge la 889 Q. La 24 de fire de lucru adaptăm [inversa în două jumătăți](../../free_width_arch_11/max_pair24/REPORT.md).

[Varianta cu plăți amânate](deferred.py) exploatează faptul că fiecare cifră c apare neschimbată la patru vizite. La primele trei, calculăm N, t=Norm(N), u=1/t și p=1/N. Măsurăm jumătățile consumate ale lui t și N și măsurăm p după folosire. La vizita următoare, valorile t, N și p se formează din nou prin algoritm. În exact aceleași coordonate binare, semnele se corectează cu Z condiționat de rezultatul anterior. Se păstrează exclusiv indicii acelor măsurări. Vechile valori și biții de verificare nu sunt comenzi pentru porți.

O împărțire construiește c̄x și apoi scalează cu p. Semnul valorii c̄x se rambursează prin CZ când x este din nou disponibil. La prima urcare, măsurarea lui α după restaurarea lui B se rambursează direct din α la coborârea de retur. Aceasta elimină formarea celor două componente ale lui c⁻¹ în acea vizită. Ultima trecere își plătește complet propriul calcul prin varianta îngustă.

| Vizită VERIFIED | Cu rambursare locală, 877 Q | Cu amânare, 877 Q |
|---|---:|---:|
| Dus, coborâre | 555 | 474 |
| Dus, urcare | 555 | 390 |
| Retur, coborâre | 555 | 474 |
| Retur, urcare | 471 | 471 |
| Suma la o cifră | 2.136 | 1.809 |

Economia pe 16 cifre este **5.232 T**. Traversăm scanarea cu 16×(30+24+24+24) = **1.632** de rezultate amânate în nucleu. Sunt incluse 30 pentru cele trei niveluri ale normei, 24 pentru α și două seturi de câte 24 pentru scalările datelor. La interfața cu banda de perechi se adaugă 1.425 din sinteză. Verificarea semnului se face distinct pentru fiecare index și fiecare intrare. Numărul de fire cuantice simultan active în nucleu este 852+1+24=877.

## Portul monic

Dacă intrarea furnizează D* monic și P* la aceeași scară, B₁₇=1. Cele trei schimbări de coordonate care depind de B₁₇ se simplifică. Rămân 714 T la intrare, 2.856 T la cele două capete ale nucleului împreună și 6.636 T la ieșire, pe sens. [Programul](monic.py) introduce fizic cele 12 fire ale unității. După un pas, acel coeficient poate deveni o variabilă, deci vârful de 877 Q include toate aceste fire. La final le eliberează verificate.

Pe datele etalon obținem intrarea prin împărțirea pe cuvinte a ambelor polinoame la D*₃₅. Am verificat fiecare dintre cele 70 de momente refăcute din raport, ieșirea K față de varianta nenormalizată și faza față de datele independente. Pregătirea acestor 70 de cuvinte monice din momente rămâne de construit. Normalizarea nu primește cost zero într-un calcul global.
