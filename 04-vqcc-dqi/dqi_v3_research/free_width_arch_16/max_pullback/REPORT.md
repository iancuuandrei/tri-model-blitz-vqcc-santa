<!-- SPDX-License-Identifier: Apache-2.0 -->
# Citirea reciprocă din produsul de prefixe

**VERIFIED, de la banda simplă.** Circuitul obține exact D⋆, citește ponderile la cele 4.095 de puncte nenule și revine la cei 840 de biți inițiali. Consumă **286.592 T la 1.101 Q**. Elimină rezolvarea Bézout de grad 17. Păstrează un evaluator rațional și informație pentru retur. O ieșire cu 35 de coeficienți care să dea K doar prin operații liniare rămâne deschisă.

| Operații pe aceeași simulare | Dus T | Retur T |
|---|---:|---:|
| Produs în ordinea cifrelor și calculul lui h | 28.651 | 38.581 |
| Alegerea locatorului | 432 | 432 |
| Produsul comprimat | 6.150 | 4.764 |
| Conversia în D⋆ | 1.416 | 1.416 |
| Scanarea, o singură dată | 204.750 | 0 |

Peste cei 45.045 T ai selectorului, citirea reciprocă adaugă 159.705 T. Cu această plată inclusă rămân **241.547 T** față de 68.680 + 18.048 + 175.224 = 261.952 T din [brief](../BRIEF.md). Diferența locală este de 20.405 T. La 917 Q referința totalizează 285.361 T cu scanare. Pe acest segment Q²T crește de la 242.626.176.037 la 347.407.108.992 față de reperul la 889 Q.  **PROJECTED.** Nu rezultă economie netă ori scor nou.

## Construcția

În [R13](../../free_width_arch_13/chair/TAPE.md), produsul activ al matricilor M(d) = [[d,q],[1,0]] este [[D,qG],[A,qB]], cu q=X²+X+2048. La o rădăcină simplă nenulă r, determinantul qᵐ dă GA=qᵐ⁻¹. Păstrez primul rând, cu factorul q din a doua coloană scos. De la (F,P)=(1,0) citesc toate cifrele în ordine prin (F,P)←(dF+qP,F). Pentru h=35−m zerouri terminale folosesc aceeași operație. M(0)²=qI, deci FP=qʰDG. În caracteristica doi U(X²)=(FP)′ definește U de grad cel mult 34. La r,

    U(r²) = q(r)ʰ D′(r)G(r)
    K(r) = A⋆(r)/(D⋆)′(r) = q(r)³⁴/U(r²)
    e(r) = 1/(r q(r) U(r²)).

La m=0 selectorul rămâne inactiv. În afara suportului inversa lui zero primește valoarea zero.

Pentru h=2k+u aleg (L,C)=(F,XP) dacă u=0, respectiv (XP,F) dacă u=1. Atunci L=XᵘqᵏD are grad 35 și LC=XFP. Cu Y=X² scriu L=T(Y)+XR(Y), C=V(Y)+XS(Y). R₁₇ este nenul și TV are termen liber nul. Rezultă

    U = RS + TV/Y.

Scriu primele 17 cuvinte din RS în auxiliare prin 33 de evaluări. Celelalte 18 suprascriu S printr-un produs triunghiular cu diagonala R₁₇. Adun TV/Y prin 34 de evaluări nenule. Apoi convertesc L în D⋆=XʰD. Pentru fiecare putere s de doi prezentă în k, împărțirea triunghiulară păstrează restul modulo qˢ și scrie câtul de la gradul 2s.

La retur inversez conversia, scot TV/Y, inversez triunghiul și plătesc semnele celor 17 auxiliare din R,S. Bitul b din h este paritatea zerourilor la poziții numărate de la sfârșit divizibile cu 2ᵇ. La desfacerea pasului i numerotat de la zero, prefixul anterior este divizibil prin q exact când h>35−i. Atunci împart restul nul la unitatea temporară 1. Altfel cifra este raportul rândurilor modulo q. Câtul reface celălalt rând. Cifrele restaurate plătesc cele 816 semne amânate și șterg h.

**De ce păstrez V.** La scanare sunt active 36+18+35 cuvinte și 6 biți pentru h, plus 11 biți pentru selector și 16 pentru urmă. La h=0 avem V=YV₁ și gcd(T,R)=1 deoarece D este simplu. Recuperarea lui V₁ din L,U cere TV₁=U mod R, deg V₁<17. Eliminând și cele 17 cuvinte variabile ale lui V reintroducem la retur o împărțire modulară pe imaginea benzilor.

## Faza și limita transferului liniar

Pentru Tr(λe) formez liniar z=r q(r) U(r²)/λ. Masca nulă omite faza. Dacă z=a+bθ peste GF(64), n=N(z), urma relativă a lui 1/z este b/n. Scriu b=u+vη, n=c+dη peste GF(8). Urma relativă devine (ud+vc)/N(n). Costul de **39 T** cuprinde 15+6 pentru norme, 3 pentru inversa în GF(8), 12 pentru numărător și 3 pentru urmă cu selector. Test exhaustiv pe cele 8.192 de perechi (z,selector).

Pentru d₁=(1+t)X+1+t+2048, d₂=1 obțin D=(X+1)(X+1+t), A=1. Cifrele sunt unități la q inclusiv la t=0. Am refăcut banda din momente pentru toate cele 4.094 de valori t în afara lui 0,1. K(1)=1/t. Dacă P(t)/Q(t) dă acest rezultat și Q nu se anulează nici pe domeniu, nici la 0, atunci tP+Q are 4.094 de zerouri și termen liber nenul. Deci max(deg P+1,deg Q)≥4.094. Suma puterilor 0…4.093 atinge limita polinomială. Un produs de factori afini cu o singură apariție a cifrei variabile urmat de o formă biliniară și citire liniară în corp nu ajunge.

Pe biți, dacă modificările inversei la 0,1 diferă, coeficientul de ordin 12 devine nenul. Altfel 11 coeficienți de ordin 11 rămân nenuli. Rezultă minimum patru straturi AND pentru circuite XOR/AND cu intrare afină. Acesta nu este un prag global de cost T.

## Verificări

[Program](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json). O simulare pe 107.038 de benzi, dintre care 102.400 ponderate, 14 istorice, 530 dirijate și 4.094 din familia de mai sus. Am verificat coeficienții lui D⋆ și U, 438.320.610 decizii și faze, valorile complete la 3.199.340 de rădăcini, 13.786.815.514 perechi semn–intrare și returul curat. Regenerez independent erorile ponderate și verific toate momentele. Măștile sunt o permutare publică a funcționalelor nenule, comună tuturor intrărilor.

Separat pe cuvinte, am refăcut banda, suportul și cele 70 de momente la 134 de cazuri dirijate cu salt, șase exemple R13 și 648 sintetice. Pentru blocuri impare de la 1 la 35 folosesc (dF+qᵉ⁺¹P,qᵉF), cu determinant q²ᵉ⁺¹. Inversa elimină pașii nuli prin q|F, apoi citește blocurile prin ordinul lui P la q. Selecția coerentă a blocurilor, extracția fizică din momente și programarea clasică a măștilor de concurs rămân deschise.

Primitive Apache-2.0 din [R13](../../free_width_arch_13/chair/first_column.py) pentru aritmetica cifrelor, [R13 odd](../../free_width_arch_13/chair/odd.py) pentru referința cu salturi, [R12](../../free_width_arch_12/chair/digit.py) și [R11](../../free_width_arch_11/max_pair24/check.py) pentru norme și semne, [R09](../../free_width_arch_09/chair/terminal_sweep.py) pentru triunghi, [R01](../../free_width_arch_01/chair/pivot.py) pentru simulator și produse, [R10](../../free_width_arch_10/chair/dense_scan.py) pentru martorul ponderat. Reproducerea folosește prefixul CPU impus și comanda `python -I -B ..\guard.py check.py` din directorul alocat.
