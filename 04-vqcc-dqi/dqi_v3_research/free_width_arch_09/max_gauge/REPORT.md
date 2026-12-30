<!-- SPDX-License-Identifier: Apache-2.0 -->
# max_gauge · Reziduul Y = EC

**VERIFIED.** De la (1,S) la (D,K) și retur fără nicio conversie B↔R. Pe 102.400 de probe ponderate, 14 istorice și 664 dirijate s-au refăcut toate cuvintele și selecțiile. Amprentele reprezentantului pentru Chien coincid cu runda 07. Din 1.340.014 ferestre, 1.104.451 au avut doi pași obișnuiți, 274 un salt de doi cu e=0, 100.551 au avut Δ=0 și 134.738 grad incomplet. Pe 806 traiectorii am comparat fiecare tăietură cu referința E completă. **PROJECTED.** Programul pe benzi este prea scump pentru build.

## Pasul și inversa

Lucrez în z crescător. La gradul m, fie n=70−2m, a=A₀, e=E₀ și

    C = (1 + z² B E)/A,    Γ = E/C,    Y = E C.

Dacă (A,B,E) devine (cA,B/c,cE), atunci C devine C/c și Y rămâne fix. La intrare Y=S. Unitatea C face ca primul nenul din Y să fie exact cel din E. La tăietura k, cu h=k−m, transport (0ʰ,A), (Y[h:2h],B), Y[2h:] în 71 de cuvinte. Primele h poziții din Y sunt chiar zerourile mutate. Primul nenul din primul rând dă h. La retur nu citesc eticheta de la dus.

Din AC+z²BE=1 rezultă Γ=(A²+z⁴B²Γ²)Y. Prin urmare **Γ[:4]=(A²Y)[:4] și g=Y[:2]**. Pentru Δ≠0 calculez H ca în [pasul de două grade](../../free_width_arch_08/chair/DOUA_GRADE.md), α=a²Hg, L=α[:2], D=HA+z²LB și Q=gA+z²e²B. Sub scara c, H devine H/c², α și g rămân fixe, iar ieșirea devine (D/c,cQ,Y′). Nu normalizez rândurile după pas.

    z⁴ E′ = H E + L C,         z² C′ = g E + e² C
    E = z² e² E′ + L C′,       C = z² g E′ + H C′.

Prima linie dă exact transformarea cerută pentru Γ′. A doua rezultă din e²H+Lg=z². Fie P=A/a, F=aB, U=E/a, V=aC, p=Y₀ și R=U+pV. Aici R este doar o serie auxiliară locală. R₀=0. Înmulțind primele două relații și folosind L=α[:2] obțin

    z⁴ Y′ = Y + (α₀+zα₁) (R/z)² + (α₂+zα₃) U².

Pentru i=2,…,n/2−1 adun la perechea Y[2i:2i+2] pătratul pe componente al lui

    (√α₀, √α₁) Rᵢ₊₁ + (√α₂, √α₃) Uᵢ .

Rădăcina și pătratul sunt liniare peste GF(2). La p=0 rezultă R=U. Nicio inversă a lui e sau a matricei de două coloane. Pentru r=n/2 ajung Y[:r+1], A[:r], B[:r−2] în corecție, când r>2. Într-adevăr,

    U = P Y + z² F U²,       V = P V² + z² F Y,       V₀=1.

La ordinul r, termenii cu Pᵣ și Fᵣ₋₂ se anulează în Uᵣ+pVᵣ. Calculez direct seriile E,C prin relațiile echivalente nescalate. O singură inversă scalară 1/a fixează C₀. Nu împart succesiv coeficienții cozii. La m=9 lungimea 27 este necesară pentru această corecție. Cu A=1+z⁹, B=1 și restul lui Y zero, schimbarea lui Y₂₆ din 0 în 1 modifică ultima pereche a corecției cu (1,0) pentru prefixul (1,0,1,0) și cu (0,1) pentru (0,1,1,0). Sunt martori algebrici locali.

**Inversa independentă** recuperează A,B,H,g,L din D,Q în scările efective. Reface C′ până la r coeficienți și E′ până la r−2 folosind aceleași relații triunghiulare. Apoi

    Y = z⁴ Y′ + H L C′² + z⁴ g e² E′².

Chiar la n=4, C′₀=1/D₀ și C′₁=D₁/D₀² ajung pentru cele patru poziții consumate. Alegerea perechii la retur cere grad k+2 și vechiul A₀ reconstruit nenul.

La prefix, grad incomplet sau Δ=0 folosesc saltul admis h, cu G inversa lui (A²Y)/zʰ⁻¹ modulo zʰ⁺¹. Pentru că ord(E)=h−1, termenul de corecție din A²Y=AE+z²ABE² începe cel mai devreme la 2h. Deci G este câtul canonic. În cele 52.239 de ferestre cu Δ=0 și e≠0 se poate avansa un grad. Cu D=GA+zʰ⁺¹B și Q=zʰ⁻¹A,

    z²ʰ Y′ = Y + G E²/zʰ⁻¹,    Y = z²ʰ Y′ + zʰ⁻¹ G C′².

La retur h=1+ord(Q). La ieșire convertesc din aranjamentul cu grad în rânduri și aplic [involuția terminală](../../free_width_arch_06/chair/involution.py). În X, D_terminal=FₘA_X păstrează scara și produsul (∂D_terminal/∂X)B_X rămâne invariant. Se transmit numai D_terminal și K. Evit transpunerea de câturi cu rest final presupus 1. Inversarea ponderată terminală rămâne de plătit.

## Costul variantei pe benzi

Păstrez datele la locul lor în timpul corecției. O bandă i=l…b satisface b+1<2l. Încep cu b=n/2−1, aleg l=⌊(b+1)/2⌋+1, apoi b=l−1. Pe prefixul de lungime b+2, disjunct de ținte, execut următoarele operații.

1. Înmulțesc prin P cu diagonală 1 în ordine descrescătoare și adun z²FU² în ordine crescătoare. Am U. Aplic celor două ținte termenul cu Uᵢ.
2. Înmulțesc prin J=P+z²pF și rezolv triunghiul cu P pe pozițiile de la 1 în sus. Identitatea PR=JU+p permite păstrarea lui p la poziția 0. Aplic termenul cu Rᵢ₊₁.
3. Desfac cele două schimbări de coordonate. La retur refac mai întâi Y[:4] din HL C′² și vizitez benzile invers.

**VERIFIED, pe cuvinte.** Am comparat programul pe benzi și inversa sa cu transformarea directă pe 2.870 de perechi izolate, inclusiv toate cele 274 de salturi selectate. Separat, pe ambele ramuri au trecut toate cele 4.095 de scări reciproce nenule, plus 4.095 de cazuri cu Δ=0 și e≠0 pentru pasul de rezervă. Martorul pentru citire simultană folosește primele 2.048 de intrări ponderate cu pereche validă la 9. Rangul afin binar al celor 71 de cuvinte este 852. Împreună cu U[2:26] și R[3:27] devine 1.428. Toți cei 576 de biți noi sunt independenți modulo intrare. Păstrând intrarea accesibilă afin, chiar patru dintre cele 48 de cuvinte cer 900 de fire. Limita privește doar citirea afină simultană. Benzile modifică temporar prefixul și evită această cerință.

**PROJECTED.** Pentru cele 13 treceri valide în ambele sensuri, programul direct din cod folosește 30.944 produse de câmp doar pe cozi, adică 1.299.648 T la 42 T/produs. Sunt incluse 1.248 de produse pentru scrierea corecțiilor. Pentru un triunghi cu t poziții și d coeficienți tarifez suma lui t−i pentru 1≤i<min(t,d). La z²FU² tarifez câte un produs pe termen care încape. Număr și restaurarea prefixului. Consider gratuite pregătirea și disponibilitatea coeficienților P,F,J,√α. Acesta este prețul programului direct, fără pretenție de minim pentru alte factorizări. Lipsesc porțile de actualizare a rândurilor, prefixul nou, controlul, excepțiile, ieșirea, curățarea, HMR, faza și vârful global. Nu transfer prețul vechiului prefix asupra celui nou. **build=false, net_saving=null.**

Reproducere din directorul alocat cu prefixul impus și `python -I -B ..\guard.py check.py`. [Cod](check.py) · [Rezultate](receipt.json) · [Predare](handoff.json)
