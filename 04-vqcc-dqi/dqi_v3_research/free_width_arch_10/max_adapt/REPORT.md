<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două reziduuri în aceeași bandă

**VERIFIED, pe cuvinte.** Toate cele 103.078 de cazuri dau banda de perechi cerută și refac exact cele 70 de momente. Pe cazul ponderat 99.582, indexat de la zero, cu 35 de pași simpli, [prototipul](check.py) folosește **8.511 produse și scalări pe sens**, față de **23.900** la inversarea repetată a sufixelor. Crește numărul de inverse scalare. Cele două calcule s-au executat inclusiv la retur pe acest caz.

| Operații pe cazul 99.582 | Inversări repetate, pe sens | Două reziduuri, dus | Retur |
|---|---:|---:|---:|
| Produse acumulate | 21.450 | 7.583 | 7.583 |
| Scalări în loc | 2.450 | 928 | 928 |
| Inverse scalare | 35 | 148 | 110 |
| Pătrări | 33.068 | 1.186 | 1.186 |
| XOR inclusiv acumulările | 22.394 | 7.702 | 7.702 |

**PROJECTED.** Chiar o parte din etapele separate cere minimum **141.624 T dus-întors** în modelul de mai jos. Bugetul pentru toate operațiile lipsă la pragul 285 B este sub 139.803,425 T în [runda 09](../../free_width_arch_09/RESULTS.md). Câștigul local nu justifică un build.

## Factorul comun transportă date

În GF(4096), la N cuvinte rămase pun n=2⌊N/4⌋ și S=A+zⁿB. Pe locurile lui A scriu U=λA mod zⁿ. Pe primele n−1 poziții din B și o unitate auxiliară țin V=λ=(1+zB) mod zⁿ. Raportul U/V dă A la precizia n.

Pentru două bănci de lungime L, e=ord U, k=e+2, h=2e+2 și J=U/zᵉ, calculez d=V/J mod zᵏ chiar pe primele k locuri din V. Pentru h≤L rămâne o singură convoluție aditivă, folosind în formule V de la intrare și felii cu capătul drept exclus.

    U' = (V + d J)[k:L−e]        V' = J[:L−h]
    Cj = J[L−h:L−e]              Cv = V[L−e:L]
    [U | V] → [0ᵉ d U' | V' Cj Cv]

La retur V' și Cj redau J. Anulez produsul din coadă și înmulțesc d cu J modulo zᵏ. Cei e coeficienți Cv sunt obligatorii la salt.

Fie r lungimea blocurilor complete, δ=n−r. Cer U_final=0 la precizia δ. Dacă începe un salt incomplet cu reziduu local nenul, anulez încercarea și refac pasul pe r locuri. Am taxat și încercarea abandonată. Dacă primul bloc depășește n, inversez direct J pe N−e poziții pentru un singur bloc. Un sufix nul oprește calculul. Returul recitește toate deciziile din bandă. Blocul începe cu exact e zerouri și d₀≠0, deci un salt incomplet are reziduu local nenul exact când următorul d₀ este în fereastră.

## Revenirea la o singură serie

Produsul cronologic al matricelor [[d,zᵏ],[zᵉ,0]] are prima coloană (F,p), primul rând (F,z²G) și determinant zʳ. Avem FA=p mod zⁿ. Scriu χ=λ/F mod zⁿ.

Parcurg blocurile invers. Dacă (a,b) este coloana sufixului deja parcurs, noua coloană este (D,zᵉa), unde D=da+zᵏb. La început reziduurile sunt (χp,χF). Eliminarea fiecărui bloc lasă exact coloana sufixului scalată, în ordine inversată, la precizia redusă. Prin urmare J=χa mod z^(L−e) și V=χD mod zᴸ. V_final dă χ[:δ]. **Cj furnizează următoarele k valori printr-un triunghi cu a, apoi Cv următoarele e cu D.** Suprascriu blocurile citite cu coloana sufixului și cuvintele C cu χ. La retur ordinul rândului secund redă e.

Cu E=zⁿ B[n−1:] avem 1+zB=(Fχ mod zⁿ)+E. Calculez întâi partea de sus a primei relații de mai jos. Ultima corecție păstrează gradele originale și folosește un acumulator readus la zero. Jos, F² permite două triunghiuri pe parități.

    z F B = F²χ + F + F E + F (Fχ)_{≥n}
    w = (FA+p)/zⁿ = z^(−n) p mod F
    X = F B + w
    R_următor = z^δ F X / (1 + z^(δ+2) G X)

Avem deg w<deg F și F₀≠0. Pentru f=deg F reduc p modulo F păstrând câtul. O deplasare cu f transformă v în (Fa)[f:2f] pentru a=v/F mod zᶠ, prin două triunghiuri. Fac separat restul deplasării, adun w și desfac calculul pe p. La f=0, w=0. Refac banda din (F,p), o transform în (F,G), apoi o refac din nou. Formula pentru R rezultă din U=z^δ X și FV+z²GU=1 în coordonatele nescalate.

Rămâne o inversare la despărțire. Scriu G=zʲg cu g unitate, t=gX și a=δ+2+j. În 1+zᵃt aplic exponenții 3, 5 și 17. Produsul 255 dă inversa la precizia necesară fiindcă (1+zᵃt)²⁵⁶=1 mod z^(a+N−n). Fiecare strat k=2,4,16 execută descrescător t ← t + z^(a(k−1))tᵏ + z^(ak)tᵏ⁺¹. La retur inversez ordinea straturilor și a indicilor. Împart t la g și înmulțesc cu F. Același procedeu normalizat la a=1 dă martorul cu inversări repetate.

## Cost local și limită condiționată

La l=L−h>0, ieșirile de adunat sunt Σᵢ d[k−1−i] J[1+t+i], 0≤t<l. Interpolez transpus în u=l+k−1 puncte. Cu Vᵢⱼ=αⱼⁱ, înmulțesc fiecare coordonată din V⁻¹J[1:L−e] cu evaluarea lui d inversat și aplic primele l rânduri din V. Identitatea Vₜⱼ Vᵢⱼ=Vₜ₊ᵢ,ⱼ dovedește formula. Produsele bilineare trebuie să separe toate u coordonatele lui J, deoarece monomii din d pot selecta fiecare poziție. Rangul generic este exact u. Am verificat fiecare pereche de vectori de bază pentru fiecare formă întâlnită. Pe martor rezultă **386 de produse** față de cele **716** din contorul direct al cozilor. Cele patru parcurgeri ale sintezei și proiecția lui w costă împreună 3.360 produse și scalări pe sens.

Pentru limita condiționată cer fiecare etapă separat, pe operanzi generici, fără rezultate neliniare reutilizate între etape. Fiecare operație neliniară furnizează cel mult un cuvânt și costă minimum 42 T în model. Dacă două alegeri ale controlului dau hărți liniare ale datelor a căror diferență are rang d, diferența elimină dependența liniară inițială și cere 12d dimensiuni binare noi.

Cu m=n/2, b=N−n și A=m(m−1)/2, însumez pe cele șase despărțiri n=34,18,8,4,2,2 ale martorului.

- 2A pentru cozile dJ prin variația lui d₀ și 4A pentru cozile celor patru parcurgeri ale sintezei prin variația lui d₁.
- n−1 la intrare comparând λ=1 cu 1+z, încă n−1 la reunire pentru χ₁,…,χₙ₋₁ variind F₀ cu F=F₀+zᵐ.
- 8m pentru proiecție când f=m. Două deplasări și inversele lor cer câte două triunghiuri. Variația diagonalei dă rang plin.
- b pentru triunghiul final cu F și 2b la m≥2 pentru intrarea și ieșirea din baza g, tot prin variația diagonalei.

Rezultă 1.686 cuvinte pe sens. Fuziunea etapelor, corelațiile dintre rândurile reale sau operațiile pe biți pot schimba limita.

## Verificare

| Lot | Intrări | Opriri înainte de 35 | Reluări | Produse și scalări pe sens |
|---|---:|---:|---:|---:|
| Istoric | 14 | 14 | 0 | 117.508 |
| Dirijat | 664 | 618 | 25 | 3.055.366 |
| Ponderat | 102.400 | 99.582 | 61 | 855.682.726 |

Pe lotul ponderat, lungimile blocurilor reale dau 2.438.128.885 de produse și scalări pe sens pentru inversările repetate. Acesta este un calcul din lungimi. Am rulat comparatorul integral pe martorul 99.582. În programul cu două reziduuri, șase salturi ponderate au cerut inversarea directă a unei unități de lungime 3 sau 5.

Din perechea `D*, P*` mapată numai pentru citire am reconstruit S prin împărțire la ordinul 70 în ordinea inversată. SHA-256 pentru S, S refăcut și bandă coincid cu [referința](../../free_width_arch_09/receipts/double35.json). Am comparat și fiecare bandă cu extracția independentă după retur. [idle35.form](../../free_width_arch_09/chair/idle35.py) dă `D*, P*` exacte pe toate intrările. Numai 55 de cazuri dirijate au salturile acceptate de circuitul idle35. Lotul dirijat atinge 35 de grade. Toate intrările ponderate sunt compatibile, cu 731 de salturi de două grade.

[Recipisa](receipt.json) include costurile dinamice și numără separat aparițiile pătrării. Referințele și copiile NumPy sunt în afara contorului. Starea algebrică folosește 70 de cuvinte, două unități pentru λ și sinteză și un acumulator la corecție. Rutarea coerentă, porțile de câmp, curățarea auxiliarilor fizici, semnele HMR, vârful Q și scanarea au cost necunoscut. [Predare](handoff.json) cu build=false și net_saving=null.

Reproducere din max_adapt cu prefixul CPU impus și `python -I -B ..\guard.py check.py`.

