<!-- SPDX-License-Identifier: Apache-2.0 -->
# Din 70 de momente direct în `D*` și `P*`

**VERIFIED pe cuvinte.** [Programul](check.py) reconstruiește perechea în scara exactă din [referință](../../free_width_arch_09/chair/REVERSAL.md) și reface toate cele 70 de momente pe 102.400 de probe ponderate, 664 dirijate și 14 istorice. Nu apare o bandă de câturi. Între perechile de polinoame trece un singur bloc la un moment dat. Vârful logic măsurat este de **74 de cuvinte**, adică 888 de biți înaintea spațiului de lucru al porților.

**PROJECTED.** Ținta de 120.000 T dus-întors rămâne deschisă. Cu transferurile și cele două înmulțiri prin F izolate, limita inferioară este **134.484 T**, chiar optimizând toate tăieturile în modelul generic de mai jos. La 889 Q rămâne un singur fir după datele variantei principale. Nu am tarifat porțile de câmp, selecția coerentă, curățarea ori semnele HMR. [Recipisă](receipt.json) · [Predare](handoff.json) · build=false, net_saving=null.

## Cuplarea celor două jumătăți

Pentru seria S la precizia 2n, folosesc [blocul de grad h](../../free_width_arch_09/chair/RECIPROCAL.md) cu d de lungime h+1. Produsul primelor blocuri complete, de grad total m, este

    M(d,h) = [[d, z^(h+1)], [z^(h−1), 0]]
    T = M₁ … Mⱼ = [[F, z²G], [p, z²q]],   det T = z^(2m).

Dacă R este continuarea, S=(p+z²qR)/(F+z²GR). Scriu S=A+z^(2m)B și f=deg F. Pentru m>0 rezultă

    w = (FA+p)/z^(2m) = z^(−2m) p mod F,    deg w < f
    E = w + FB = (FS+p)/z^(2m)
    R = F E / (1 + z²G E).

La m=0 trec S direct. La f=0, w este nul. Altfel pun temporar în p restul după împărțirea la F și câtul păstrat. Pe rest fac deplasări de cel mult f poziții. Pentru o deplasare t, u=(rest/F) mod zᵗ, iar restul nou este (rest+F u)/zᵗ. Un triunghi inferior, o adunare în mijloc și un triunghi superior în ordine inversată încap în aceleași f locuri. După folosirea lui w refac p. Inclusiv gradele deficitare sunt taxate.

Rezolv întâi 2k momente. Dacă ajung numai la m<k, pun δ=k−m. La precizia 2δ, R începe cu cel puțin δ zerouri, deci și E. Astfel R=F(w+FB) mod z^(2δ). Refac cele 2δ cuvinte ale lui B prin două împărțiri triunghiulare și adunarea lui w. Extind E în aceleași locuri, apoi schimb (F,p) în (F,G). Pentru G=zᵉg transform x=gE în x/(1+zᵃx), a=e+2, apoi împart la g și înmulțesc prin F. Cele trei straturi triunghiulare cu exponenți 3, 5 și 17 din [calculul anterior](../../free_width_arch_10/max_adapt/REPORT.md) dau puterea 255 a unității 1+zᵃx. Precizia este sub 256a. Am contorizat fiecare strat. Există o singură coadă vie.

Dacă δ>0 și următorul bloc încape, ordinul lui R dă h=1+ord R>δ. Îl adaug în stânga înainte de apelul din dreapta. La oprire păstrez R incomplet. Într-un apel de lungime 2n, datele sunt (0^(n−m), F) și (R[n−m:], p). Primul nenul al primului rând redă m. La rădăcină R este nul. Inversez ordinea coeficienților lui F și p și completez la stânga până la 36 și 35 de poziții. Obțin direct `D*` și `P*`.

## Transferul fără bandă

Dintr-o pereche (dA+z^(h+1)B, z^(h−1)A) citesc h din rândul secund. Împart primul rând la A modulo z^(h+1) pentru d și anulez partea înaltă a lui dA pentru B. Aplic imediat același bloc perechii destinatare. Cu destinatarul inițial (1,0) inversez ordinea blocurilor. Identitatea M diag(z²,1)=diag(z²,1) Mᵀ schimbă astfel (F,p) și (F,G).

La reunire transfer din (F,G) în perechea (F₂,p₂) a jumătății a doua. La retur pornesc exclusiv din `(D*,P*)` și transfer până la primul grad t≥k sau până la epuizare. Numai t>k cere desfacerea ultimului salt din stânga. La t<k nu există apel în dreapta. Nu păstrez deciziile de la dus.

Frunzele au cel mult cinci grade. Inversarea directă a unei unități în frunză are cel mult zece cuvinte. Blocurile care trec strict peste o tăietură au contor separat. În lotul ponderat apar 191 traversări din 731 de salturi duble. Lotul dirijat acoperă toate gradele 1…35. La traversare inversarea locală ajunge la 33 de cuvinte pe probele ponderate și la 51 în lotul dirijat.

## Contoare și spațiu

Pe proba ponderată 99.582, indexată de la zero, am executat ambele metode de produs în ambele sensuri. Contorul inversărilor scalare include restaurarea divizorilor.

| Variantă | Produse și scalări pe sens | Inverse dus | Inverse retur | Cuvinte |
|---|---:|---:|---:|---:|
| Directă, tăietură 19+16 | 11.255 | 353 | 457 | 74 |
| Aceeași, cu interpolare | 7.129 | 353 | 457 | 74 |
| Mai îngustă, cu interpolare, 21+14 | 7.914 | 433 | 537 | 73 |

Pentru yⱼ += Σᵢ xᵢ aᵢ₊ⱼ, aleg Vᵢₜ=αₜⁱ în dimensiunea len(x)+len(y)−1. Evaluez x, înmulțesc punctual cu V⁻¹a și aplic primele len(y) rânduri din V. Identitatea Vᵢₜ Vⱼₜ=Vᵢ₊ⱼ,ₜ dă exact banda dorită. Folosesc asta între cele două triunghiuri mai mici ale fiecărei înmulțiri sau împărțiri. Costul transformărilor liniare pe biți rămâne deschis. În varianta de 7.129, proiecția cere 1.504 produse și scalări, reunirea 1.502 și schimbarea (F,p) în (F,G) încă 926.

Programarea dinamică alege tăieturile după costul cu interpolare pentru pași simpli și grade complete. Sunt 70 de cuvinte utile, maximum două unități pentru jumătățile stângi suspendate și maximum două pentru transferul activ. În varianta îngustă, la a doua coborâre spre dreapta impun n≤3. Când inversez acea pereche, una dintre perechi are grad cel mult unu și o unitate implicită. Desfacerea precedă adăugarea, deci unitatea se eliberează la timp. Varianta îngustă și interpolarea au fost executate separat pe martor. Loturile complete rulează aritmetica directă a variantei principale, cu numărul de produse interpolate calculat și separat din dimensiuni.

## Două limite condiționate

**Pe date reale.** Pe primele 1.536 de probe ponderate de grad 35 cu pași simpli și grade complete la tăieturi, măsor rangul binar pentru 320 de tranziții locale. X conține intrarea schimbată, C controalele de câmp citite, Y ieșirea. Diferența rang[1,C,X,Y]−rang[1,C,X] numără dimensiunile noi. La retur schimb X și Y. Transferul între două perechi este măsurat ca o singură operație, inclusiv desfacerea și adăugarea. Rezultă 3.329 și 3.328 primitive de maximum 12 dimensiuni, adică **279.594 T** la minimum 42 T pe primitivă. Numai schimbarea (F,p) în (F,G) și reunirea cer împreună 3.758 de primitive în ambele sensuri, adică 157.836 T.

**Orice arbore, pe porturi generice.** La un transfer cu j grade rămase în sursă și r grade în destinație, singurele blocuri schimbate sunt

    (A d + z²B, V)  ↔  (B, U d + z²V),     d = u+vz.

A și U rămân accesibile. Dacă j+r>0, apar j+r+2 cuvinte noi în fiecare sens. Într-o relație afină binară între cele două stări, variez d întâi printr-o constantă, apoi prin z. Variind independent A și U, diferențele lor acoperă toți coeficienții, chiar cu termen constant impus nenul. Astfel formele pe produsele Ad și Ud se anulează separat pe toate pozițiile. Rămân numai relațiile triviale. Pentru o parte vidă, polinomul ei este 1 și argumentul pe cealaltă elimină produsul, apoi variația lui d elimină forma rămasă. Două părți vide costă zero.

Fie J(1)=0, J(n)=n(n+1) pentru n≥2, costul întoarcerii tuturor blocurilor. Adăugările unei frunze costă C(n)=(n−1)(n+4)/2. Cele două înmulțiri separate prin F cer fiecare 2r cuvinte prin variația diagonalei. Permit orice frunză, fără limită de lățime, și ignor integral proiecția, schimbările de bază, straturile de puteri și pregătirea cifrelor. Minimul pe sens este

    L(n) = min{ C(n)+J(n), min_{k+r=n} [L(k)+L(r)+J(k)+k(n+1)+4r] }.
    L(35) = 1.601,    2 × 42 × L(35) = 134.484 T.

Ambele limite presupun etape locale fără rezultate neliniare transportate între ele. A doua cere și operanzi generici independenți. Dacă taxez o singură acțiune a lui F pe coadă, limita devine 109.788 T. Un pas următor ar trebui să cupleze ambele acțiuni cu transferul sau să evite transferul. Cei 109.788 T sunt o limită relaxată.

Reproducere în directorul alocat, cu prefixul CPU din mandat și `python -I -B ..\guard.py check.py`.
Intrările sunt reconstruite prin împărțire independentă din cele două hărți numai pentru citire. SHA-256 pentru momentele inițiale și refăcute coincide cu [double35](../../free_width_arch_09/receipts/double35.json), iar pentru toate perechile cu [max_adapt](../../free_width_arch_10/max_adapt/receipt.json).
