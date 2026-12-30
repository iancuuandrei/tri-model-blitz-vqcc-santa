<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cum păstrăm informația lui N

## VERIFIED · De ce nu este sigur să înlocuim pur și simplu b cuvinte

Testez h=128,256,512,1024 și b=32,16,8,4. În notația din [derivare](DERIVATION.md), transferul \(T\mapsto Z\) este triunghiular superior, cu diagonala \(d_0^h\ne0\). Pentru D dat, rangul lui Z coincide cu rangul lui T. Pe o mulțime fixă de rădăcini, notez
\[
 R_s(x)=\sum_{j\ge0} R_{j+hs}x^j,\qquad
 T_s=\sum_x w_x R_s(x).
\]
Înlocuirea coeficienților de grad mic ai lui N cu Z păstrează în celelalte locuri cele \(35-b\) valori de grad mare ale lui N. La D dat acestea sunt echivalente printr-o schimbare triunghiulară inversabilă cu momentele \(s_0,\ldots,s_{34-b}\) ale lui \(n/d\). Testul de rang este astfel testul coloanelor de evaluare ale funcțiilor \(R_s\) și ale primelor \(35-b\) monomuri.

[Testul de rang](rank35.cpp) a acoperit toate cele 102.400 de suporturi ponderate pentru fiecare mărime. Cu 32 de proiecții au fost patru scăderi de rang înainte de adăugarea celorlalte trei cuvinte. Cu opt proiecții, chiar completarea a pierdut o dimensiune pe un suport. Nu înseamnă că acea intrare a generat o eroare în #76. O scădere a rangului arată că lipsesc informații pentru o inversă la D fixat și sarcini arbitrare.

[Construcția](completion35.py) alege 34 de puncte. O combinație nenulă din stânga, nulă pe coloanele lor, se testează pe restul punctelor. Un al 35-lea zero asigură rang cel mult 34. Martorii au rang exact 34. Pe dreapta variez amplitudinile de-a lungul nucleului în coordonate \(w_x=xU(x)e_x\) și păstrez numai suporturi complete cu amplitudini nenule. Pentru fiecare pereche din [recipisă](../receipts/completion.json) recalculez cele 70 de momente, execut modelul inițial S1/S2 și cer egalitatea exactă a lui D, inclusiv scara nativă. Verific independent identitatea pe coeficienți și toate valorile Z. Cele două intrări au N diferit și exact același D, Z și aceleași cuvinte păstrate din N.

Această coliziune privește o hartă locală pe D,N cu celelalte 13 fire considerate spectatori. Nu am cerut ca stările produse în acele 13 fire de două istorii complete să coincidă. Nu extind rezultatul la o variantă care citește acele fire sau care păstrează alte cuvinte.

## VERIFIED · Două adunări în registre ocupate, cu anularea termenilor vechi

Folosesc liniaritatea \(Z(N)=Z(L)+Z(R')\), unde L și R' sunt restricțiile lui N la 17 și respectiv 18 cuvinte, completate cu zerouri în pozițiile celeilalte părți. Pentru \(b\le16\) aleg primele b cuvinte a din L și primele b cuvinte c din R'.

1. Pe partea dreaptă execut \(c\gets c+a+Z(L)\), evaluez faza și refac c prin aceeași adunare.
2. Pe partea stângă execut \(a\gets a+c+Z(R')\), evaluez faza și refac a.

Fiecare adunare este o involuție. Operandul de date al proiecției este disjunct de țintă. Observația \(\Phi(v)=\operatorname{Tr}\sum v_s H_s^h\) este liniară pe biți. Suma celor două observații este \(\Phi(Z(N))\), deoarece a+c apare de două ori. Nu trebuie aleasă vreo extensie de rang complet a lui Z. Identitatea rămâne valabilă și dacă toate coordonatele lui Z sunt nule.

[dual35.py](dual35.py) produce cele două stări de intrare prin aritmetică pe cuvinte folosind numai perechea D,N și masca. Testul verifică toate cuvintele la cele două granițe și revenirea ambelor adunări. La fiecare graniță introduce în simulator starea calculată, fără cost atribuit adunării. În interiorul fiecărei evaluări sunt simulate toate porțile de calcul, semnele HMR, faza și restaurarea. Nu este o simulare integrală a celor patru adunări. Semnele eventualelor lor porți rămân de calculat.

## VERIFIED · Starea păstrată între evaluări

Pentru a doua evaluare se poate reface reciproca normalizată sau păstra. Cele 13 fire exterioare rămân ocupate în ambele situații. În varianta cu păstrare, între evaluări la D se văd primele b cuvinte în coordonatele reciprocei și un cuvânt suplimentar \(u=1/d_0\). Sunt libere 12 fire. În varianta cu refacere, D este complet restaurat și rămân 24 de fire libere. Cele 24 de fire sunt folosite la vârf în ambele variante.

| Proiecții | T cu refacere | T cu păstrare | Perechi semn–intrare cu păstrare | Erori la omiterea unei adunări liniare |
|---:|---:|---:|---:|---:|
| 4 | 1.124 | 688 | 14.833.728 | 51.517 |
| 8 | 3.796 | 2.192 | 24.722.880 | 51.384 |
| 16 | 12.364 | 6.812 | 44.501.184 | 51.706 |

Au trecut toate cele 103.004 intrări admise în amonte și încă opt intrări construite din cele patru perechi de coliziune. [Rezultatele celor șase rulări](../receipts/dual.json) au aceeași amprentă a fazei. Aceste măsurători privesc cele două evaluări ale fazei. Calculul lui Z(L) și Z(R') și costul modificării sau refacerii lor nu sunt incluse.

## PROJECTED · Ce rămâne la 889 Q

Pentru 290 B întregul bloc trebuie să coste sub 115.651,144 T în ipoteza celorlalte etape și a penalizării neschimbate. Cu b=16 rămân sub 103.287,144 T pentru toate adunările dacă refacem reciproca și sub 108.839,144 T dacă o păstrăm. Al doilea prag presupune acces la funcțiile lui D și în baza modificată. Niciunul dintre aceste plafoane nu garantează că există o realizare la acel cost.
