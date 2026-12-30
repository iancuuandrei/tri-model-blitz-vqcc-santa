<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două orbite multiplicative complete cer cel puțin 42 de produse

**VERIFIED, demonstrație cu enumerare finită.** Consider produsul obișnuit din corpul $K$ cu 4.096 elemente, scris în baza binară a probei. Aleg un subgrup multiplicativ de ordin 13 care acționează netrivial pe fiecare dintre cele trei spații. Dacă o descompunere binară conține două orbite complete ale acestei acțiuni, atunci ea are cel puțin 42 de termeni. Ceilalți termeni pot fi aleși oricum, chiar și asimetric. Concluzia privește doar această familie. Rămân în afara ei căutările fără două orbite complete, circuitele cu produse amestecate și schimbările între apeluri.

## Mai întâi excluderea a trei orbite

Identific formele liniare cu urme, prin împerecherea nedegenerată $\mathrm{Tr}(xy)$. Fie $g=2$ în baza definită de polinomul 0x1053, iar $\zeta=g^{315}$. Verificatorul controlează că $g$ are ordinul 4.095. Pentru fiecare raport $r=1,\ldots,11$ consider

$$
O(A,B,C)=\sum_{k=0}^{12}\zeta^{-(1+r)k}C\,
  \mathrm{Tr}(A\zeta^k x)\,\mathrm{Tr}(B\zeta^{rk}y).
$$

Orice astfel de orbită are 13 porți. Permutarea celor trei argumente în forma trilineară $\mathrm{Tr}(xyz)$ și schimbarea generatorului reduc raporturile la reprezentanții $1,2,3$. Cele două rapoarte excluse, zero și minus unu, lasă invariant unul dintre cele trei spații și nu sunt folosite.

Prin dezvoltarea urmelor supraviețuiesc exact perechile $(i,j)$ cu $2^i+r2^j\equiv 1+r\pmod{13}$. Puterile lui doi parcurg toate cele 12 clase nenule, deci rămân 11 coordonate. Coeficienții sunt $C A^{2^i}B^{2^j}$. Ținta este 1 pe $(0,0)$ și 0 pe celelalte zece coordonate. Aceste monomuri sunt independente ca funcții cu valori în $K$, deoarece gradul în fiecare variabilă este mai mic decât cardinalul corpului.

Scalând separat cele două intrări, readuc primul termen la $A=B=1$. Factorul global se absoarbe în ieșiri. Pentru celelalte orbite, rotația internă permite $A=g^a$ cu $0\le a<315$, iar $B=g^b$ are 4.095 de opțiuni. Elimin prima coloană constantă prin împărțirea fiecărei coloane la prima sa coordonată nedorită, apoi adun 1 la toate coordonatele. Rămân nouă valori nedorite și valoarea utilă. După normalizare prin prima valoare nedorită nenulă, o soluție cu trei orbite cere două liste de nouă valori egale, dar coordonate utile diferite. Un vector nedorit nul cu coordonată utilă nenulă ar oferi deja o soluție cu două orbite.

[Enumerarea C++](orbit13.cpp) sortează vectorii întregi, fără amprente trunchiate. [Verificarea Python](orbit13.py) controlează toate cele 144 de perechi de bază pentru fiecare din cele 11 acțiuni pe o orbită probă. [Rezultatul](../receipts/orbit13.json) dă, pentru fiecare reprezentant, 1.289.925 de candidați, o singură coloană cu proiecție nulă, 1.285.818 semnături nenule distincte și 4.130 de perechi cu aceeași semnătură. Nicio coliziune nu distinge coordonata utilă. Nici soluția cu două orbite nu apare.

## De ce nici un rest arbitrar de 15 porți nu ajunge

Scad din înmulțire două orbite ale aceleiași acțiuni. Restul $R$ este nenul prin primul test. El este echivariant. Cum 2 generează grupul multiplicativ modulo 13, prin aplicarea separată a unor puteri Frobenius în cele trei spații ajung la

$$R(\zeta x,\zeta y)=\zeta R(x,y).$$

Schimbările sunt liniare inversabile peste corpul binar. Gradul minimal al lui $\zeta$ este 12. Orice orbită nenulă a lui $x$ generează întregul spațiu, deci $x\mapsto R(x,\cdot)$ este injectivă. Dacă restul s-ar scrie cu cel mult 15 produse, evaluarea primelor forme liniare ar da un cod binar de dimensiune 12 și lungime cel mult 15. Pentru distanță minimă cel puțin trei, bilele de rază unu ar fi disjuncte. Chiar la lungime 15 ele conțin $2^{12}\cdot16>2^{15}$ cuvinte, o contradicție. Există deci o secțiune de rang cel mult doi. Prin rescalarea primei intrări o aduc la $x=1$.

Scriu $L(y)=R(1,y)$. Din $\sum_k\zeta^k=0$ rezultă

$$0=\sum_{k=0}^{12}\zeta^k L(\zeta^{-k}y).$$

Dacă $L(y)=\sum_i u_i\mathrm{Tr}(v_i y)$, condiția este tocmai $\sum_i u_iv_i=0$, excluzând rangul unu. În rang doi, scalări în a doua intrare și în rezultat dau forma
$$L_a(y)=\mathrm{Tr}(y)+a^{-1}\mathrm{Tr}(ay),\quad a\notin\{0,1\}.$$
Cele 4.094 de valori se reduc la 64 de clase. Schimbarea bazei celor două forme de urmă induce substituțiile $a\mapsto 1/a$ și $a\mapsto 1+a$. Conjugarea Frobenius induce $a\mapsto a^2$. Aceste operații păstrează rangurile și acțiunea grupului. Cele 13 secțiuni $R(\zeta^k,\cdot)$ sunt determinate de $L_a$ și dau toate secțiunile prin liniaritate.

Pentru $t$ produse fiecare formă binară nenulă de pe prima intrare este activă pe 2.048 de cuvinte. Rezultă inegalitatea

$$\sum_x \mathrm{rang}_{\mathbb F_2} R(x,\cdot)\le 2.048\,t.$$

[Verificatorul](slices13.py) construiește matricele efective, verifică relația de sumă și folosește un reprezentant din fiecare orbită de intrări. [Rezultatul](../receipts/slices13.json) are un minim de 26.624, iar următoarea clasă începe la 32.760. Bugetul pentru 15 porți este 30.720. Singura clasă rămasă are 36 de reprezentanți și conține $a=\zeta$. Pentru ea iau $u=2567$ cu $\mathrm{Tr}(u\zeta^{-k})=1$ exact la $k=0,12$. Prin urmare

$$\sum_{k=0}^{12}\zeta^k\mathrm{Tr}(u\zeta^{-k}x)\mathrm{Tr}(\zeta^{-k}y)$$

are la $x=1$ tocmai secțiunea $L_\zeta$ și este echivariantă. Identitatea pe toate intrările rezultă din generarea spațiului de către orbită. Inversând schimbările de coordonate, restul este el însuși o singură orbită de 13 produse pentru acțiunea inițială. Ar rezulta o soluție cu trei orbite, respinsă mai sus.

**Limita exactă a demonstrației.** Nu am exclus rangurile 39, 40 sau 41 în afara familiei cu două orbite ale aceleiași acțiuni. Nu am proiectat vreo scădere a scorului din această excludere.

## Extindere la produsul dublu

**PROJECTED.** Pentru $(xy,x^2y)$, un certificat cu 52 de produse în loc de 62 ar retrage 7.200 de porți în 720 de apeluri. Fără taxe suplimentare, la aceleași condiții și zero erori observate, ar da circa 299,453 B pe reperul inițial. Nu am găsit acest certificat.

**VERIFIED, familia cu patru orbite și conjugare.** Folosesc patru orbite ale aceleiași acțiuni de ordin 13 și posibilitatea de a alege independent cele două coordonate de ieșire pentru fiecare produs. Pentru $x^2y$ păstrez în dezvoltare perechile cu $2^i+r2^j\equiv 2+r$ și ținta $(1,0)$. Pot folosi $r=1,\ldots,10$. Raportul 11 ar produce cel mult patru direcții pentru a doua ieșire în acest model echivariant. Testul verifică exact includerea vectorului țintă în spațiul coloanelor. Restricționez mulțimea orbitelor de intrare să fie stabilă prin $(a,b)\mapsto(a^{64},b^{64})$, fără a impune o relație suplimentară coeficienților de ieșire.

Orbite fixate ca mulțime de această conjugare au un reprezentant fix deoarece rotația de ordin 13 admite împărțire cu doi. Mai precis, dacă perechea conjugată este rotită cu $k$, aleg o rotație $j$ cu $2j=k$ modulo 13. Reprezentanții sunt astfel în subcorpul $F$ cu 64 de elemente. Celelalte orbite apar în perechi. Folosesc următoarele teste.

- **Două perechi conjugate.** Pentru o coloană $v$ și conjugata sa, spațiul lor peste corpul mare este generat și de cele două urme relative $\mathrm{Tr}_{K/F}(v)$ și $\mathrm{Tr}_{K/F}(gv)$. Acestea au coordonate în $F$. Un sistem liniar cu date și țintă în $F$ este compatibil peste $K$ exact când este compatibil peste $F$. Aplicarea simultană a scalărilor din $F^\times$ pe intrări și rotația permit normalizarea primei perechi la 325 de reprezentanți. La fiecare raport, pentru fiecare dintre cei 1.289.925 de candidați pentru a doua pereche, testez cele 65 de combinații proiective binare peste $F$ pe zece coordonate nedorite. Compar cu toate combinațiile nenule ale primei perechi. Nu pierd soluții când imaginea unei perechi este nulă, deoarece o soluție sprijinită doar pe o pereche ar fi fost deja găsită la testul anterior. Fiecare dintre cele 17.033 de intersecții distincte din fiecare raport este verificată pe cele 11 coordonate prin eliminare gaussiană.
- **Două orbite fixe și o pereche.** Normalizez prima orbită fixă la unitate. Elimin această coloană prin adunarea primei coordonate nedorite la toate celelalte. Indexez toate multiplele nenule ale imaginilor proiective ale celei de-a doua orbite fixe. Confrunt proiecțiile perechii conjugate cu acest index și verific exact coincidențele. O proiecție nulă folosită singură ar cere cel mult trei orbite.
- **Patru orbite fixe.** După normalizarea primei orbite rămân 3.906 puncte proiective distincte. Un triplet capabil să elimine toate componentele nedorite trebuie să fie coliniar. Proiectez din fiecare punct și caut coincidențele dintre celelalte două. Eliminarea duplicatelor se justifică prin absența unei soluții cu trei orbite. Au fost controlate 81.478 de triplete în fiecare raport.

Cele zece raporturi sunt verificate separat. Tabelele de dispersie păstrează cheia integrală a celor zece coordonate de câte șase biți. Testul suplimentar al unei singure orbite sub puterea a opta se suprapune cu aceste cazuri. Nu îi adun rezultatele. În familiile enumerate nici prima ieșire nu are soluție. Nu am exclus patru orbite arbitrare sau o structură invariantă numai prin altă acțiune.

[Primul program](paired36.cpp) și [primul rezultat](../receipts/paired36.json) acoperă cele două perechi. [Al doilea program](fixed36.cpp) și [al doilea rezultat](../receipts/fixed36.json) acoperă cazurile cu orbite fixe. Programele Python ar verifica pe coloane de bază orice martor constructiv întors de enumerare.
