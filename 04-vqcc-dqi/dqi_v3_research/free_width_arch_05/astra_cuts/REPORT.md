<!-- SPDX-License-Identifier: Apache-2.0 -->
# Masca pasului următor din inversa deja calculată

**Verdict local.** O oprire cu reziduu nul nu cere o schimbare separată a măștii de 69 T. Rândul obișnuit produce deja inversa corectă pentru ambele ieșiri, inclusiv atunci când oprirea survine în mijlocul unui segment. Păstrez bitul de admitere la ieșire. Pentru o muchie cu al doilea cuvânt arbitrar am verificat o variantă de **+37 T la dus și +46 T la întors**, cu maximum **889 Q**. Economia netă rămâne necunoscută. Decizia este **fără build**.

## Ce trece de la un rând la altul

Notez cu p admiterea la intrarea în segment, cu x coeficientul constant al numitorului curent și cu a,b primele două cuvinte ale reziduului local. Scriu I(0)=0. La o intrare obișnuită p implică x≠0 și u=p I(x). Notăm r=p [a≠0]. Înainte de pivot se formează t=p I(a)=r I(a). Dacă r=1, schimbul între a și t dă a'=I(a) și t'=a. Dacă p=0, lasă a ocupat și t'=0. Dacă p=1 și a=0, ambele sunt zero. Rezultă exact

    t' = r I(a') = p I(a').

Aceasta este forma de pachet cerută de succesor. Pe un pas cu e=0, toate cuvintele reziduale, inclusiv b și coada pasului, sunt nule. Ambele multiplicatoare ale actualizării înalte sunt nule. Triunghiurile și transportul acționează pe zero. Această observație justifică și trecerea la încă un rând în același segment. Coeficientul său nominal x este 0, iar u=p I(0)=0. Nu pretind că împărțirea prin zero ar fi inversabilă pe o coadă arbitrară. Pe subspațiul declarat, fiecare valoare ștearsă și fiecare semn se verifică și la întoarcere. La inversarea ultimului pas reușit, vechiul x este încă disponibil în registrul fizic și p servește la refacerea lui u.

## Când a=0, dar b este ocupat

La p=1, a=0 și b≠0, schimbul comandat direct de p ar lăsa b în auxiliar, fără semnul HMR corect la ștergere. În muchia separată 25→26, formez r din testul de nenulitate al celor trei biți deja mascați din turnul de norme. Testul costă 2 T în plus la dus. La întors îl obțin din nenulitatea pachetului t în 11 T. Am nevoie de un singur fir permanent de control. Măsor p și plătesc semnul din bitul de ordin zero al produsului xu=p, o formă biliniară binară realizată prin CZ condiționate de rezultat. Astfel r îi poate ocupa locul.

În actualizarea înaltă folosesc L=u a', unde a' este primul coeficient după pivot. Acesta este zero pe orice ramură oprită. Pentru păstrarea fazei lui a' folosesc temporar t←t+a'. Înaintea produsului M, schimb b cu t pe r=0, iar după ștergerea lui M le schimb înapoi. Pe p=1,r=0 cuvântul din t la primul schimb este zero. Pe p=0 factorul u este zero. Astfel M este nul în ambele cazuri, iar b revine intact. Perechea de schimburi costă 24 T pe sens. Elimin r prin semnul produsului a't' și refac p=[u≠0] în 11 T. La întors folosesc același produs de control după refacerea perechii inițiale.

Cele două supracosturi sunt 2+24+11 și 11+24+11. Se aplică numai rândului cu două cuvinte consumate și fără transportul unei cozi. Am păstrat intacte următoarele două cuvinte la 25. Aceasta nu închide legătura 18→25→27 și nu execută saltul de grad. Prețul distinct de 69+69 T presupune două controale disponibile. Nu însumez variantele.

## De ce nu dispare bitul vechi

Există o coliziune exactă la interfața locală dacă se cere înlocuirea lui p cu r fără istoric. Fixăm aceleași date, x≠0 și a=b=0 cu toată coada nulă. Sunt admise atât (p,u)=(0,0), cât și (1,I(x)). După pas datele fizice coincid și în ambele cazuri (r,t')=(0,0). Fără p sau altă informație, o inversă nu poate distinge cele două intrări. Argumentul privește interfața cu date arbitrare pe ramura oprită. Nu exclude reconstruirea lui p din alte restricții ale decodorului concret.

La o legătură ulterioară, cuvintele brute T sunt din E de la gradul 18. Pentru o terminare reală la m, identitatea polinomială dă (A_m E)[2(m−18):34]=0. Acest fapt privește numitorul efectiv A_m. Nu ne permite să tratăm T ca zero, să înlocuim A_m cu numitorul nominal după umplere sau să modificăm T când legătura este dezactivată.

## Rezultate verificate

Am reconstruit independent reziduul întreg în fiecare punct atins prin pași unitari și am verificat recurența numitorilor și ferestrele furnizate de traseu. Tabelul separă opririle reale de primul salt. Cele 586 de cazuri cu nivelul zero pot proveni din altă tăietură inițială sau din neîndeplinirea primilor trei pași. Nu pot deduce traseul lor din intrările locale.

| Lot | Cazuri | Nivel zero | Oprire cu reziduu nul | Primul salt | Ajung la 35 |
|---|---:|---:|---:|---:|---:|
| Ponderat | 102.400 | 107 | 99.283 | 205 | 2.805 |
| Istoric | 14 | 0 | 14 | 0 | 0 |
| Dirijat | 664 | 479 | 161 | 11 | 13 |
| Total | 103.078 | 586 | 99.458 | 216 | 2.818 |

Dintre salturile observate, 211 sunt de două grade și 5 de trei grade. Acestea sunt primele salturi după intrarea pe traseul studiat. Nu sunt toate salturile din decodor. La k=33, toate cele 74.070 de opriri ponderate strict anterioare au T ocupat. În 74.052 dintre ele primul cuvânt este nenul. O mască permanent activă peste ferestre ar porni din nou un pas pe acele date. La k=25 acest risc apare pe toate cele 510 opriri ponderate anterioare.

### Nouă segmente pe porți

La intrarea în fiecare segment [i,b] primesc p. Se cere ca nivelul să fie cel puțin i, respectiv 21 la primul segment. Exclud de la intrare cazurile cu primul salt în interiorul segmentului, adică după gradul m cu i≤m<b. Includ toate opririle reale de acolo. La un asemenea stop pot executa restul segmentului pe zerourile **reziduului deja transformat**. La p=0 păstrez toate datele fizice, inclusiv fereastra brută ocupată. Fiecare segment are propriile 103.078 de cazuri.

| Segment | p=1 | Opriri incluse | Ajung la capăt | Salturi excluse |
|---|---:|---:|---:|---:|
| 18→22 | 102.462 | 35 | 102.427 | 30 |
| 22→23 | 102.399 | 68 | 102.331 | 28 |
| 23→24 | 102.308 | 147 | 102.161 | 23 |
| 24→25 | 102.131 | 332 | 101.799 | 30 |
| 25→27 | 101.761 | 2.654 | 99.107 | 38 |
| 27→29 | 99.074 | 9.928 | 89.146 | 33 |
| 29→31 | 89.125 | 24.520 | 64.605 | 21 |
| 31→33 | 64.595 | 36.541 | 28.054 | 10 |
| 33→35 | 28.051 | 25.233 | 2.818 | 3 |

Pe cele 17 rânduri am măsurat **30.672 T la dus și 30.756 T la întors**, aceleași tarife locale ca în compact. Se adaugă 864 T în simulările separate pentru opt pregătiri și opt eliberări ale pachetului. Cele 565.279.752 de perechi semn HMR și intrare au trecut, cu maximum 889 Q. Am comparat toate cuvintele la ieșire și restaurare, bitul de control, valoarea pachetului după fiecare pas, faza martor și eliberarea auxiliarilor. Ultimul pas nu exportă un pachet. Intrările la legături provin din referința clasică.

Pe 102.088 de intrări ponderate, 14 istorice și 174 dirijate, traseul fie ajunge la 35, fie se oprește fără salt. Între segmente, pe acest domeniu, valoarea pachetului de ieșire este cea cerută la intrarea următoare dacă legătura păstrează numitorul și pachetul. După o oprire, ieșirea este zero, iar următorul segment ar cere tot zero cu p nou nul. La un salt exclus din segmentul următor această compatibilitate nu este garantată. Nu am concatenat segmentele și nu am construit biții p din date.

### Muchia 25→26 cu protecție pentru b arbitrar

Am furnizat aici numai admiterea p=[nivel≥25]. Pe 101.799 de intrări admise se observă 100.963 de pași reușiți, 821 de opriri reale și 15 prime salturi. Cele 1.279 de intrări din afara ramurii își păstrează datele ocupate. Toate cele 103.078 de cazuri trec în ambele sensuri. Numărul de perechi semn HMR și intrare este 30.201.854, fără eroare de valoare, fază, restaurare sau curățare, la maximum 889 Q.

Rândul costă 1.483 T la dus și 1.492 T la întors, față de 1.446 T pe sens pentru muchia ordinară de aceeași lungime. Testul separat cu pregătire și eliberare ajunge la 1.552 și 1.531 T. Independența față de b în cazul nul provine din anularea factorului din M. Nu am extrapolat acest preț la o fereastră completă de patru cuvinte.

## Ce rămâne de închis

Pachetul elimină nevoia de a recalcula inversa la opririle reale dintr-un segment. Nu deduc nicio sumă din baza de 67.512 T, care presupunea deja continuitatea lui. Lipsesc alegerea și curățarea coerentă a vechiului control, tratarea salturilor și a celorlalte tăieturi, cele opt legături în spațiul disponibil, faza globală și compatibilitatea scării la export. Menținem rezultatul certificat existent.

Reproducerea folosește exclusiv comanda protejată din directorul alocat, cu prefixul obligatoriu al consiliului. Implementarea este în [check.py](check.py), măsurătorile în [receipt.json](receipt.json), iar sinteza în [handoff.json](handoff.json).

