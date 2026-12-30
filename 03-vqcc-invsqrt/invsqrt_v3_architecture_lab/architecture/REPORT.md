# InvSqrt · O arhitectură pentru ținta sub 58.000

**Aș continua cu un divizor de șapte biți, cinci dintre ei variabili, și cu zece perechi de decizii asupra corecției reciproce.** Această variantă trece verificarea numerică pe tot domeniul. Am măsurat a doua împărțire pe 35 de qubiți. Încă nu avem un circuit complet sub 58.000. Principala necunoscută este costul realizării cuantice a celor zece perechi.

## Schimbarea matematică

În locul aproximării intermediare a lui \(\sqrt N-c\), calculăm direct \(A=c-c^2/\sqrt N\). Atunci \(1-A/c=c/\sqrt N\). Odată obținut codul lui A, următoarea împărțire produce direct corecția de care are nevoie împărțirea finală. Putem șterge din schemă etapele FIVE, LIFT și RECOVER. În circuitul vechi ele costau împreună 119 produse. Noul calcul al lui A face parte din factura completă.

Definim \(q=\lfloor\sqrt N/32\rfloor\), \(c=16(2q+1)\). Un număr întreg a aproximează \(2^{15}A\). Alegem cifrele folosind pragul exact

\[
B_c(a)=\left\lceil\frac{2^{30}c^4}{(2^{15}c-a)^2}\right\rceil,\qquad R=N-B_c(a).
\]

**Trucul util este că putem decide două cifre fără să păstrăm restul dintre ele.** Pornim de la a=0 și R=N−c². Pentru perechea \(p=0,\ldots,9\), folosim \(h=2^{19-2p}\).

1. Semnul s este +1 pentru R≥0 și −1 altfel. Definim \(z=R\) pentru semnul pozitiv și \(z=-R-1\) pentru cel negativ. Termenul −1 fixează corect egalitățile.
2. Alegem bitul b prin comparația \(z\ge s[B_c(a+sh)-B_c(a)]\). El indică dacă ambele cifre binare ar fi mers în același sens.
3. Actualizăm o singură dată \(a'=a+s(1+2b)h/2\) și \(R'=R+B_c(a)-B_c(a')\).

La sfârșit R este −1 sau 0. Codul este \(D=-a-[R\ge0]\). La retur, s și b se citesc din două cifre adiacente ale lui D. Nu avem nevoie de o a doua copie a istoricului. Programul de control verifică exact această recuperare.

[Recurența în C++](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/pairs5.cpp) a produs D corect și a reconstruit intrarea la retur în [3.133.452 din 3.133.452 de cazuri](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/pairs5.json). Verificarea descrie transformarea întreagă. Calculul pragurilor cu întregi pe 128 de biți din test rămâne de înlocuit cu operații reversibile ieftine.

## Ce susține bugetul

- [Controlul independent al fazei](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/check5.json) a verificat domeniul complet, inclusiv 1, 2 și 3. Zero erori. Marja minimă este 259.568.636 unități de 2⁻⁶⁴ rotații la x=13.453. Au fost necesare 33 de unghiuri fine.
- [A doua împărțire pe 35 de qubiți](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/divider5_q35_3133452.json) costă 223 de produse, inclusiv returul. Am executat toate intrările și am eșantionat un istoric al măsurătorilor la fiecare intrare. Nu au apărut erori de semn, de date sau de curățare.
- La 35 de qubiți, bugetul maxim total este 58.000/35. După blocul testat, fază și prețurile presupuse pentru celelalte etape, [rămân sub 604,9488 produse](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/price5.json) pentru prima recurență. Fiecare 10 produse suplimentare în etapele estimate costă 350 de puncte. Vârful global de 35 de qubiți încă trebuie demonstrat.
- [Generarea separată a pragurilor](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/degree_price5.json) necesită cel puțin 748 produse în modelul în care generăm segmente din q și prefix, apoi le curățăm la fiecare pas. Chiar și cu actualizarea directă doar la retur, limita este 654. Aș opri aceste două variante.
- [Actualizarea directă în ambele sensuri](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/direct_bound.json) are o limită inferioară de 574 dacă păstrăm toate cele 20 de frontiere binare și nicio informație neliniară suplimentară. La [zece frontiere](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/paired_bound.json) obținem 204 înainte și 145 înapoi, împreună 349. Aceste valori sunt limite inferioare. **Nu am realizat nici un circuit de 349 de produse, nici o economie de 225.** Numărul mai mic arată cât poate exclude tehnica de demonstrație după schimbarea reprezentării.

## Următorul experiment decisiv

Aș implementa o tranziție întreagă pentru o pereche mediană, cea cu p=4. Trebuie să producă împreună comparația b și restul nou, apoi să inverseze operația și să stingă toate semnele HMR. Un registru separat pentru întregul prag ar reintroduce problema de spațiu. În testul cu 20 de frontiere, coloanele care trebuie ținute simultan cer în unele momente cel puțin 40 de fire.

Dacă bilanțul rămâne cel actual, **media pe o pereche trebuie să fie sub 60,495 produse cu tot cu retur**. Aș urmări 55 pentru o rezervă de aproximativ 1.923 de puncte față de plafon. Perechile au lățimi diferite. Testul final rămâne suma costurilor tuturor celor zece, alături de decodoarele de scală, rutare, eliberarea temporarelor și verificarea fazei pe circuitul complet.

## Pistele paralele

| Direcție | Concluzie verificabilă |
|---|---|
| [Două împărțiri prin același număr impar](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/new_linear/REPORT.md) | Bloc reversibil de 516,5 produse. Corecția neliniară testată consumă economia. Coeficientul cubic corect în unitățile respective este 5/4. |
| [Reciprocă în locul celor două împărțiri finale](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/new_coupled/REPORT.md) | Modelul numeric trece, dar implementarea convențională analizată depășește 64.410 chiar înaintea rutării. |
| [Faza directă a restului](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/new_phase/REPORT.md) | Pentru familia testată, chiar ipoteza restaurării gratuite dă o limită de 58.032,21. |
| [Rădăcină cu reziduu triplat](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon_approx/REPORT.md) | Anulează termenul pătratic, dar lățimea și aritmetica suplimentară duc proiecția peste 64.000. |
| [Reducerea divizorului fără schimbarea formulei](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/new_m6/screen_arch.json) | Proiecțiile inițiale de 57.343 și 57.545 au atras atenția. [Retestarea numerică](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/narrow.json) a găsit incompatibilități de fază în modelele cu patru biți fracționari. Noua recurență folosește un alt cod. |

Două piste Neon din a doua rundă au lăsat rezultate parțiale. Am verificat separat ipotezele folosite din studiul de lățime. Pista de interpolare fără raport final nu susține nicio concluzie de scor. [Registrul modelelor](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/models.json) separă execuțiile verificate de cele trei lansări native inițiale pe modelul greșit, ale căror rapoarte au fost excluse.

## Controlul complet pe 36 de qubiți

Am păstrat separat [generatorul reproductibil](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/chair/fusion36_source.zip) și [circuitul de control](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/chair/fusion36/output/invsqrt.kmb). Acesta combină păstrarea indicatorului pentru 4≤x≤15, schimbarea comună a selectorilor 8 și 11 și inversarea unor controale de rotație. Are 1.422 produse așteptate și scor analitic 59.791,83993. [Trei rulări locale cu verificatorul Google nemodificat](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/chair/fusion_results.json) au dat media 59.791,83849, câte 200.540.928 de evaluări per rulare. SHA-256 al circuitului este 117e7a3cf778656e5daae008d2d74ba8dad7240b1767e4f47cc52e5254efbbf2.

[Verificarea semnelor](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/chair/fusion_replay/output/measurement_proof.json) și [verificarea de domeniu](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/chair/fusion_replay/output/domain.json) aparțin exclusiv controlului complet. [Certificatul de calibrare](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/chair/fusion_replay_dual.json) pe 28 de intrări arată că pentru aceiași selectori și aceleași faze fixe, orientările și unghiurile mai pot aduce cel mult 0,000013 puncte. Certificatul folosește o combinație întreagă ce anulează coloanele celor 33 de selectori și constanta. Distanța circulară rămasă impune marja maximă.

## Materiale

[Derivare și reproducere](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/README.md) · [Ipotezele demonstrațiilor](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/BOUNDS.md) · [Verificatorul rezultatelor](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/verify_results.py) · [Bugetul pe 35 de qubiți](/C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/reciprocal/budget.html)

Pentru experimentul cu zece perechi, după check5.py și direct_bound.py se rulează `python -B pairs5.py`. Pentru controlul de consistență se rulează `python -B verify_results.py`. Toate modificările sunt în spațiul experimental. Generatorul original key13 a rămas neschimbat. Nu s-a făcut o trimitere la concurs.

