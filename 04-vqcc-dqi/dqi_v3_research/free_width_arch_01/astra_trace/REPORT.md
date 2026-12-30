<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două sisteme Hankel de ordin 17 în aceleași registre

**Verdict.** Nucleul are un circuit reversibil cu **Q936** și **2 029 398 T la dus, 2 029 398 T la întors**. Cu schimbările de bază deja verificate de echipă, subtotalul ajunge la **4 090 380 T**. Recomand respingerea pentru cost. Rezultatul reutilizabil este o împachetare care consumă coeficienții unui rest pe măsură ce scrie soluția. Funcționează și când lipsesc oricâte tăieturi normale consecutive.

## Limita utilă pentru următoarea arhitectură

La Q936, din plafonul pentru S → (D,K) scad 173 068 T pentru partea inițială din modelul `screen.csv` și 31 584 T pentru bază. Rămân **strict sub 38 833,301 T** pentru ambele sensuri ale nucleului. Pe cele 262 de lățimi examinate, maximul este 53 818,818 T la Q889. Costul părții inițiale este o ipoteză din modelul echipei. Nu există aici o măsurare a circuitului complet.

Se poate respinge o familie mai largă decât enumerarea celor 153 de ramuri. Presupun următorul tarif explicit.

* Iau traseul cu 17 pași de grad unu, fără cost pentru selecție, normalizare, diagonale sau inverse. Este un traseu valid pe care un program general trebuie să îl suporte.
* Un pas actualizează separat segmentele joase prin produse biliniare generice în GF(4096), la 42 T pe produs. Coeficienții joși ai lui R și P și coeficienții câturilor sunt argumente libere ale acestor primitive. La pasul de grad unu avem m+s=16.
* Pentru fiecare vector cu un singur coeficient de cât z, ieșirile aditive joase sunt z înmulțit cu fiecare dintre acești 16 coeficienți. Pentru două RHS, cele 32 de forme biliniare sunt liniar independente, chiar cu R și P comune. O înmulțire biliniară urmată de ieșiri liniare contribuie cu cel mult o dimensiune. Pentru rândul pasiv se obțin încă 16 dimensiuni prin termenii coeficientului constant al propriului cât. Acest argument permite partajarea produselor în cadrul aceleiași actualizări generice. Contabilizez separat etapele succesive și refacerea.
* Dacă acord gratuit toate actualizările de generator, rămân 17 × 32 = **544 produse pe sens**, adică 45 696 T în total. Aceasta deja depășește bugetul la Q936. Cu cele patru conversii triunghiulare de câte 54 produse pe sens păstrate separat, rezultă **63 840 T**. Depășirea există la fiecare lățime din tabel. Dacă includ și rândul pasiv la dus și la refacere în cei 16 pași neterminali, doar segmentele joase însumează (34+32) × 16 = **1 056 produse pe sens**, adică 88 704 T în total, fără conversii.

Acesta este un obstacol pentru factorizarea în actualizări biliniare generice pe pași. Nu acoperă transformări care fuzionează pași, folosesc relații între operanzi, modifică reprezentarea la frontieră sau au alt tarif. Reducerea costului selectorului singură nu rezolvă deficitul în acest model.

## Interfața exactă

`check.reduced(a,b,dual)` este substitutul algebric al funcției omonime din `../chair/chart.py`. Aici b este chiar numărătorul din apelul `raw`. Interfața porților consumă ceea ce există efectiv în registre. În `chart.test`, imediat după `mu_to_dual`, apelul este

```python
gate_reduced(test, a, b[1:], [rhs[1::2], rhs[2::2]], back=False)
```

La întoarcere, după `from_scan`, se folosește același apel cu `back=True`. Simulatorul trebuie să aibă 96 de biți liberi. Se elimină sonda de pivot izolată și ambele substituții `setwords`. Fișierele comune au rămas intacte.

- A este monic de grad 17. Firele sunt A₁₆…A₀. În registrul B sunt γ, h₁…h₁₇. γ și rhs₀ rămân vii, neatinse.
- Hᵢⱼ=hᵢ₊ⱼ₊₁, pentru i,j de la 0 la 16. Cele două ieșiri sunt H⁻¹ aplicat la RHS par, respectiv H⁻¹ aplicat la RHS impar. Permutarea este inclusă. Se restituie exact A și seria h. La întoarcere se aplică H cu aceeași permutare.
- Circuitul nu citește h₁₈…h₃₃. Aceste valori apar numai în testul independent Hx=y. Registrele suplimentare se întorc la zero și nu se păstrează măști neachitate peste frontieră.

## Reducerea și împachetarea

Scriu [·]₊ pentru partea polinomială la infinit și n=17. Definim

    b = [A Σⱼ₌₁…ₙ hⱼ X⁻ʲ]₊ = B + γA
    w = [A Σⱼ₌₀…ₙ₋₁ yⱼ X⁻ʲ⁻¹]₊ .

Primii n coeficienți negativi ai lui bx/A formează Hx. Cum restul lui bx modulo A are grad sub n, acești coeficienți îl determină unic prin transformarea triunghiulară monică de mai sus. Prin urmare Hx=y echivalează cu bx=w modulo A. Domeniul acoperit cere gcd(A,b)=1, asigurat de locatorul fără rădăcini multiple. Nu este necesară nesingularitatea minorilor principali intermediari.

La tăietura s, generatorul activ este (P,R), iar cel pasiv (Q,S). Inițial sunt (1,b) și (0,A). Se mențin

    R ≡ bP,  S ≡ bQ  (mod A),   PS + QR = A,
    deg P=s,  deg Q<s,  deg S=n−s,  deg R=m=n−s−d,  d≥1.

Pentru un rând (Y,T) cu deg Y<s și deg T<m+k, calculez Z=T div R, apoi T′=T+ZR și Y′=Y+ZP. Pe cele două RHS iau k=d, pornind de la (0,w). Rămâne T′+bY′ ≡ w. Pe rândul pasiv iau k=d+1, apoi schimb cei doi generatori între ei. Determinantul se păstrează, iar noul P are grad s+d. La m=0 cele două resturi devin nule. Soluțiile au grad sub n și ultimul pas pasiv se poate omite.

Stocarea este **[T în ordine crescătoare, Y în ordine descrescătoare]**. Lungimea totală m+k+s rămâne n pe date și n+1 pe generatori. Cele k poziții de sus ale lui T devin coeficienții câtului, apoi coeficienții noi ai lui Y în ordine inversă. Pentru inversă, Y′ div P = Z datorită limitei deg Y<s. Se inversează ordinea fizică a listelor de fire și se schimbă m cu s în aceeași primitivă. Nu se stochează coloanele de continuanți, o matrice densă, o copie a soluției ori un istoric al câturilor.

## Selecție coerentă și semne HMR

Se parcurg lexicografic toate perechile 0≤s<t≤17, apoi în ordine inversă. f₀ este implicit 1. Pentru fiecare pereche se comută fₜ dacă fₛ=1, toate f dintre ele sunt nule și R₁₇₋ₜ este nenul. Prima valoare admisă a lui t alege gradul real al lui R. La intrarea într-un s activ nu există încă marcaje cu indice mai mare decât s. După prima alegere, marcajul intermediar blochează toate celelalte alegeri pentru acel s. La un s sărit, fₛ=0 dezactivează inclusiv un eventual fₜ marcat anterior. Controlul efectiv este fₛ fₜ. La revenire se refac generatorii înainte de ștergerea marcajelor. În sensul invers al nucleului, operațiile pe RHS au loc la revenirea prin arborele de selecții.

Pentru controlul c, vârfurile r=Rₘ, p=Pₛ și poziția curentă x, prima trecere produce z=inv₀(cr)x. După adunările în pozițiile inferioare, x devine x+(r+1)z. Vechiul auxiliar z este acum c înmulțit cu noul x, deci fiecare semn se achită prin CZ condiționat. În a doua trecere z=cx, adunările de sus se fac în ordine crescătoare, apoi x devine x+(p+1)z. Plata lui z folosește inv₀(cp) înmulțit cu noul x. Pe ramura inactivă z=0 în ambele treceri. Pe cea activă r și p sunt nenule. Cele două inverse mascate se calculează succesiv și se curăță separat.

## Registru de costuri

| Operații disjuncte | T pe sens |
|---|---:|
| h → b → h | 4 536 |
| Frontiera celor două RHS | 4 536 |
| Marcaje și control de pereche | 5 526 |
| Inverse mascate | 45 084 |
| Schimburi de generator și inversări de segmente | 80 064 |
| Date, actualizări joase și înalte | 918 612 |
| Generatori, actualizări joase și înalte | 971 040 |
| **Nucleu** | **2 029 398** |
| Bază externă preluată de la echipă | 15 792 |
| **Subtotal pe sens** | **2 045 190** |

Pentru un grup de rânduri active logic la distanță d=t−s se emit 2×(12+66) T pentru inverse, apoi k×((17−d+3)×42+12)+12⌊k/2⌋ T pentru fiecare rând. Se taxează toate grupurile, inclusiv cele cu control nul. Registrul de costuri din `receipt.json` separă restul operațiilor. Schimbul public al celor 204 perechi de biți dintre RHS este inclus cu zero T.

Vârful măsurat este **840 + 24 + 17 + 1 + 12 + 30 + 12 = 936**. Cei 24 de biți completează cei doi generatori la lungime 18, 17 păstrează marcajele și unul este controlul perechii. Restul susțin vârful mascat, turnul de inversare și auxiliarul z. Lanțurile AND pentru selecție folosesc aceleași resurse în alt interval. Baza externă nu se adună din nou la lățime. Sunt **121 704 HMR pe sens**, cel mult 12 simultan neachitate.

## Reproducere și limite

În directorul atribuit, cu mediul stabilit de coordonator, singura comandă de calcul este `python -I -B ..\guard.py check.py`. Se rescrie numai `receipt.json`. Ultima execuție a avut un vârf de 156 377 088 octeți. Timpul și memoria nu intră în rezultatul determinist.

- Au trecut 102 400 instanțe ponderate și 14 istorice. S-au observat 409 pași de grad doi în lotul ponderat. Au fost verificate 24 928 386 912 perechi mască–instanță în cele două sensuri. Zero erori de valoare sau fază, zero auxiliare murdare.
- Pentru fiecare dintre cele 153 de perechi (s,t) am construit o fracție continuă care forțează acea tranziție și am testat cele 34 de coloane unitate plus două intrări mixte. Toate cele 5 508 teste au trecut inclusiv verificarea marcajelor și 1 340 691 264 verificări individuale HMR.
- Simulatorul extrage din rețeaua reală de multiplicare pe 12 biți paritățile CX ale fiecărui CCX și destinațiile CZ pentru fiecare mască. Verifică echivalența cu porțile literale pe cele 144 de perechi de vectori de bază. La reluare agregă paritățile liniare și folosește identitatea exactă pentru un operand complet nul. Costurile originale rămân întregi. Toate măștile sunt verificate separat. Trecerea de fază externă este o probă liniară fixă.
- Verificarea de referință reconstruiește baza în cuvinte și reproduce SHA-256 pentru (D monic,K) `6ab14120529e0ef4a7568f9fbf2299f90385a4297ee078345277e72cbac9a5a3`. Datele arhivate servesc numai la formarea probelor. Circuitul verificat aici acoperă exclusiv nucleul. Costul bazei provine din `../receipts/chart.json`. Obținerea lui D din S și scanarea nu au fost implementate sau rulate aici. Nu raportez un scor complet ori o economie netă. Fără build.

Cod original Apache-2.0. Sunt importate în regim de citire instrumentele echipei din `../chair` și, prin `pivot.py`, simulatorul `neon_walk` bazat pe lucrările creditate acolo lui Syed Asad Ali, Matt Liston și Arena.
