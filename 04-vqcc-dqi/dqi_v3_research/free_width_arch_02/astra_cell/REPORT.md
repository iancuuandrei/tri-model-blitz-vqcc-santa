<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două blocuri Padé consecutive în registrele E

**VERIFIED, porți.** Prima pereche normalizată de ordin doi costă 911 T pe sens la 884 Q. Am conectat două blocuri fără a construi seria F. Circuitul conectat costă **6.062 T pe sens, 12.124 T dus și întors la 889 Q**. Returnează două blocuri compacte și restituie D și Q. Al doilea bloc avansează numai după un prim bloc de ordin doi. În particular, un determinant nul nu declanșează o împărțire cu zero.

**VERIFIED, cuvinte.** Extensia recursivă tratează toate salturile din probe și întoarce perechea normalizată a întregului copil drept, inclusiv la m=0. Din această pereche împreună cu D și Q reface E fără istoric. Partea de după cele două ferestre nu are implementare cu porți.

**PROJECTED.** Chiar dacă primesc gratuit noii coeficienți, opt celule compacte și cele două transformări triunghiulare pe toată coada ating 83.680 T. Acest program depășește cu 4.159,946 T cel mai bun plafon pentru 300 miliarde. Rezultatul privește programul cu cele două transformări separate.

## Prima fereastră

Toate seriile sunt în ordinea crescătoare a puterilor lui z, în caracteristica doi. Notez prin a,b,c,d primele patru cuvinte din E, prin x,y,l coeficienții D₁,D₂,D₃ și prin p,q coeficienții Q₀,Q₁. D₀=1 este implicit. Pentru a nenul folosesc

    k = b/a                       h = x+k
    t = c + a(y+xh+k²+pa)          s = d + a(l+yh+k³+qa)
    w = x+s/t dacă t≠0,            w = s dacă t=0.

Pe fire rămâne (a,h,t,w). Când t≠0, cele două fracții succesive se compun în

    U = a(1+wz)
    V = (1+hz)(1+wz) + z² t/a
    R = (1+hz)/t
    P = a/t.

Aici R și P sunt cofactorii **blocului**, separați de Q și D de la intrare. Relația UR+VP=z² este exactă. Înlocuind coeficienții în (DV+z²QU)E+U, termenii până la z³ dispar. Echivalent, numai pentru a verifica algebra, dacă fᵢ sunt coeficienții seriei formale F, avem f₀=a, f₁=ah, t=f₂+hf₁, s+xt=f₃+h²f₁. Determinantul de ordin doi este Δ=f₀f₂+f₁²=at.

| Condiția | Patru cuvinte compacte | Semnificația și continuarea |
|---|---|---|
| a≠0, t≠0 | a,h,t,w | Două trepte obișnuite. |
| a≠0, t=0 | a,h,0,s | O treaptă U=a, V=1+hz, R=1/a, P=0. Următorul reziduu începe cu 0,s. |
| a=0, b≠0 | 0,h,b,w | Salt de doi. k=c/b, h=x+k și w=d/b+y+xh+k². Avem U=bz, V=1+hz+wz², R=z/b, P=0. Aici Δ=b². |
| a=b=0 | 0,c,0,d | Niciun pas. Este o permutare reversibilă a celor patru cuvinte. Poate urma un salt mai lung sau sfârșitul. |

Există un pivot de ordin doi exact când cuvântul din poziția a treia este nenul. Nu este necesar un bit de ramură adus din exterior. Circuitul face schimburi controlate pe baza lui [a=0], normalizează primul coeficient printr-un divizor protejat, execută cele două actualizări și normalizează al doilea coeficient. La salt, prima actualizare merge direct în ultimul cuvânt. Testul lui a se șterge din ieșire. La revenire se inversează înmulțirile și ordinea schimburilor.

Adaptorul reversibil de 238 T pe sens trece la (U₀,U₁,V₁,V₂). Pentru a≠0 produce (a,aw,h+w,hw+t/a). Pentru a=0 permută doar pozițiile necesare. Dacă t=0 și s=0 se obține chiar soluția de ordin unu cu completare nulă. Dacă t=0 și s≠0, cei patru coeficienți păstrează discrepanța s în factorul comun 1+sz. Ei nu satisfac a patra ecuație. Într-adevăr, pentru orice V₁, a treia ecuație impune V₂=h²+hV₁, iar a patra lasă exact s. Dacă a=b=0, adaptorul restituie cele patru intrări. Un prefix nenul cu două zerouri inițiale nu are soluție de ordin doi. Starea compactă păstrează în ambele situații toate informațiile de reluare.

## Cum ajunge rezultatul în fereastra următoare

Fie j ordinul blocului, U,V o soluție normală de prefix și R,P astfel încât UR+VP=z^(2j−2). Scriu

    A = DV + z²QU                 B = DR + z²QP
    H = ((AE + U) / z^(2j)) / D.

Pentru ultima împărțire folosesc seria unitară D, cu trunchiere la 2(r−j). Factorul D este obligatoriu. Într-adevăr, dacă scriem formal C=(1+z²QE)/D, atunci

    H = (VE + UC) / z^(2j)
    J = (RE + PC) / z^(2j−2)
    A J + z² B H = 1.

Pentru justificarea împărțirii la z^(2j−2), V(RE+PC)+R(VE+UC)=z^(2j−2) C și V este unitar. Soluția următoare u′,v′ pentru A,B,H produce

    u = U v′ + z² P u′
    v = V v′ + z² R u′.

Înlocuirea dă vE+uC=z^(2j)(v′H+u′J), deci se respectă toate ecuațiile rămase. Formulele arată de ce aplicarea din nou a primei celule pe E₄,…,E₇ neatinse sau cu vechile D,Q nu este o recurență corectă.

### Circuitul de transport pentru j=2

Înaintea adaptorului extrag bitul de succes f testând al treilea cuvânt compact. În această parte iau U=0, V=1 când f=0, prin patru măști de câte 12 biți. Alocările pentru măști și pentru prefixul refăcut sunt disjuncte în timp.

1. Înlocuiesc pe loc D₁,…,D₇ prin A₁,…,A₇. Înmulțirea cu V merge de sus în jos. Produsul dintre cele șase cuvinte din Q și cele două din U folosește șapte evaluări cu interpolare și acumulare direct în registre ocupate.
2. Scriu X=(E₄,…,E₇). Înmulțesc X cu A modulo z⁴. Refac în patru registre temporare L=U/A mod z⁴. Când există pivot, L este exact prefixul E suprascris. Adun [AL]₄,…,[AL]₇ peste X cu șapte produse, apoi șterg L în ordine descrescătoare prin HMR și plata fiecărui semn din ecuația AL=U mod z⁴.
3. Refac D și împart X prin D modulo z⁴. Când f=0, L=0 și A=D, deci X revine exact la intrare. Când f=1, am obținut primele patru cuvinte din H.
4. Pentru consumator recalculez numai A₁,…,A₃ și redeschid forma compactă. După două trepte obișnuite avem B₀=1/t, B₁=(A₁+w)/t. La salt ele sunt 0,1/b. Folosesc temporar ultimele două cuvinte compacte pentru această pereche. Un schimb controlat păstrează w la salt. La final inversez toate aceste pregătiri, inclusiv pe f=0. Al doilea bloc este protejat de f și își reconstruiește propriile controale.

Niciun coeficient nou fᵢ nu este calculat drept moment intermediar. E₀ este deja f₀. Când prefixul începe prin zerouri, primul termen nenul coincide de asemenea cu cel din F. Parametrii h,t,w sunt rapoarte și discrepanțe. C și J apar numai în demonstrație. Cele patru cuvinte L sunt coeficienți din E, taxați în vârf. Seria F se formează separat numai în referințele de test.

| Program fix | T pe sens | T dus și întors | Vârf Q | Măsurări HMR pe sens și probă |
|---|---:|---:|---:|---:|
| Un bloc compact | 673 | 1.346 | 884 | 181 |
| Prima pereche cu adaptor | 911 | 1.822 | 884 | 267 |
| Bloc compact și următoarele patru reziduuri | 3.769 | 7.538 | 889 | 517 |
| Două blocuri compacte conectate | 6.062 | 12.124 | 889 | 1.124 |

Ultima linie include pe sens 673 T pentru prima celulă, 22 pentru marcajul de succes, 476 pentru adaptor și inversa sa, 2.598 pentru transport și 2.293 pentru pregătirea, executarea și închiderea celui de-al doilea bloc. Linia de 911 T este o interfață alternativă. Nu se adună la cele 6.062 T.

Contabilitatea se poate verifica și la nivelul blocurilor aritmetice.

- Prima celulă folosește două normalizări de 108 T, șase teste de zero de 11 T, 25 T pentru deplasările condiționate cu x, 36 T pentru schimburile de registre și 330 T pentru cele șapte produse și rutarea actualizărilor. Rezultă 673 T.
- Transportul pune de două ori 18 produse și 48 T de măști în schimbarea D↔A. Triunghiurile cer câte cinci produse, blocul transversal șapte și regenerarea prefixului șase, plus 24 T pentru selecția numărătorului. Rezultă 2·(18·42+48)+(5+5+7+6)·42+24=2.598 T.
- Etapa a doua include 504 T pentru A₁,…,A₃ și revenire, 476 pentru adaptor în ambele sensuri, 514 pentru rutarea și refacerea lui B₀,B₁ și 799 pentru celula sub control. În inversa compactă refac norma de șase biți la plata semnelor, ca să nu țin turnul de norme deschis pe durata înmulțirii.

Cele 70 de cuvinte sunt vii în fiecare probă. Ordinea porturilor este E[:8], D[1:8], Q[:6], E[8:], D[8:], Q[6:]. La m<7 folosesc feliile efectiv disponibile, fără completări fizice. Cuvintele care ocupă locurile lipsă sunt spectatori arbitrar ocupați, deoarece E începe cu cel puțin 18−m zerouri și f=0. Niciun control de grad ori de greutate nu intră în program. Trecerea de la o altă așezare fizică la aceste porturi și ștergerea unui eventual registru de tăietură la nivelul părintelui rămân de plătit. Coada începând de la E₈ rămâne neatinsă.

## Recurența completă pe cuvinte

Programul direct folosește formulele de mai sus. La o singură treaptă rămasă folosește gradul unu. Dacă primul coeficient nenul este t la poziția j−1 cu j≥3, atunci E=z^(j−1)T și

    U=t z^(j−1),   V=t/(DT) mod z^(j+1),   R=z^(j−1)/t,   P=0.

Termenul cu Q începe la gradul relativ j+1. De aceea formula determină V folosind numai coeficienții necesari. Dacă E este nul, rezultatul este 0,1 cu completare în pozițiile înalte. La m=0 se pornește direct cu D=1,Q=0. După revenirea din recurență verific ecuația și refac E=u/(Dv+z²Qu) mod z^(2r) citind numai D,Q și perechea finală. Alegerea salturilor, memoria intermediară, fuziunile și inversa completă din această secțiune sunt operații clasice. Nu li se atribuie cost cuantic sau semne HMR verificate.


Pentru minimalitate, la fiecare compunere determinantul matricei de transfer cu coloane (V,U) și (z²R,z²P) este z^(2j). Orice factor comun al primei coloane finale ar divide o putere a lui z, dar v(0)=1. Perechea este așadar redusă. Două soluții în limitele de grad din contract au determinant de grad cel mult 2r−1, nul modulo z^(2r), deci reprezintă aceeași fracție. Acesta este argumentul algebric pentru cazurile cu soluție în limitele prescrise. Testele de mai jos verifică separat rezultatele numerice.

### Contraexemplu pentru înlănțuirea fără transport

Consider o intrare algebrică, fără pretenția că provine din erori pe suportul fizic. Aleg m=18, D=1, Q=z¹⁷, N₁=z¹⁷, P₁=0 și E=1+z²+3z⁴. Identitatea Bézout este îndeplinită. Coeficienții 2,3,5,6 de mai jos sunt cuvinte în baza polinomială a simulatorului. Primul bloc are h=w=0 și t=1. Atunci A=1+z²+z¹⁹, B=1+z¹⁹. Următoarele patru reziduuri sunt (2,0,3,0), în timp ce E₄,…,E₇ sunt (3,0,0,0). Chiar dacă reparăm numai reziduul, a doua discrepanță cu vechile D,Q ar fi 3. Cu A,B ea este 3 ⊕ 2·(1 ⊕ 2)=5. Astfel, ambele schimbări contează separat.

Rămâne posibilă o reprezentare care propagă informația cu întârziere. După cele două blocuri, pentru a continua trebuie dusă aceeași operație și în pozițiile încă neprocesate sau refăcută contribuția ei la citire. Inversa locală din program reface exact primele opt cuvinte și nu cere niciun prefix original furnizat din afară.


## PROJECTED · Prețul unei recurențe pe tot copilul drept

Compar numai programe în care traseul obișnuit de grad 17 este executat integral și costul T este static. Acord 42 T pe produs în corp. În scenariul de bază plătesc separat înmulțirea cu A și împărțirea prin D la fiecare pas. Pentru lungimea n și d subdiagonale, tariful unei transformări unitriunghiulare este

    J(n,d)=0 pentru n≤1 sau d=0
    J(n,d)=min [J(i,d)+J(n−i,d)+min(d,i)+min(d,n−i)−1], 0<i<n.

Secțiunea transversală între cele două părți folosește un produs de mijloc la tariful numărului de intrări și de ieșiri active minus unu. Minimizez în raport cu i separat pentru fiecare factor. Prețurile nu sunt limite de rang pentru toate circuitele reversibile.

**Actualizare imediată.** La i=0,…,7 avem m=18+2i și n=30−4i cuvinte rămase. Pentru cele două treceri pe toată coada tariful este 84·Σ[J(n,m+2)+J(n,m)]. Îi adaug opt celule compacte la prețul măsurat. În această probă de respingere dau gratuit chiar și A, B, recuperarea prefixului, controlul, conversia la forma normalizată, treapta finală și toate fuziunile. Într-un registru separat înlocuiesc celulele prin cele normalizate și adaug următoarele operații pe sens, cu d=min(n+3,m+2).

- Pentru extinderea și revenirea lui A din D folosesc de două ori min(d−1,m)+min(d−2,m) produse la cei doi coeficienți ai lui V și min(m,d−1)+1 pentru QU.
- Refacerea lui L costă șase produse. Contribuția lui AL în cuvintele înalte primește min(n,m+2)+3 produse.
- Nu tarifez în această sumă refacerea lui B, biții de selecție, marcajele, fuziunea finală sau memoria suplimentară la grad mare. Vârful de 889 Q de la două ferestre nu se transferă automat la restul programului.

**Grupare înainte de a atinge coada.** Caut și cea mai ieftină parantezare dintr-o familie care tratează împreună mai multe perechi. La starea (m,r) încerc toate tăieturile pare j cu 2≤j<r și adun recursiv tarifele de la (m,j) și (m+j,r−j). Frunzele de grade unu și doi costă 260 și 1.822 T dus și întors. Pentru n=2(r−j) pun pe sens

    J(n,m)+J(n,m+j)+min(n,m+j)+2j−1.

În prima variantă dau gratuit A la toate nodurile. În a doua tarifez și formarea și restaurarea lui A în câte J(d,j)+min(m,d−1)+min(j,d−1)−1 produse, cu d=min(2r−1,m+j). Aici extensia cu zerouri a lui D este disponibilă gratuit în spațiu. În ambele variante controalele de fuziune U,V ale subintervalului, accesul simultan la prefixul original și la rezultatul care l-a suprascris, refacerea lui B și restul fuziunilor rămân gratuite. Un tarif sub plafon oferă doar o țintă pentru operațiile lipsă.

Pentru fiecare lățime între 889 și 1.150 Q am apelat bugetul comun care păstrează stânga optimistă, operațiile rămase de la rădăcină la 44.016 T și convertorul plus scanarea la media veche. Aria de înlocuire este reuniunea conversiei E↔F și a întregului copil drept. Nicio altă operație nu primește credit.


### Decizia numerică

Pe cele 262 de lățimi, cel mai generos plafon pentru conversie plus copilul drept este la 889 Q. Aici rămân strict sub 79.520,054 T la 300 miliarde și 68.898,459 T la 290 miliarde, pentru ambele sensuri. Stânga costă în acest model 62.220 T. Mai rămân în afara înlocuirii 44.016 T la rădăcină și 132.891,804150 T pentru S3 și scanare.

| Program tarifat pe ramura normală | T dus și întors | Scor proiectat la 889 Q, miliarde |
|---|---:|---:|
| Numai cele două triunghiuri pe toată coada plus opt celule compacte | 83.680 | 303,916498 |
| Cu celule normalizate, pregătirea și refacerea lui A, prefix și produs transversal | 164.096 | 379,626406 |
| Cea mai ieftină grupare din tabelul cu A separat | 98.836 | 318,185541 |

Prima linie se descompune în 72.912 T pentru cele două triunghiuri și 10.768 T pentru celule. Excesul minim este **4.159,946 T** înaintea tuturor operațiilor oferite gratuit. În linia a doua se adună 72.912, 14.576, 60.984 și 15.624 T. La gruparea cu A separat, tăietura optimă de sus este 10+7. Dacă acord gratuit și A la fiecare nod, minimul tabelului coboară la 33.652 T. La 889 Q ar rămâne atunci mai puțin de 45.868,054 T pentru toate operațiile scoase, inclusiv menținerea coeficienților de transfer. Nu se poate acorda simultan acces gratuit la registre deja suprascrise.

**Recomandare.** Păstrez celula și interfața de transport. Renunț la două operații triunghiulare separate pe toată coada la fiecare pivot și la gruparea care formează și reface A separat la fiecare nod cu tarifele de mai sus. O direcție deschisă este păstrarea unei singure transformări comune pentru A/D și termenul cu prefixul refăcut. Valorile de aici nu exclud această direcție. Singurul rezultat certificat rămâne arhiva #76, la 889 Q, 325.266,92369466147 T taxate și 306,231705418 miliarde. Economie netă și scor nou necunoscute. Fără build.

## Verificare și reproducere

Fiecare dintre cele patru programe a rulat pe aceleași **127.621 de rânduri**, pe toate cele 840 de fire de date, cu cel mult 49 de auxiliare. Simulatorul vechi verifică separat fiecare coeficient al măștilor HMR, în ambele sensuri. Verificarea de valoare privește toate registrele, inclusiv spectatorii. După sensul direct se introduce o fază liniară martor, apoi se verifică păstrarea ei și revenirea exactă pe toate firele. Vârful de măști neplătite simultan a fost 24. Am obținut zero erori de valoare, fază, semn HMR, curățare sau inversă.

| Set | Probe | Două trepte obișnuite la primul bloc | Salt de doi | Un pas, s=0 | Un pas, s≠0 | Pauză sau terminal | Semne verificate în programul conectat |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ponderat | 102.400 | 102.329 | 57 | 1 | 13 | 0 | 230.195.200 |
| Istoric | 14 | 14 | 0 | 0 | 0 | 0 | 31.472 |
| Dirijat | 631 | 213 | 9 | 30 | 2 | 377 | 1.418.488 |
| Sintetic | 24.576 | 4.094 | 8.191 | 4.097 | 4.096 | 4.098 | 55.246.848 |

Cele două blocuri conectate au trecut **286.892.008 verificări HMR**. În probele ponderate a doua celulă a fost dezactivată de 14 ori, iar când a rulat a întâlnit 102.309 perechi obișnuite, 27 de salturi de doi, 41 de trepte singulare și 9 pauze sau terminale. În probele dirijate a fost dezactivată de 409 ori. Aceste dezactivări sunt testate ca ramuri reversibile, fără a revendica avans de patru grade pe acele intrări. Celelalte programe au trecut separat 46.198.802, 68.149.614 și 131.960.114 verificări HMR. Numărul de intrări independente nu se înmulțește prin repetarea programelor.

Pe toate cele **103.045 de rânduri** din primele trei seturi am comparat suplimentar soluția completă pe cuvinte cu referința comună și am refăcut E. Setul dirijat acoperă toate tăieturile de la 0 la 18 și include 154 cazuri m=0. În recurența completă s-au observat inclusiv salturi de ordin 35. Probele sintetice forțează forme de pivot, inclusiv toate cele 4.096 de valori ale primului cuvânt, fără promisiunea unui decodor fizic complet. Acestea au numai test local de porți. Nu am exclus rânduri din seturile cerute.

Amprenta SHA-256 a celor 102.414 intrări de bază este 70d5835bf7d6fb007428f18b599f5f2e9524ee8e3843b6589165b11ee27d40ac. Ieșirea ponderată a programului cu două ferestre are amprenta 2c7f6e8de3edc37e63d37fb1d2ca0c68371368646b50e1faafe2ce0b5f8569e9. Registrul tuturor amprentelor, al operațiilor și al estimărilor se află în [receipt.json](receipt.json). Interfața este în [handoff.json](handoff.json).

[check.py](check.py) importă în citire interfața comună, simulatorul Neon prin pivot.TestSim și primitivele de interpolare din chart ale rundei anterioare, Apache-2.0, cu creditele sursei #76 Syed Asad Ali / Matt Liston / Arena. Numai datele de referință trec prin sh.oracle și sh.right_reference. Comanda unică de reproducere în mediul PowerShell al mandatului este

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\free_width_arch_02\astra_cell'; $env:TMP=$env:TEMP=$PWD.Path; python -I -B ..\guard.py check.py
~~~

Procesul limitat a raportat 84.926.464 de octeți RSS la vârf și 81,028 secunde în execuție. Durata și memoria nu intră în recipisa deterministă. Nu am folosit verificatorul competiției, fișiere KMB sau servicii externe.
