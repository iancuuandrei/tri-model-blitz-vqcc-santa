<!-- SPDX-License-Identifier: Apache-2.0 -->
# S2 la #76 · Două limite pentru returul cu 33 de apeluri

**Verdict.** Nu propun un build. Dacă păstrăm recurența și înmulțirile punctuale din #76, cele două scări ale polinoamelor se pot doar permuta între pași. Chiar cu alegerea gratuită a scărilor, cel mult două poziții fixe pot înlocui normalizarea de după produsul cu conjugatul prin constante publice. Plafonul pentru această familie este **478 T statice** înainte de costul schimbării scărilor. Independent, plata fazelor celor patru sferturi cere **15 T** în modelul de produse descris mai jos. Acesta este deja prețul refacerii normei.

## 1. Interfața și prețul de referință

**VERIFIED, arhiva izolată.** Am confruntat apelurile din `isolated/stack/calls.json` și resursele din `full.resources.json` cu `charge_paths.csv`, `synthesis_slots.csv`, ordinea publică și sursele. Funcția `confluent_ext.py:851` parcurge i=32…0 pe dus, iar la linia 870 restituie i=0…32. În `fused_crt_synthesis.py:107–151`, la r=34−i, f=X²+X+κᵢ, N are r coeficienți, D are r+1, iar P are doi. Pe dus (N,D,P) devin (A,D) cu A=fN+PD. Pe retur, cele r evaluări scalare și reziduul a=A mod f ocupă aceleași fire ca A. Pentru d=D mod f și p=a·inv0(d), r produse restituie N. Starea următoare este (D,N). Toate cele 33 de apeluri sunt `unguarded`.

| Componentă | Dus, T statice | Retur, T statice |
|---|---:|---:|
| Evaluări scalare la 42 T | 27.720 | 24.948 |
| 33 produse cu conjugatul la 99 | 0 | 3.267 |
| Norma pe 12 biți și cele două scalări, 42+84 | 0 | 4.158 |
| Norma pe 6 biți, inversarea și cele patru sferturi, 15+19+60 | 0 | 3.102 |
| Refacerea normei și faza inversării, 15+4 | 0 | 627 |
| Total | 27.720 | 36.102 |

Excesul este 33×(338−84)=8.382 T statice. Primele 15 T pentru norma mică și cele 15 pentru refacere sunt distincte. Numai cele 4 T ale fazei inversei sunt condiționate în acest corp. Atribuirea din `RESULTS.json` pentru #76 dă 36.099,930104 T pe retur, 63.819,930104 T împreună și un exces mediu de 8.379,930104 T. Media teoretică la măști uniforme este 63.819,9375 T. Nu am reaplicat reducerile globale.

Sunt vii 865 de fire, dintre care 71×12 de date și 13 pentru coordonata păstrată și bitul de permutare. Maximul este 889 în ambele sensuri. Pe dus se alocă 24 la prefix. Pe retur se ating succesiv 24 temporare pentru produsul inițial, 12+12 pentru normă și jumătate, 12+6+6 pentru inversare și 12+6+6 pentru sferturi. Păstrarea unei copii separate a normei mici peste inversarea și sferturile actuale ar cere **895**. O singură coordonată suplimentară la maxim ar cere 890. Aceste calcule privesc alocarea existentă.

## 2. Scara implicită nu se poate reînnoi la fiecare pas

**VERIFIED, identitate.** Luăm A'=αA și D'=βD, cu scalari nenuli din F=GF(4096), eventual funcții arbitrare ale intrării. Dacă se păstrează cele r operații A'(x) ← A'(x)+p'(x)D'(x) și împărțirea publică la f, p'=(α/β)p și N'=αN. Noul cuplu are scările (β,α). La d=0 pe traseul cu a=0, alegerea inv0 dă tot p'=0, deci câtul rămâne α(A/f). Nu se înmulțește niciodată coada cu zero.

Aceeași restricție apare pentru un amestec comun cu o matrice Gᵢ din GL₂(F), dacă schimbarea este o identitate de operator pe coloana de polinoame. Scriem M(p)=[[p,f],[1,0]]. Din Gᵢ M(pᵢ)=M(hᵢ) Gᵢ₊₁, pentru Gᵢ=[[a,b],[c,e]], componenta din dreapta jos impune cf=bᵢ₊₁. Prin grade rezultă c=bᵢ₊₁=0. Din stânga sus rezultă și cᵢ₊₁=0 deoarece hᵢ este liniar. Diagonala următoare este (e,a), iar hᵢ=(apᵢ+b)/e. Numai prima frontieră admite termenul b. Plafonul de mai jos presupune intrare cu două scări simple. O recodare inițială mai generală ar necesita contabilitate proprie.

**VERIFIED, martor finit.** Punem n=d^4097 și C=n^65 în corpul de ordin 64. Produsul a'·conj(d') livrează n'p', cu n'=β² n. Înmulțirea celor două jumătăți cu conjugatul normei dă C'p', cu C'=β^130 C. Pentru a încheia printr-o scalare publică trebuie ca n' sau C' să fie o constantă publică nenulă la poziția respectivă, pe intrările cu p' nenul. Prima condiție implică a doua. La două poziții de aceeași paritate raportul Cᵢ/Cⱼ ar fi fix, oricum s-ar alege scările inițiale pe fiecare intrare.

Pe 7.168 de intrări de greutate 35, sămânța 7633, toate capetele și toți pivoții au fost nenuli. La **fiecare dintre cele 256 de perechi de aceeași paritate** am găsit toate cele 63 de rapoarte nenule. Am verificat și recurența cu cele două scări la 236.544 de tranziții. Există deci cel mult o poziție fixă eligibilă pe fiecare paritate. Dacă frontiera este chiar cea neschimbată, nicio poziție nu are C constant.

**PROJECTED, plafon condiționat.** Chiar anulând gratuit toate cele 338−99 T de după primul produs la două poziții, se elimină cel mult 478 T statice. Pe ipoteza scărilor gratuite, cu restul fix, rămân cel puțin 27.720 T dus și 35.624 T retur, adică 63.344 T statice împreună. Limita conservatoare pentru câștigul mediu este tot 478. Refacerea normei din aceleași apeluri este inclusă. Costul producerii scărilor, al restabilirii capetelor și al tuturor semnelor nu a primit niciun credit. Programul care materializează scări noi pe coeficienți nu intră în această demonstrație.

## 3. De ce o mască nenulă cere toată norma mică

**VERIFIED, limită în modelul precizat.** La `npclose.py:73–98`, în baza turnului, cele patru sferturi vechi sunt C pⱼ. Notăm cu t=inv0(C) inversa. Măsurarea celor patru cuvinte de câte șase biți produce, în baza duală a urmei, exponentul de fază

    Tr₆(C · (μ₀p₀ + μ₁p₁ + μ₂p₂ + μ₃p₃)).

Pentru orice mască μ nenulă, alegem un μⱼ nenul și variem doar pⱼ. Produsul μⱼpⱼ parcurge întregul corp de ordin 64. Prin nedegenerarea urmei, cei șase coeficienți ai biților lui pⱼ cer toate cele șase proiecții independente ale lui C. Semnul datorat măsurării lui t este independent de p. Celelalte semne locale țin de p, dp sau np, deci coeficienții lor în p sunt afini în (1,d,n,t).

Modelul permite alegerea oricărei ramuri clasice după măsurători, toate fazele gratuite de grad cel mult doi în registrele considerate și produse de forma L(p)u(d,n,t)v(d,n,t), cu forme afine binare. Un produs uv poate alimenta arbitrar de multe coordonate ale măștii, deci o singură utilizare AND și oricâte CZ, sau un CCZ cu operandul L separat. Acordăm chiar acces gratuit la t. Cerem identitatea pe interfața locală regulată, unde p este liber și d nenul. Sunt excluse cascade cu rezultate neliniare folosite drept controale și CCZ cu trei operanzi care amestecă liber capul și pivotul.

1. Peste K=GF(2²⁴), componentele binare ale lui d,n,t sunt combinații ale orbitelor Frobenius cu exponenții 1, 4097, −4097×65 modulo 2²⁴−1. Schimbarea între biți și conjugatele Frobenius este inversabilă pe fiecare bloc după extensia scalarilor. Cele 66 de sume de perechi distincte din orbita lui n dau exponenți diferiți. Niciuna nu apare între restul de 880 de perechi, inclusiv pătratele și constanta. Monomii cu exponenți distincți sunt independenți pe K nenul. Partea pătratică formală în cei 12 biți ai lui n este deci impusă integral, chiar dacă t și d sunt folosite laolaltă.
2. Scriind n=x+yθ peste GF(64), C=x²+xy+δy². Pentru fiecare proiecție binară nenulă a lui C, polarizarea are rang 12, prin împerecherea nedegenerată dintre x și y. Programul a verificat toate cele 63 de proiecții. Un produs de două forme afine în n contribuie cu rang polar cel mult doi.
3. Dacă folosim m produse, vectorii binari care selectează produsele pentru cele șase coordonate generează un cod liniar de lungime m, dimensiune 6, distanță minimă cel puțin 6. Limita Griesmer impune m≥14, iar la 14 distanța trebuie să fie exact 6. Eliminăm suportul unui cuvânt de greutate 6. Nucleul are doar zero și acel cuvânt. În celelalte clase putem alege reprezentantul cu cel mult trei biți în suport, deci rămân cel puțin trei în exterior. Ar urma un cod [8,5,≥3], imposibil fiindcă 32 bile disjuncte de rază unu cer 32×9=288>256. Prin urmare m≥15. Cele 15 T existente ating limita pentru refacere.

Concluzia privește fiecare din cele 2²⁴−1 măști nenule. Condiționarea exclusiv după mască poate evita acest cost doar pe masca nulă. Plafonul pentru această economie izolată este 495/2²⁴ ≈ 0,0000295 T pe execuție la măști uniforme. Dacă și plata lui t are nevoie de C ca în codul actual, toate cele 30 de rezultate trebuie să fie nule pentru omiterea directă, adică 495/2³⁰ ≈ 0,000000461 T. Aceste valori sunt limite teoretice. Nu am stabilit o limită de patru porți pentru inversa în fază.

## 4. Amânarea plății și norma vecină

**VERIFIED pe interfața locală.** În perechile cu același f, dᵢ=pᵢ₊₁dᵢ₊₁ și Cᵢ=Norm(K→GF(64))(pᵢ₊₁)Cᵢ₊₁. Factorul lipsă variază. Când ambele norme au fost nenule în eșantionul ponderat, ele au coincis în doar 24.121 din 1.509.647 de perechi. Pe toate cele 32 de granițe vecine, înlocuirea directă a lui Cᵢ cu Cᵢ₊₁ a schimbat cel puțin un coeficient al fazei sferturilor de 3.045.502 ori. Acestea sunt nepotriviri ale funcțiilor de mască, nu erori măsurate în execuții ale circuitului.

Există și o obstrucție pentru mutarea întregii plăți după dispariția martorilor vechi. Fixăm starea de după două apeluri și lăsăm libere u=pᵢ și v=pᵢ₊₁. Atunci dᵢ=(fᵢ₊₁Nᵢ₊₁+vDᵢ₊₁) mod fᵢ. Alegem Dᵢ₊₁=1, deci dᵢ variază bijectiv afin cu v, iar pivotul pasului următor este fix. La acest pas, cu pivot fix, registrele de date ale aritmeticii native sunt afine în v, iar u este un spectator. O fază gratuită de grad cel mult doi pe ele nu poate reda coeficientul lui u în plata veche. Acesta conține o proiecție nenulă de grad patru în v, prin exponentul 4097×65 de greutate binară patru. Înlăturarea punctului dᵢ=0 nu schimbă concluzia, o funcție nenulă sprijinită într-un singur punct are grad 24. Argumentul folosește un domeniu local liber și nu exclude folosirea de semnale neliniare noi în etapele ulterioare.

**VERIFIED, martor suplimentar din traiectorii.** Pe aceleași 7.168 de rânduri am admis simultan constanta, indicatorii, scările laterale, cele două polinoame finale, toate capetele, normele lor pe 12 și 6 biți și inversele acestor norme de 6 biți, precum și fiecare d,n,t,a și B=a·conj(d). Aceste date nici nu coexistă fizic. Rangul binar 4.988 a devenit 5.186 după adăugarea tuturor Cᵢ, apoi 5.978 după toate Cᵢpᵢ. Creșterile de 198 și 792 exclud orice recuperare afină netrivială în acest tabel. Rangurile descriu funcții pe eșantion, nu lățimea circuitului. Acest test separat nu exclude faze pătratice arbitrare.

## 5. Verificarea și limitele

**VERIFIED pe cuvinte.** `check.py` folosește referințele `front.py` și `projective.py` pentru intrări și extracție. Reface trecerea la scara terminală prin carry, permutarea după zero și F10 din `endnode.py`, construiește S2 de la capete și compară polinoamele după normalizarea comună cu perechea obținută independent din poziții și ponderi. La retur verifică reziduul, divizibilitatea, scara și cei 78 de coeficienți ai măștilor exterioare per apel, corespunzători lui a, np, Cp și t. Inversa la zero este zero. Pe cele 102.400 de probe din wₖ² cu sămânța 0x76D310 au trecut 3.379.200 de pași, inclusiv 128.753 de pivoți nuli pe 74.291 de intrări și 18 schimbări ale coordonatei carry. În 42.131 de apeluri capul local diferă de original înainte de permutări. Am verificat plata celor 24 de biți vechi ai fiecărui cap după restabilirea capetelor, inclusiv cele nouă măști amânate la pozițiile impare 15…31. Toate cele 33 de capete au revenit corect. Ramura cu transfer nenul prin escrow la poziția 17 nu a apărut.

În plus, am folosit cele 14 cazuri singulare istorice din arhiva #63, inclusiv toate cele 12 înregistrări din `cases63.json` și `additional76.json`. Am reconstituit cele 70 de sindroame deplasate pentru fiecare și am verificat 462 de pași pe geometria #76. Am reluat separat cei șapte martori din `zero_witnesses.json`, fără a-i aduna la numărul de intrări independente. Nu am observat nepotriviri la identitățile și restituirile testate. Referințele de cuvinte nu sunt o simulare a porților interne HMR și nici o garanție pentru toate intrările.

**Rămâne deschisă** o schimbare a înmulțirii de sferturi care modifică valorile măsurate chiar înainte de apariția celor patru măști. Ar trebui să încapă lângă cei 865 de qubiți vii și să restituie toate semnele indiferent de permutare. Nu există un cost nou verificat. Câmpurile pentru candidat și economie rămân nule în `handoff.json`.

Reproducerea folosește din directorul alocat comanda `python -I -B ..\guard.py check.py`, după prefixul de mediu din însărcinare. Datele și amprentele sunt în `receipt.json`. Ultima execuție a raportat 104.341.504 octeți RSS la vârf. Nu am emis circuit și nu am rulat verificatorul oficial.

Sursele din #76 păstrează creditele și licențele din `../../source76/NOTICE`. Constructorul inițial este Syed Asad Ali, copyright 2026 Syed Asad Ali, Apache-2.0. Procedura de închidere cu normă păstrată este creditată echipei Balram Srinivasan în `npclose.py`. Codul suplimentar este Apache-2.0.

