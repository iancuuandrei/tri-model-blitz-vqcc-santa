<!-- SPDX-License-Identifier: Apache-2.0 -->
# Proiecție între blocuri de câturi

**Verdict · fără build.** Traseul pe cuvinte evită toate cele 56 de schimbări B↔R. Pentru 285 B la 889 Q, cu Chien păstrat, bugetul comun fără Chien este strict sub 258.750,425 T. Estimarea regulată de 213.804 T lasă sub **44.946,425 T** pentru întreaga ieșire în locul S3, control, salturi, rutare și curățare. Cu S3 păstrat, chiar înainte de normalizare, lipsesc 43.980,339 T. Referința certificată din brief rămâne #76 la 306,231705418 B.

## Schimbarea de reprezentare

În fiecare bloc pornesc cu seria locală g=e/C, unde d C=1+z² q e. Inițial g=S. Fie h=1+ord g și e=z^(h−1) u. Avem C'=u și z^(h+1) e'=f u+C. Așadar o singură inversare de serie dă

    1/(g/z^(h−1)) = f + z^(h+1) g'.

Las pe loc h−1 zerouri, cele h+1 cuvinte ale lui f, apoi g'. Operația inversă este identică pe partea care începe cu f. Un bloc cu n grade fără termen nenul în primele n poziții rămâne intact. Aceeași căutare a primului termen nenul pe datele de ieșire delimitează câturile și salturile. Niciun vector de lungimi nu traversează interfața.

La o separare în t+r, stânga rezolvată se citește în forma de câturi. Produsul matricelor de pas, cu pasul nou la stânga, se scrie

    M(h,f) = ((f,z^(h+1)),(z^(h−1),0))
    M_total = ((F,z² V),(U,z² W)),    FW+UV = z^(2t−2).
    g_in = (V+z² W g_t)/(F+z² U g_t).

Când stânga s-a închis, fie T fereastra proaspătă de 2r cuvinte. Din determinant, g_in+V/F=z^(2t) g_t/(F²+z² FU g_t). Prin urmare folosesc două implementări ale aceluiași transfer.

- **X**. Calculez δ=[V/F]_(2t,2r) și X=T+δ. Rezultă g_t=F² X/(1+z² FU X). La retur X=g_t/(F²+z² FU g_t), apoi T=X+δ. Pentru δ compar V·(1/F) cu (VF)·(1/F)² în cele două parități.
- **C**. Folosesc numai Y=[V/F]_(t−1,t+1). Calculez P=[F Y[1:]]_(t,t) și J=[U Y]_(t−1,t+1). Atunci g_t=(P+F T)/(J+z² U T) și T=(P+J g_t)/(F+z² U g_t). Într-adevăr, P și J sunt părțile superioare din F g_in+V și U g_in+W pentru extensia cu T=0, după eliminarea a 2t, respectiv 2t−2 poziții. Astfel lungimea corecției de intrare depinde numai de t.

Dacă s-au făcut numai i<t grade, s=2(t−i) cuvinte reprezintă începutul lui g_i. Ordinul este cel puțin s/2. Obțin X[:s]=g_i/F² mod z^s, deoarece reacția din numitor nu intră încă. Folosesc δ la poziția 2i+s, lipesc cele două ferestre și continui din i cu inversări locale. Aceste prime s cuvinte se refac la retur. Când i=0, nu există transfer. Un salt peste t are cel puțin t−i zerouri inițiale, deci citirea cotei i din rezultatul final rămâne corectă.

## Îmbinarea între vecini

Arborele ales se scrie ((((6,3),4),6),((5,3),8)), cu X la fiecare nod. Cele șapte frunze rezolvă local 6, 3, 4, 6, 5, 3 și 8 grade. La originea zero un singur parcurs al matricelor alimentează gradele 6, 9, 13 și 19. Rândurile F,U avansează apoi până la 35. La originea 19 folosim același principiu după încă 5 și 8 grade. La retur extrag câturile și păstrez rândurile F,U de la tăieturile rădăcinii în timpul coborârii. Refac V separat din câturile extrase. La cealaltă origine plătesc ambele perechi. Matricele locale sunt temporare. Nu presupun V disponibil la intrare.

În implementarea partajată, la retur, materializarea celor 70 de cuvinte de câturi și a copiilor F,U,V de la rădăcină cere 70+Σ(3t+1)=215 poziții de câmp, înaintea altor temporare. Este o cerință a acestei programări. Nu este o limită generală de lățime. În varianta care recalculează matricile local rămân doar înregistrările și restul de serie la frontiere, dar temporarele operațiilor tot nu sunt programate pe cele două cuvinte curate disponibile.

## VERIFIED pe cuvinte

Programul [check.py](check.py) a trecut toate cele 103.078 de cazuri cu zero diferențe la ieșire și la restaurare. La 7→9 intră doar A, B, T, controlul furnizat și pachetul. Refac V prin extragerea câturilor din A,B și actualizarea celei de-a doua coloane. La 0→9 pornesc direct din S și folosesc împărțirea 5+4. Ambele teste verifică toate cuvintele și starea pachetului pentru 102.209 active, inclusiv 28 cu A₇=0, și 869 inactive cu date ocupate.

Pe traseul complet X, cu matricile refăcute local, am verificat 616.424 transferuri efective și 3.167.567 câturi disponibile pentru comparație. Au trecut toți cei 3.183.899 pași unitari și toate cele 1.721 de salturi, inclusiv cele 731 ponderate. Amprentele intrării și ieșirii normalizate coincid cu cele din raw35 pentru fiecare lot. Inversa deduce gradul din ieșire. Separat, ambele programări cu matrici partajate, X și C, au reconstituit exact intrarea și ieșirea pe toate cele 2.794 de traiectorii cu 35 de pași unitari. Aceste probe sunt incluse în lotul mare. Banda furnizează numai controlul cerut și comparațiile.

## PROJECTED pe traseul unitar

Tariful orientativ este 42 T/M și 69 T/I pentru o inversă scalară formată, fără ștergere. Pătratele și operațiile liniare sunt gratuite. Testul funcțional calculează coeficienți. Modelul poate aplica interpolarea acelorași produse și refolosi inverse scalare. Nu reprezintă o numărătoare pe porți.

| Traseu | M dus + întors | I dus + întors | T în model |
|---|---:|---:|---:|
| 7→9 intern cu pachet | 152 + 152 | 9 + 10 | 14.079 |
| 0→9 închis, 5+4 | 239 + 240 | 10 + 18 | 22.050 |
| 0→35 cu refaceri locale, optimizat separat | 2.686 + 2.702 | 39 + 73 | 234.024 |
| 0→35 partajat C | 2.508 + 2.541 | 40 + 74 | 219.924 |
| 0→35 partajat X | 2.461 + 2.439 | 41 + 75 | **213.804** |

Depășirile locale sunt 7.959 și 1.704 T. La 0→9, cele 479 M ar da 20.118 T cu inverse gratuite. O singură frunză de nouă grade costă 22.500 T cu tariful I inclus. În totalul 0→35 intră un prefix 6+3 și altă programare, deci nu adaug rezultatele locale. Înlocuiesc integral cei 145.434 T din vechiul subtotal. Nu scad nici minimul de rang de 13.440 T, care nu fusese plătit, nici deschideri de probă. Cu inversele gratuite modelul X dă 205.800 T, iar la 108 T/I dă 218.328 T. Cu vechile S3, normalizarea de 6.084 T și minimul separat de 654 T, scenariul de bază ajunge la 332,750 B și depășește bugetul cu 50.718,339 T.

## Limita în modelul separat

Recurența din [recipisă](receipt.json) minimizează suma fiilor și transferului peste toate despărțirile contigue, cu frunze de lungime liberă. O separare după primul pas permite și inversarea directă a întregii serii. O origine nouă plătește ambele perechi până la ultima tăietură t, iar la origine zero numai V,W sunt suplimentare. Dacă L(t)=Σ(i+1) de la i=2 la t, aceste costuri sunt L(t)+L(t−1), respectiv L(t−1). Pentru rândurile terminale plătesc L(35) la dus. La retur, la gradul i≥2 calculez f cu 3 M și o inversă. La i≥3 mai ajung i−1 evaluări nenule pentru produsul f·D[1:], deoarece termenul său liber este cunoscut. La i=2 restul este 1.

Pentru inversa u=1/g folosesc u=g u². O precizie h≥⌈n/2⌉ permite completarea până la n cu două produse de mijloc pe parități. Încerc toate h<n. Pentru w rezultate și p intrări consecutive ajung p+w−1 produse prin interpolare transpusă sau mai puține prin calcul direct. Împărțirile triunghiulare separă două intervale de lungimi l,r. Partea încrucișată costă cel mult l+r−1 produse, respectiv și cel mult lr−1 când lipsește diagonala de decalaj 1.

Limita presupune module biliniare independente pentru operațiile din arbore, inclusiv etapele recurenței și scalările. Într-un modul, dacă ultima dintre w ieșiri rămâne de rang cel puțin p după adunarea oricăror ieșiri anterioare, trebuie p+w−1 produse. Într-o descompunere aleg w−1 coloane independente la ieșirile anterioare și elimin acei termeni din ultima ieșire. Pentru convoluții, antidiagonala extremă dă minorul necesar. Pe o paritate e la inversare, cu ultimul indice k și grad disponibil d, p=1+min(⌊k/2⌋,⌊(d−e)/2⌋). La împărțirea fără primul decalaj rămân cel puțin l+r−2 diagonale independente. În calculul relaxat ofer gratuit toate inversele, extragerea lui f și inclusiv un sens al refacerii matricilor.

Minimul astfel reoptimizat este **3.043 + 663 + 594 = 4.300 M**, adică **180.600 T**. La 285 B cu S3 păstrat depășește plafonul cu 10.776,339 T chiar înainte de normalizare. Cu ambele sensuri ale matricilor plătite limita este 192.864 T, iar cu ambele gratuite coboară la 165.774 T. Rezultatul privește exclusiv familia definită. Produse comune între module, alte reprezentări și înlocuirea comună a S3 rămân deschise.

Nu am construit porțile, semnele HMR, selecția coerentă a gradelor sau interfața la Chien. Lățimea totală, scorul și economia netă rămân necunoscute. [Handoff](handoff.json) · [Rezultate și costuri](receipt.json). Reproducerea folosește din acest director prefixul impus și comanda protejată din check.py.
