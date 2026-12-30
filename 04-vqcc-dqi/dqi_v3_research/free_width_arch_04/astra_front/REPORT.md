<!-- SPDX-License-Identifier: Apache-2.0 -->
# Transferul după trei avansuri la 889 de qubiți

**Verdict.** Circuitul de frontieră este exact pe cele două loturi și încape la 889 Q. Costă **19.836 T** pentru ambele intervenții dus–întors. Bugetul comun este strict sub 4.898,054259 T. Depășirea este de 14.937,945741 T. Nu propun un build. Chiar și modelul mai favorabil cu produse bilineare separate depășește bugetul înainte de calculul coeficienților mici din 1/a și de aplicarea pe T.

Pentru cele două intervenții de la m=18 și m=28 folosesc exclusiv controlul furnizat c, a=d₃[0..7], b=d₂[0..5] și T[0..1]. Restul de 55 de cuvinte rămân ocupate și inaccesibile. Cele 36 de auxiliare curate sunt întregul spațiu de lucru. La c=0 se cere identitatea pe cuvinte arbitrare, inclusiv pe divizori nuli. La c=1 sunt admise numai cele trei avansuri unitare din contractul fix RS [4095,4025,71].

## Predicția directă

Scriu A=(a₀,a₁), B=(a₂,a₃), C=(a₄,a₅), D=(a₆,a₇), x=a₀, s=a₁/x, p=s², q=(a₂/x)²+p² și t=(a₃/x)²+p³. Din x²/a = a (a/x)² (a/x)⁴ modulo z⁸ rezultă

    W₄₋₅ = C + p B + q A
    W₆₋₇ = D + p C + q B + t A.

Păstrez A și B. Înlocuiesc D și C în această ordine. La revenire inversez ordinea ca termenul p C să folosească din nou C inițial. Pentru t folosesc a₃ + p a₁ temporar în a₃. Produsul cu 1/x și ridicarea liniară la pătrat dau t. Pregătirea aceluiași 1/x servește și la scalarea perechii T.

Pun k=b₁/b₀ în locul lui b₁, g=a₁+x k în locul lui a₁ și scriu primele două poziții din d₁ în locul lui B. Avem L=x/b₀, M=g/b₀ și

    d₁[0] = a₂ + L b₂ + g k
    d₁[1] = a₃ + L b₃ + M b₂.

Pun h=1/d₁[0], l=h² d₁[1] + k h. Deoarece f₃=(x+g z)/b₀ și f₂=b₀(h+l z), u=(x+g z)(h+l z)+z². Trei produse de tip Karatsuba, câte unul viu, permit acumularea directă a coeficienților 6 și 7 din W u. Aceasta adaugă x² η. Circuitul nu citește și nu reconstituie cele șase cuvinte H. Verificarea pe cuvinte rezolvă separat seria scurtă ca martor numeric, fără acces din porți. Controlul este încorporat în h și l. Termenul z² este controlat separat.

La dus înmulțesc T cu x² înainte de acumulare și împart apoi prin A modulo z². Cum 1/A = A/x² modulo z², obțin A(T+η). Pentru divizor execut două actualizări scurte ale rândurilor și apoi le desfac. Se schimbă temporar a₂…a₅ în d₁ și b₂,b₃ în d₀. La m=18 ajunge b₃ pentru că d₀[0]=1. În fiecare actualizare păstrez temporar în al doilea coeficient al numărătorului valoarea modificată pentru calculul raportului. Înmulțirea de mijloc folosește toate intrările până la b₅, respectiv d₁[3]. Desfac modificarea abia la restaurarea rândurilor. Împart prin d₀ sub control. La întors înmulțesc întâi prin d₀ și apoi prin A, aplic aceeași adunare și împart prin x².

În afara ramurii active înlocuiesc diagonalele folosite la scalare cu unu. Inversa unui zero ocupat este definită drept zero în calculul temporar. Perechea k,g poate fi oricare pe ramura inactivă. Ambele valori h și l sunt atunci zero și termenul z² este dezactivat. Modificările necontrolate ale rândurilor se anulează în ordine inversă. Nu este necesară nicio promisiune asupra datelor inactive.

## VERIFIED · costuri măsurate în circuitul local

| Componentă pe sens | m=18, T | m=28, T |
|---|---:|---:|
| Pregătire W și scalare cu x² | 840 | 840 |
| Pregătire și restaurare k, g și primele două poziții din d₁ | 924 | 924 |
| Proiecție direct în T | 600 | 600 |
| Restaurare W și împărțire prin A | 894 | 894 |
| Recuperare și restaurare a patru poziții din d₁ | 876 | 876 |
| Recuperare și restaurare a porțiunii utile din d₀ | 624 | 708 |
| Aplicare d₀ | 54 | 264 |
| **Total pe sens** | **4.812** | **5.106** |

Circuitul pregătește de două ori coeficienții mici din d₁. Prima oară a₄,a₅ conțin W. A doua oară au revenit la valorile originale necesare la calculul lui d₀. Proiecția de 600 T luată singură presupune W, k, g și primele două valori din d₁ deja pregătite. Calculul complet al lui A(T+η) însumează 3.258 T pe sens și pe intervenție. Chiar numai recuperarea, folosirea și restaurarea lui d₀ în acest circuit consumă 2×(1.554+1.848)=6.804 T pe cele două intervenții. Acest ultim cost este specific implementării măsurate.

La vârf sunt vii toate cele 36 de auxiliare. De exemplu, o actualizare scurtă a rândului păstrează simultan inversul și două cuvinte ale raportului. La proiecție sunt vii h, l și un singur produs Karatsuba. Toate semnele HMR se achită înainte de încheierea fiecărui bloc.

## Limită pentru calculul în etape separate

În modelul în care fiecare contracție biliniară generică se tarifează separat la 42 T pe produs în corp, consider gratuite inversele, primele patru poziții din 1/a și întreaga acțiune finală pe T. Pentru fiecare raport socotesc numai cele două produse cu inversul cunoscut. Permit utilizarea comună a produsului care formează termenul de ordin unu din raport și a termenilor ce produc rândul anterior.

În această limită L și M sunt tratate ca argumente generice ale contracției cu rândul. Nu impun ordinea cauzală în care L b₁ este necesar pentru a obține M. Acord deci posibilitatea de a grupa aceste ieșiri, dar nu permit ca produsele cu inversul să facă și ele parte din aceeași contracție. La fel, argumentul format din pătratele coeficienților mici ai inversului este generic în etapa de paritate. O identitate care exploatează dependența lor de a ar ieși din această clasă.

Pentru f₃, contracția comună produce L b₁ și L bᵢ + M bᵢ₋₁ pentru i=2…5. Matricea din b₁…b₅ are cele două coloane date de vectorul de intrare și deplasarea lui cu o poziție. Spațiul are dimensiune cinci. Matricele de rang unu apar numai când vectorul este multiplu al ultimei axe, deoarece deplasarea este nilpotentă. Prin urmare cinci matrice de rang unu nu îl pot genera. Sunt necesare cel puțin șase produse. Analog, la f₂ cu m=28 sunt necesare patru. La m=18 ieșirile de indici 0 și 2 au dimensiunea trei după aplatizarea în operandul lung. Trei produse sunt suficiente și necesare.

Pentru cele două parități ale lui 1/a consider o singură contracție cu operand scurt comun. În fiecare canal, rândurile matricei care acționează pe cei patru coeficienți pătrați sunt

    V = (v₂, v₁, v₀, 0)
    U = (v₃, v₂, v₁, v₀).

Scriu S pentru deplasarea la stânga cu zero la sfârșit. Spațiul celor două canale este nucleul de dimensiune 8 al funcției (V,U) ↦ V + S U, aplicată pe fiecare canal. Presupun că nouă matrice de rang unu generează un spațiu ce include acest nucleu. Imaginile lor sunt toate multiplii unei singure matrice J de mărime 2×4. La un generator cu factor de linie w, fiecare rând al imaginii este o combinație de w și S w. Când w nu este pe prima axă, acești doi vectori sunt independenți, deci imaginea generatorului este nenulă. Dacă J are rang doi, toți acești w se află în spațiul rândurilor lui J. Împreună cu prima axă obținem cel mult trei dimensiuni din cele patru cerute de U. Dacă J are rang unu, coeficienții lui w din cele două canale în V stau pe o singură dreaptă, coloana lui J. După eliminarea primei coordonate a lui V, generatorii de pe prima axă dispar, deși ambele canale trebuie generate independent. Cazul J=0 este imposibil direct. Rezultă minimum zece produse chiar cu operandul comun.

Numărătorul u are rang cel puțin trei prin cele trei ieșiri independente. Ultima proiecție are rang cel puțin patru prin aplatizarea pe cele patru poziții din 1/a. Rezultatul este 8+5+3+10+4=30 produse la m=18 și 8+6+3+10+4=31 la m=28 pe sens. Numai aceste etape costă cel puțin 5.124 T dus–întors. Limita privește exact separarea descrisă și folosirea aceleiași structuri în ambele sensuri. Nu tratează operații fuzionate între etape, circuite binare generale sau o schimbare a interfeței.

## PROJECTED · înlocuirea în arbore

Pentru termenii mici din r=1/a, identitatea r=a r² reduce costul la cinci produse. Pentru j=2,3 rezultă rⱼ=aⱼr₀²+aⱼ₋₂r₁². Interpolarea transpusă livrează cele patru poziții din d₁ cu cinci produse și cele două din d₀ cu trei produse la m=28. La m=18 păstrez două produse pentru un singur coeficient. Aceste etape împreună cu rapoartele ating tarifele de 8 și 5 sau 6 de mai sus.

Pentru precizarea costului produsului de mijloc, fie X de lungime n și F de lungime r≤n. În n puncte distincte p formez prin operații liniare valorile λₚ date de Xᵢ=∑ₚ pⁱ λₚ pentru 0≤i<n. Atunci coeficientul r−1+j din XF este

    ∑ₚ pʲ λₚ (∑ᵢ₌₀ʳ⁻¹ pʳ⁻¹⁻ⁱ Fᵢ),    0 ≤ j ≤ n−r.

Sunt n produse variabile. Pentru fiecare paritate, X este lista de cinci poziții cu un zero la început urmat de patru coeficienți din a, iar F are patru poziții. Ultima proiecție are n=4 și r=3. Astfel limitele 10 și 4 sunt atinse în clasa respectivă.

Calculul pe cuvinte ajunge astfel la 39+42=81 produse pe sens față de 43+47=90, la care se adaugă 3+4 inverse. Nu am convertit acest program pe cuvinte în tariful circuitului măsurat.

În fiecare rând de mai jos păstrez aceeași bază de 88.022−2×(467+563)=85.962 T și înlocuiesc o singură dată cele două intervenții. Scorurile globale includ ipotezele favorabile rămase pentru restul arborelui.

| Scenariu | T adăugate dus–întors | T de înlocuire | Scor global B |
|---|---:|---:|---:|
| Limită inferioară, etape bilineare separate | 5.124 | 91.086 | ≥300,212722 |
| Program pe cuvinte, inverse și alte costuri gratuite | 6.804 | 92.766 | 301,794406 |
| Circuit local complet din acest dosar | 19.836 | 105.798 | 314,063750 |

Pragul de 300 B ar cere combinarea unor etape dincolo de acest model sau schimbarea reprezentării. Limita de 5.124 T nu exclude aceste variante. Singurul rezultat certificat rămâne arhiva #76, 306,231705418 B la 889 Q.

## Verificare

Programul check.py verifică în ordine probele ponderate, istorice și dirijate ale fiecărui sit. Pentru fiecare lot compară ieșirea fizică și inversa, achitarea separată a fiecărui semn HMR, o fază martor și curățarea spațiului de lucru. Contabilitatea separă circuitul local de proiecția obținută prin înlocuirea exclusivă a celor două transferuri. Formarea controlului, ramurile excepționale și nodurile lungi sunt în afara circuitului.

| Sit | Active ponderate | Active istorice | Active dirijate | Identități | HMR pe sens | Perechi semn–intrare |
|---|---:|---:|---:|---:|---:|---:|
| m=18 | 102.293 | 14 | 185 | 586 | 900 | 185.540.400 |
| m=28 | 64.708 | 10 | 145 | 38.215 | 996 | 205.331.376 |

Cele 206.156 de aplicări pe intrări au produs zero erori de valoare, fază sau restaurare. Fiecare dintre cele 390.871.776 de perechi semn–intrare a fost verificată. Bitul de control și toate cele 16 cuvinte accesibile sunt comparate pe ieșire și la retur. Celelalte 55 de cuvinte intră în lățimea ocupată, fără indici utilizabili în circuit. Amprentele SHA-256 pentru fiecare lot, intrare și ieșire, precum și numărul de porți sunt în receipt.json. Interfața și costul comun pentru integrare sunt în handoff.json.

Rulare în directorul alocat, cu mediul din contract, prin `python -I -B ..\guard.py check.py`.
