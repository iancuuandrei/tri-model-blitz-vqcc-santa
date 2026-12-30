<!-- SPDX-License-Identifier: Apache-2.0 -->
# Prima fereastră de patru cuvinte la gradul 25

**Verdict local VERIFIED.** Pentru acțiunea omogenă obțin **636 T pe sens la 889 Q**, cu inversa mascată păstrată. Reducerea față de 660 T este 24 T pe sens. Operația folosește două momente de acces și cere același bit de activare la ambele. La dreapta nu citește vechiul D.

**Decizie de ansamblu.** Fără build. În bugetul de 1.271 T rămân 635 T pe sens dacă activarea comună este disponibilă. Am măsurat separat producerea și ștergerea activării, precum și un circuit care produce inclusiv corecția. Fiecare depășește bugetul. Scorul certificat rămâne cel al arhivei #76. Nu atribui o economie netă.

## 1. Două momente de acces

Toate seriile din această secțiune sunt modulo z⁴. Notăm cu X fereastra inițială E[14:18], cu D numitorul de la gradul 18 și cu A numitorul de la gradul 25. Pentru c=1 avem D₀=1. Împărțirea se poate face înaintea avansurilor, deoarece primele șapte avansuri care consumă numai E[:14] nu depind de X.

În dispunerea fizică a rândurilor, coeficienții A₁, A₂, A₃ vor ocupa cuvintele 50, 45, 46, numerotate de la zero. La intrare aceste locuri conțin U=(E₁₃,E₈,E₉). Fereastra X ocupă cuvintele 51–54. La stânga aplic

    bᵢ = Uᵢ + c (Dᵢ + Uᵢ),   i=1,2,3
    Z = X / (1 + b₁ z + b₂ z² + b₃ z³).

După primele șapte avansuri, la dreapta aplic

    a = 1 + c + c A₀,      a⁻¹ = 1 + c + v,      v = c/A₀
    X' = (a + A₁ z + A₂ z² + A₃ z³) Z.

Pe ramura activă rezultă AX/D. Când c=0, cele trei locuri fizice au rămas U. Cele două operații se anulează exact chiar dacă fereastra conține date. În 1.063 dintre cele 1.279 de intrări oprite valoarea intermediară diferă de X. Toate revin la X la ieșire. Un apelant care consumă fereastra între cele două momente sau activează parțial cele șapte rânduri pe ramura oprită ar încălca ipoteza. La întors se inversează ordinea, iar fiecare triunghi își inversează sensul.

### Costul celor două triunghiuri

La împărțire, actualizez mai întâi al doilea cuvânt cu b₁ ori primul. Pentru perechea inferioară deja actualizată (x,y) adaug în perechea superioară

    p = b₂ (x+y),    q = (b₁+b₂) y,    r = (b₂+b₃) x
    (p+q,p+r) = (b₂ x + b₁ y, b₃ x + b₂ y).

Închei cu b₁ ori al treilea cuvânt adăugat în ultimul. Păstrez selecția lui b₁ pentru ambele capete. Al doilea auxiliar conține pe rând b₂ și b₂+b₃. După ștergerea lui b₂, selectez direct b₂+b₃ din sumele brute. Fiecare selecție se șterge prin HMR cu plata semnelor pe factorii originali. Astfel folosesc cel mult două cuvinte curate simultan.

| Operație măsurată, pe sens | Produse în corp | T de selecție | T total | Semne HMR |
|---|---:|---:|---:|---:|
| Împărțire la gradul 18 | 5 | 36 | 246 | 36 |
| Înmulțire la gradul 25 | 9 | 12 | 390 | 60 |
| Acțiune omogenă | 14 | 48 | **636** | 96 |

La dreapta patru produse sunt scalări. Pentru fiecare, auxiliarul cu vechea valoare se șterge folosind inversa diagonalei și noua valoare. Ceilalți cinci termeni folosesc direct coeficienții stricți ai lui A. Cele 12 fire ale lui v sunt protejate, inclusiv în proba de la stânga, unde pachetul opțional c/D₀ se copiază liniar din c. Dispunerea este 71×12+1+12+24=889 Q.

**Limită restrânsă.** În descompunerea fixă în două perechi, cu actualizări exterioare separate și blocul de trecere calculat biliniar, fiecare bloc de trecere cere cel puțin trei produse. Matricea ((b₂,b₁),(b₃,b₂)) are trei direcții independente, iar fiecare produs dintre o formă în b și una în (x,y) aduce o singură direcție. Împreună cu cele două produse exterioare pentru fiecare triunghi și patru scalări independente rezultă cel puțin 14 produse în acest model. Cu selecții explicite de cuvinte, diferența arbitrară D[1:4]+U are trei cuvinte independente, iar diagonala de la dreapta mai cere unul. Tariful de 636 atinge această limită pentru familia precizată. Argumentul nu se aplică unei alte codificări, unor coeficienți corelați exploatați la nivel de bit sau unor produse partajate cu rândurile.

## 2. Activarea și curățarea

Am primit drept condiție inițială g faptul că s-au putut face trei avansuri ordinare până la 21. Circuitul calculează c pentru 25 din g și din datele de la 18. Variabila level este folosită pentru g și pentru comparația independentă cu c. Nu furnizează c circuitului.

Pentru starea (D,q,E) definim seria L=DE/(1+z²qE). Dacă următorul numitor este F=fD+z²q și z²DP=FE+1, atunci

    1/L = (1/E + z²q)/D = f + z² P/E
    F P/(1 + z² D P) = P/E.

Așadar după schimbarea inițială de coordonate, fiecare pas constă în inversarea seriei și eliminarea primilor doi coeficienți. Cei șapte pivoți rămân chiar pe pozițiile pare 0,2,…,12 din prefix. Primii trei sunt acoperiți de g. Fac conjuncția lui g cu testele de nenulitate pentru ultimii patru și desfac întregul calcul. Un pivot nul se înlocuiește temporar cu 1, folosind un bit martor restaurat. Această extensie rămâne reversibilă pe intrările deja oprite.

Pentru inversarea unei serii cu termen inițial a, împart coada la a, inversez seria normalizată U și împart coada rezultată încă o dată la a. Las pivotul a în loc, iar la prima împărțire prin D folosesc 1/a drept coeficient constant. În caracteristică doi, U¹⁶=1 modulo z¹³, deci U⁻¹=(U⁵)³. Pentru U ↦ U·U^(2^r) parcurg gradele descrescător și folosesc numai coeficienți încă nemodificați. Ridicările la pătrat sunt liniare. La întors desfac produsele în ordine inversă.

| Operație de control | T dus | T întors |
|---|---:|---:|
| Calculul lui c din g și refacerea registrului inițial la întors | 19.808 | 19.808 |
| Adaptarea portului pentru a reține g și v, cu 24 de fire libere | 12 | 12 |

Pe ramura activă g=1. Pot păstra g în bitul inițial cunoscut al lui D₀, care rămâne 1 pe acea ramură. Pe ramura oprită recuperez g din același loc. La ieșire, un CCX și testul de zero pe v restabilesc g și elimină c, deoarece c=[v≠0]. La întors reconstitui c. Chiar înaintea adaptării, portul are c și v, cum cere triunghiul. Dacă la ieșire sunt necesare simultan g și c, trebuie rezervat încă un bit sau refăcut testul. Costul de 12 T se contabilizează separat față de 636.

**Domeniu de cost.** Pregătirea inițială a lui g și eliberarea finală în amonte sunt necunoscute. Se adaugă la 19.808+12 T pe sens în interfața simulată. Ca sensibilitate PROJECTED, dacă ar fi disponibilă doar admiterea la gradul 18, s-ar putea testa și primii trei pivoți din aceeași transformare. La tariful circuitului fiecare test adaugă 11+11 T pentru producerea și ștergerea indicatorului și 1 T pentru conjuncție, deci 69 T suplimentari pe sens. Această modificare și admiterea la 18 nu au fost simulate. Nu se însumează alternativa cu o altă pregătire a lui g.

## 3. Prețul unei corecții reale

Pentru W=(A·E[:14])[14:18] și P=W/D modulo z⁴ este necesar Y=AX/D+P. P a fost nenul în toate cele 101.799 de cazuri active. Am folosit aceleași rânduri cu inversa de 69/39 T și două lungimi de prefix. Traseul scurt consumă 14 cuvinte. Cel extins tratează toate cele 18 cuvinte și produce Y. Ambele refac integral datele la întors. P calculat clasic intră numai în comparațiile de referință.

| Traseu fizic | T dus | T întors |
|---|---:|---:|
| S, cele șapte rânduri pe 14 cuvinte | 23.091 | 23.121 |
| H, aceleași rânduri cu acțiunea omogenă și adaptarea de 12 T | 23.739 | 23.769 |
| Rânduri extinse la 18 cuvinte | 35.115 | 35.157 |
| L, rândurile extinse cu adaptarea de 12 T | 35.127 | 35.169 |
| Diferența între rândurile de 18 și cele de 14 cuvinte | **12.024** | **12.036** |

H și L pornesc după stabilirea lui c. Dacă se cere o translație izolată pe portul final, compunerea L∘H⁻¹ adaugă P și restaurează operanzii. Din costurile celor două trasee rezultă 58.896 T la dus și 58.908 T la întors. Nu adaug aceste sume încă o dată la diferența dintre lungimi. În compunere, cele două apariții inverse ale lui H se anulează. Extinderea directă include deja acțiunea omogenă, corecția și curățarea. Aceste măsurători privesc șapte rânduri consecutive, fără presupunerea că prefixul segmentat al arhitecturii compacte ar avea același cost.

## 4. Compunerea celor două avansuri următoare

**VERIFIED pe cuvinte.** Scriem J pentru reducerea modulo z² și Z=X/D=Z₀+z² Z₁, unde Z₀, Z₁ sunt perechi. Pentru F=f₈A+z²B definesc

    R = J(A Z₀) + J(P)
    K = (A Z₀)[2:4] + P[2:4]
    Y = R + z² (J(A Z₁) + K).

Urmează J(F)R=1. Din z²A E₈=F Y+1 rezultă pentru V=J(E₈)

    Q = J( (F·(R+z²K))[2:4] / A )
    V = J(F Z₁) + Q.

Astfel, pe perechea superioară, înmulțirea cu A din prima legătură și împărțirea prin A din rândul următor se anulează. Inversa este Z₁=J((V+Q)/F), Z₀=J((R+J(P))/A). La al doilea avans, G=f₉F+z²A satisface J(G)V=1. Am verificat F, V, G, ambele perechi recuperate și comparația cu avansurile complete acolo unde acestea există. Formula pentru Q încă necesită R și K după stabilirea lui F. Nu am convertit-o în porți și nu atribui cost, lățime sau economie acestui calcul pe cuvinte.

## 5. Acoperire

| Lot | Intrări | Active la 25 | Identitate la 25 | Active la 26 | Active la 27 |
|---|---:|---:|---:|---:|---:|
| Ponderat | 102.400 | 101.683 | 717 | 100.865 | 99.025 |
| Istoric | 14 | 14 | 0 | 14 | 14 |
| Dirijat | 664 | 102 | 562 | 84 | 68 |
| Total | **103.078** | **101.799** | **1.279** | **100.963** | **99.107** |

Pe 1.206 intrări inactive fereastra inițială era nenulă. Am verificat toate cele 71 de cuvinte, inversa transmisă, indicatorii, fazele martor, semnele HMR, eliberarea auxiliarilor și restaurarea. Trasarea comună a celor două variante cu o singură pregătire și o singură eliberare a controlului are 157.420 T și 20.474 semne, adică **2.110.418.972 perechi semn–intrare**, cu zero erori. Dintre acestea, 19.790.976 aparțin celor două triunghiuri izolate. Totalul trasării este doar volumul verificat, fără semnificație de cost pentru o singură trecere a algoritmului.

Reproducerea se face din acest director cu prefixul de mediu al consiliului și comanda protejată `python -I -B ..\guard.py check.py`. Fișierele `receipt.json` și `handoff.json` conțin defalcarea, amprentele și limitele de integrare.
