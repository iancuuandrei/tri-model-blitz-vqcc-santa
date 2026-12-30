<!-- SPDX-License-Identifier: Apache-2.0 -->
# Proiecțiile, opririle și pivoții

Lucrăm pe circuitul de corecție a erorilor din instanța DQI fixă. Numărătoarea folosește o poartă CCX sau CCZ drept o unitate T în simulările locale. Testele pentru fazele HMR verifică separat coeficientul fiecărui rezultat de măsurare pe fiecare intrare. Fixarea rezultatelor de măsurare nu schimbă datele în aceste circuite. Toate estimările de scor rămân condiționate de o integrare completă.

## Proiecția cu control păstrat

Pentru o tăietură la k, partea triunghiulară înmulțește cele patru cuvinte proaspete T cu A modulo z⁴. La coeficientul j se adaugă

    Wⱼ = Σ_{i=j}^{k−1} Aᵢ₊₁ R_{k−1+j−i}.

Circuitul vechi folosește k+3 produse de interpolare și o mască de 12 biți pe produs. Pentru o intrare inactivă, toate cele patru ieșiri rămân exact T. Cele 450 T pentru partea triunghiulară sunt identice în [experimentul nou](pool64.py).

**VERIFIED.** Scriem corpul ca L = K[u] cu K = GF(64), u² = u + δ. Notăm cu W(x,y) aceeași aplicație biliniară peste K. Pentru x=A[1:] și y=R calculăm pe rând

    L₀ = W(x₀,y₀)
    L₁ = W(x₁,y₁)
    L₂ = W(x₀+x₁,y₀+y₁)
    W(x,y) = (L₀ + δL₁) + u(L₀+L₂).

Fiecare L ocupă temporar exact 4×6 = 24 qubiți. O singură mască de șase biți pe cuvânt livrează L₀ în ambele jumătăți prin conjugarea cu o sumă liniară. Pentru δL₁ conjugăm cu înmulțirea prin constanta nenulă δ. După măsurarea fiecărui L, plătim semnele HMR direct din coeficienții sursei prin CZ condiționate clasic. Nu avem nevoie să reconstruim niciun produs. Intrările x și y rămân disponibile până la ultima plată.

Interpolarea este exactă deoarece k+3 ≤ 36 ≤ 64. Dacă xᵢ = Σₚ pⁱ lₚ pe k+3 poziții, cu ultimele trei poziții ale lui x completate cu zero, atunci

    Wⱼ = Σₚ pʲ lₚ (Σᵣ p^{k−1−r} yᵣ).

Matricea Vandermonde este inversată și verificată peste K. Costul este 450 + 3×15(k+3) + 72 = **45k + 657 T** pe sens, față de 54k+612. Ambele sensuri pentru k impar între 9 și 33 economisesc împreună 3.744 T. Starea de intrare și ieșirea au aceleași amprente ca porturile din runda 06. Economia se aplică numai acestei interfețe.

## O singură proiecție, inclusiv pentru grade mai mici

După ce s-au procesat primele 2k momente, fie m gradul atins și h=k−m. În reprezentarea rundei 06 avem (A,B,e), cu lungimi m+1, m, 2h. La această frontieră e[:h] este zero. Dacă ar exista un prim nenul la indicele i<h, saltul i+1 ar fi încă posibil și gradul ar fi fost avansat. Proprietatea este valabilă și la o oprire definitivă.

Fie p gradul efectiv al lui A în z, eventual mai mic decât m. Folosim n=2k și

    R = ( S[:m−p], S[n−p:n] )
    Â = ( A, e[:h] )
    Ř = ( e[h:], R ).

La m=0, R și B sunt goale. Cele două rânduri completate ocupă k+1 și k poziții. Toată informația din e se păstrează. Orice loc din Ř care diferă de un moment din ultimele k are coeficient zero în produsul median. Într-adevăr, pentru 1≤i≤p și j≥0, k+j−i≥k−p. Astfel, la orice grad, asupra celor patru cuvinte T se aplică aceeași operație triunghiulară plus același produs median, cu Â₀=A₀ nenul. S-a eliminat bitul de activare al acestei proiecții.

[Programul](padded.py) folosește 852 de fire de date, 6 de grad și 24 auxiliare în timpul proiecției. Inversa intră în cele 24. Costul intern este 42(k+12) T. Formarea și ștergerea inversei costă 66 și 36 T pe fiecare sens. În total, 36.036 T interne și 38.688 T cu aceste operații. Este un port diferit de cel al lui pool64. Cele două reduceri nu se însumează.

**Limita implementării.** Pregătirea reprezentării R recuperează numărătorul din A și B prin transpunerea lanțului de câturi. Întoarcerea folosește e și recurența în sens descrescător, cu împărțire la Aₚ. Aceste calcule sunt efectuate pe cuvinte. Testul verifică toate datele recuperate și absența accesului la momentele istorice în calculul propriu-zis. Nu rezultă un cost fizic pentru schimbarea B↔R.

## Gradul în timpul pivoților

În [formatul pentru pivoți](align.py) ordinea este diferită. Pentru h>0 folosim

    Â = ( e[:h], A )
    B̂ = ( e[h:], B ).

La h=0, rândurile sunt A și B. Primul nenul al lui Â se află exact la h deoarece A₀ este nenul. Restaurarea obține m=k−h și reface e din cele două prefixe. Trecerea dintre formate și rutarea unui salt se fac logic. Niciun contor suplimentar nu este transmis programului de porți al pivotului. [Testul de coliziune](aliases.py) reia două intrări de greutate 27 din audit, care aveau cadre intercalate identice de la 9 până la 17 și grade diferite. Verifică separat și toate combinațiile de tăietură, grad și scară nenulă.

## Două strategii pentru control

Prima [selectează perechea](routed.py) numai dacă ambii pași sunt unitari. La intrare punem P=A·E mod z³. Un pas produce D=fA+z²B, cu f=(AE)⁻¹ mod z². Atunci

    z² A E′ = D E + 1
    N = P₁² + P₀P₂ + P₀² B₀E₀.

Pentru Â₀ și E₀ nenule, E′₀ este nenul exact când N este nenul. Primul predicat este [P₀≠0][N≠0]. La ieșire, cu A,B rândurile curente, predicatul este [A₀≠0][B₀≠0][M≠0], unde

    M = B₀² A₂ + B₁² A₀ + B₀(A₁B₁ + A₀B₂).

M este vechiul termen constant din penultimul rând, înmulțit cu B₀². La o oprire gradul incomplet se vede din primul rând. Un ultim salt mai mare decât unu se vede din al doilea rând. Dacă primul dintre cei doi pași a fost un salt, M este zero. La retur ordinea testelor se inversează. Fiecare predicat este calculat numai din partea curentă. Costul total este 26×(580+290) = 22.620 T, fără tariful ramurilor de salt.

A doua strategie [testează fiecare pas](units.py). Activarea devine [Â₀≠0][E₀≠0] înainte, respectiv [Â₀≠0][B̂₀≠0] după pas și după tratarea excepțiilor. Dacă noul grad a fost atins printr-un salt, primul coeficient al cofactorului este zero, deci bitul este șters și pe aceste trasee. Fiecare test de două cuvinte cere 11 + 12 + 11 = 34 T. Primul pas păstrează două poziții suplimentare de reziduu. La o oprire interioară ele trebuie transformate și la saltul care ajunge ulterior în fereastră.

Am preluat [programarea pe două rânduri](../max_hmr/check.py) și am separat plata celui de-al doilea cuvânt al împărțirii, fiindcă masca pasului următor poate fi alta. Se formează încă o mască de 12 biți pe pereche la dus. La ultimul rând al inversei, care nu mai are transfer de coadă, se păstrează explicit cuvântul dezactivat pentru plata HMR. Un test de stres a prins eroarea dacă se elimină această operație.

## Ce verifică traseul mixt

Rezultatele celor 71 de cuvinte simulate sunt citite efectiv după porți. Segmentele pe cuvinte alimentează segmentele următoare. Amprentele separă probele ponderate, istorice și dirijate. La ieșire se transmite numai (D,K) și se recuperează gradul din D. Controlul prefixului, schimbările de format, salturile și ieșirea rămân operații pe cuvinte. Corectitudinea HMR și vârfurile Q sunt măsurate local pentru porțile simulate. Lățimea totală și scorul unui circuit de competiție rămân necunoscute.
