<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două perechi într-o singură schimbare de stare

**VERIFIED, algebră și valori.** Lucrez în corpul cu modul 0x1053, cu Sᵢ=Σgₓxⁱ, x≠0, gₓ=xeₓ≠0. Ordonez numeric pozițiile și completez la stânga cu perechi (0,0). Fiecare bloc de r locuri active, cu r impar de la 35 la 5, scoate primele două sloturi (a,u),(b,v). Pe ieșire, Rᵢ=Sᵢ+uaⁱ+vbⁱ la 0≤i<2r−4. Termenul unui slot nul este zero și la i=0.

## 1. Alegerea celor patru cuvinte păstrate

Operația care rămâne de sintetizat este

    Pᵣ(S₀,…,S₂ᵣ₋₁) = (R₀,…,R₂ᵣ₋₅, S₀,S₁,S₂,S₃).

Apoi patru XOR-uri de câte 12 biți lasă în ultimele patru cuvinte momentele Tⱼ=uaʲ+vbʲ. Cum avem întotdeauna 2r−4≥4, toate controalele sunt vii. Circuitul E₂ produce (T₀,T₁,a,u). Adun (u,ua) peste primele două cuvinte și E₁ convertește (v,vb) în (b,v). Acest circuit este implementat în [interval.py](interval.py). Nu primește poziții, amplitudini sau rangul drept intrări. Cele 66 de momente R sunt starea cerută pentru perechea următoare.

**De ce Pᵣ are inversă pe promisiune.** Din R și primele patru momente păstrate recuperăm T₀…T₃. Patru momente determină cel mult două puncte prin Vandermonde. R determină cel mult r−2 puncte la fel. Fiecare dintre cele două secvențe se extinde unic până la 2r momente. XOR-ul reconstruit este S. Pentru orice valoare fixată a celor patru momente păstrate, funcția parțială injectivă între registre de dimensiune egală poate fi completată la o permutare. Acesta este un argument de existență. Etapa Pᵣ include identificarea reziduului și efectul tuturor actualizărilor. Implementarea sub buget rămâne deschisă.

La r=35, 90.193 din cele 102.400 de probe ponderate nu au perechi reale la ieșirea imediată, 9.351 au una și 2.856 au două. Toate parcurg aceleași porți din partea realizată. Nu am proiectat un cost de circuit bazat pe evitarea ramurilor rare.

## 2. Referința care primește exclusiv momente

Algoritmul de valori pentru Pᵣ din [interval.cpp](interval.cpp) folosește fracția H=Σ SᵢX^(−i−1)=N/D, unde D=∏(X+x) este monic de grad k și N=ΣgₓD/(X+x). La fiecare rădăcină N(x)=gₓD′(x)≠0. În cazul vid iau D=1, N=0.

Fie n=2r și L=Σ₀ⁿ⁻¹ SᵢX^(n−1−i). Inițializez rândurile (d,p)=(0,Xⁿ),(1,L) și transform simultan ambele coloane cu împărțirile euclidiene ale lui p. Mă opresc la primul p de grad sub r. Identitatea p=dL+ñXⁿ este păstrată. Dacă notăm prin minus rândul anterior, grad d=n−grad p₋≤r, prin inducție pe gradele câturilor. Deoarece DL+NXⁿ are grad <k, termenul Xⁿ(ñD+dN)=pD+d(DL+NXⁿ) are grad <n, deci este zero. Determinantul d ñ₋+d₋ ñ este 1. Rezultă că d și ñ sunt coprime și proporționale cu D,N. Nu presupun niciun minor intermediar nenul.

Scriu λ pentru coeficientul dominant al lui d și definesc B=λd₋, A=p/λ. Avem NB≡1 mod D și

    A / D  =  Σⱼ≥₀ Sₙ₊ⱼ X^(−j−1).

La fiecare rădăcină reală, B(x)D′(x)=1/gₓ. În caracteristică doi derivata unui polinom este un pătrat. Folosesc

    U² = (DB)′,       deg U < k,       U(x) = 1/√gₓ.

### Actualizarea fără produsul lung DB

Inițial U=0. La o împărțire cu cât q, rândurile d₋,d se schimbă în d,d₋+qd. Astfel noua derivată a produsului este derivata veche plus q′d². Actualizez direct U ← U + √(q′) d. Înmulțirea finală a unui rând cu λ și a celuilalt cu 1/λ nu schimbă produsul. Pentru q de grad unu, √(q′) este scalar. Salturile mai mari se tratează cu toate monomurile impare din q. În lotul ponderat inițial, 771 de intrări au avut un salt mai mare decât unu. În cazurile dirijate maximul a fost 35.

Pentru selecția clasică evaluez D pe puncte în ordinea cerută până la obținerea celor max(0,k−r+2) poziții reale. Din U recuperez g=1/U(x)². În lanț, pornesc după ultimul punct deja extras, cunoscut din ieșirea anterioară, pentru a scurta simularea clasică. Pornirea de la 1 dă aceeași selecție. Această ieșire anticipată nu este o operație cuantică. Referința izolată din [dual.cpp](dual.cpp) începe de la 1. Împărțirea este sigură la rădăcinile reale. Dacă D₁ este produsul rădăcinilor rămase, U₁=U mod D₁ rezultă prin unicitatea interpolării. Aceasta oferă și o stare reutilizabilă între niveluri, dacă va exista o conversie și o reducere în loc suficient de ieftină.

### Retur fără selecție

Pentru a extinde n momente, folosesc A și D din aceeași reducere. Notez dᵢ=D[k−i] și aᵢ=A[k−1−i], cu zero în afara plajei. Atunci

    fₜ = aₜ + Σ₁≤ⱼ≤ₜ dⱼ fₜ₋ⱼ,      fₜ = Sₙ₊ₜ.

La retur aplic această formulă atât pentru R cu n=2r−4, cât și pentru T cu n=4. Am nevoie de patru valori noi pentru R și 2r−4 pentru T. Reunirea prin XOR recuperează S. Funcția insert nu primește rândul inițial, perechile sau lista rădăcinilor. Toate operațiile euclidiene sunt referințe de valoare fără cost T, lățime cuantică ori verificare HMR atribuite.

## 3. Alternativa în care sunt păstrate ultimele patru momente

[bridge.py](bridge.py) realizează un alt contract pentru r=35. În primele 66 de cuvinte sunt coeficienții a două polinoame monice respectiv reziduale, D*=X^(33−k′)D și A*=X^(33−k′)A, pentru cele k′ puncte rămase. Termenul dominant al lui D* este implicit. D* și A* ocupă câte 33 de cuvinte. Fracția A*/D* descrie momentele reziduale de la indicele 66. Rădăcinile nenule și valorile lor determină și momentele anterioare, deoarece fiecare x este nenul. Pregătirea acestor 66 de cuvinte și conversia înapoi în momente sunt operații lipsă.

Cele patru cuvinte de schimb sunt S₆₆…S₆₉. Luăm f₀…f₃ din recurența de mai sus. Sunt necesari doar coeficienții a₀…a₃ și d₁…d₃ ai polinoamelor deja stocate. f₀ este a₀. Două cuvinte temporare țin f₁ și f₂, iar f₃ se adună direct în ultima țintă. Sunt șase produse, 252 T. Pentru a elibera temporarele, întâi șterg partea liniară, apoi măsor f₂ și f₁ în această ordine și rambursez toți factorii fiecărui bit cu CZ condiționate.

Rezultă momentele celor două perechi cu valori scalate ua⁶⁶ și vb⁶⁶. Aplic E₂, actualizarea și E₁ ca mai sus. Pentru a împărți în loc o valoare la x⁶⁶ folosesc două transferuri cu același invers, deoarece 66=2+64. Frobenius este liniar pe biți. Un slot cu poziție zero are valoare zero. La inversare ambele transferuri sunt înmulțiri.

| VERIFIED, porți pe sens pentru alternativa cu D*,A* disponibile | T |
|---|---:|
| XOR cu cele patru valori extrapolate | 252 |
| E₂ cu 36 de fire suplimentare | 1.148 |
| Actualizare și E₁ | 159 |
| Revenire de la cele două scalări | 318 |
| Total | 1.877 |

Registrul [bridge.json](../receipts/bridge.json) conține ambele sensuri, vârful de 876 de fire și corecțiile individuale. Testul algebric separat [dual.json](../receipts/dual.json) primește S în direcția înainte și doar cele 66 de momente plus cele două perechi la retur. Niciuna dintre variante nu folosește această referință ca dovadă a unui preț de conversie.

## 4. Modul în care încape E₂ la vârful de 876

E₂ anterior avea nevoie de un indicator și de 36 de fire pentru transfer. În varianta îngustă, când inversul și inversa normei sunt deja vii, eliberez un singur bit din norma n folosind HMR. Norma lui α+βc este α²+αβ+(c²+c)β². Într-o componentă binară fixată, partea biliniară se scrie ca suma celor șase biți ai lui α înmulțiți fiecare cu o formă liniară în β. Refac bitul după fiecare grup de transferuri la costul a șase CCX. În cele șase grupuri ale lui E₂ rezultă 36 T în plus. Au fost testate toate cele 4.096 de intrări în identitatea de un bit. Toate corecțiile de fază folosesc numai factori vii.

La primele trei blocuri costul terminației scurte este astfel de 1.307 T pe sens. După șase sloturi împachetez câte două poziții, începând cu toate cele șase. Costul stării scade la 855−3i fire pentru i poziții împachetate. Următoarele treisprezece terminații pot folosi E₂ de 1.112 T și au fiecare costul 1.271 T pe sens. Înainte de E₃ starea ocupă 759 de biți și la fază 750. Se folosesc exact aceleași măști și aceeași intrare ca în registrul verificat al rundei precedente. [Testul lanțului](interval.py) reexecută porțile de conversie și împachetare și preia separat rezultatul scanării de fază din runda 2.
