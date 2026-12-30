<!-- SPDX-License-Identifier: Apache-2.0 -->
# Ieșire Chien fără inversare modulară la capătul fracției Stieltjes

**Rezultat pe cuvinte.** Inversez ordinea blocurilor complete și obțin numărătorul pe al doilea rând. Apoi construiesc coeficienții pentru Chien prin pătrări și împărțiri cu divizor monic. Algoritmul evită inversarea modulară prin Euclid sau prin exponențierea unei unități. C reprezintă matematic inversa derivatei pe suport. Calculul ei nu cere nici măcar inversări scalare. Extragerea inițială a câturilor și desfacerea fracției păstrează împărțirile lor obișnuite.

## 1. Același circuit de sinteză, altă ordine

Pentru un bloc de lungime 2ℓ+1, cu ℓ zerouri urmate de d₀,…,dℓ și d₀ nenul, scriu

    M(d) = [[d(z), z^(ℓ+1)], [z^ℓ, 0]],    J = diag(z,1).
    G = M₁…Mᵣ = [[w, z u], [p, z q]],        M J = J Mᵀ.

Fracția brută este p/w în jurul lui z=0. Din G în ordine inversă rezultă J Gᵀ J⁻¹, al cărui prim rând este (w,z p). Se inversează ordinea blocurilor active, păstrând ordinea internă a fiecăruia și sufixul de oprire. Operația este o involuție. Pe blocuri de 1 și 3 se păstrează limbajul din [fixed13](../chair/fixed13.py). Rutarea propriu-zisă rămâne de construit.

La capătul 2m pun D(X)=Xᵐ w(1/X), V(X)=Xᵐ⁻¹u(1/X), P(X)=Xᵐ⁻¹p(1/X). Determinantul z^(2m) dă X V P ≡ 1 modulo D pentru m>0. Prin urmare, K D′ ≡ P modulo D. Simetria elimină reciprocarea cofactorului V, dar mai trebuie tratată derivata.

## 2. Aceeași transformare pentru toate gradele

Fie l=35−m, W=zˡ w și B=zˡ p. W este monic de grad 35, inclusiv la m=0. Calculez în GF(4096)

    Z = z^2048 mod W
    R = Z² mod W
    C = (Z² + R²/z) / W       (împărțire exactă, grad C ≤ 33)
    Y = C B mod W.

În orice rădăcină nenulă r a lui W, Z(r)²=r⁴⁰⁹⁶=r și R(r)=r. Pentru l=0 avem R=z. Pentru l>0, atât Z cât și R sunt multipli de zˡ. Astfel R²/z este mereu polinom, iar pentru l>0 se divide cu zˡ fiindcă 2l−1≥l. Numărătorul lui C dispare și la toate rădăcinile simple nenule, deci împărțirea este exactă. Derivata lui este (R/z)², egală cu 1 pe acele rădăcini. Rezultă W′ C ≡ 1 modulo w. Pe idealul multiplilor lui zˡ din inelul modulo W rezultă identitatea mai puternică

    B = W′ Y mod W.

Aceasta este inversa din ieșire. Pentru o implementare reversibilă adun Y într-un registru zero, apoi adun W′Y redus în registrul lui B și îl aduc la zero. În sens invers schimb ordinea operațiilor. La m=0 ambele încărcături sunt zero. Corecția R²/z contează. Pentru W=z³⁴(z+1) avem Z=R=z³⁴. C este z³³, pe când câtul incomplet al lui Z²+z la W este suma puterilor 0…33, egală cu zero în 1.

**Interfața fizică** păstrează W₀,…,W₃₄ și Y₀,…,Y₃₄. Coeficientul W₃₅=1 este implicit. La punctul public x nenul se testează D(x)=x³⁵ W(1/x). Dacă D(x)=0, se livrează K(x)=x Y(1/x), deoarece B(1/x)=x⁻³⁴ P(x) și W′(1/x)=x⁻³³ D′(x). Ambele evaluări sunt liniare, cu termenul constant al locatorului cunoscut. Pentru comparația cu amprentele existente, X³⁴Y(1/X) se împarte de 33 de ori la X modulo D folosind (f+f₀D)/X. Acest pas de audit lipsește din scanarea propusă.

Inversa calculează B din W și Y, apoi citește l din ordinul lui W. După eliminarea completării se citește ℓ din ordinul rândului drept. Acesta, deplasat cu ℓ, redă vechiul w. Împărțirea primelor ℓ+1 poziții reface d, iar diferența, deplasată cu ℓ+1, redă vechiul u. Se reface banda, apoi se inversează iar blocurile. Separat, dezvoltarea lui p(z)/w(z) în zero redă toate cele 70 de momente. Acest control folosește inversa scalară a lui w(0). Niciun grad, pivot sau coeficient anterior nu intră în funcția de retur.

## 3. Ce nu pot livra singuri continuanții

Fixez rădăcina de scanare x=1. Fie a=2 în corp, c=a/(1+a) și t nenul, diferit de 1 și c. Aleg patru blocuri ordinare

    d = (1, 1+a, (1+1/t)/a, a t).
    D = (1+X)(1+(1+a)(1+t) X),    P(1)=t,
    K(1) = t / [a+(1+a)t].

Sunt 4.093 intrări admisibile. Cele două rădăcini sunt distincte și nenule, iar determinantul lui G garantează ponderi nenule. Fiecare coeficient din G, din produsul inversat, din orice subprodus fără repetări sau din derivatele lor în z este o combinație de 1,t,1/t. Motivul este că fiecare bloc intră cel mult o dată în fiecare monom. **Nicio citire de grad boolean cel mult patru din acești biți nu poate livra K(1) pentru toate intrările.** Aici intră orice scanare publică liniară pe biți, inclusiv cu pătrări gratuite.

Demonstrație. Pe grupul celor 4.095 de valori t nenule folosesc exponenți modulo 4.095. Fiecare bit este o constantă plus urme de multipli ai lui t și 1/t, deci folosește doar exponenții 0 și ±2ⁱ. Pentru o ieșire h de grad boolean cel mult patru fiecare exponent este suma a cel mult patru puteri cu semn. Exponentul e=1.365 necesită șase. Într-o reprezentare minimă se comprimă dublurile prin transport circular. Cu cel mult cinci poziții ocupate rămân două poziții consecutive libere. Rotindu-le în vârf s-ar obține o sumă cu modul cel mult 1.023. Orice rotire a lui e este însă 1.365 sau 2.730 modulo 4.095, ambele la distanța 1.365 de zero.

Prin urmare e−1,e,e+1 lipsesc toate din h. În F(t)=[a+(1+a)t]h(t)+t lipsesc e și e+1. Dacă h ar funcționa, F ar avea suport doar în 1 și c. Coeficientul său de ordin j ar fi F(1)+F(c)c⁻ʲ, fiindcă 4.095 este 1 în corp. Două anulări consecutive ar forța F(c)=0, dar F(c)=c. Această limită privește familia precizată. Nu interzice pași neliniari suplimentari, schimbări raționale de scară sau folosirea altor date.

[Experimentul](check.py) verifică familia la rădăcina fixă și calculează mulțimile de exponenți prin adunare modulo 4.095. Un test separat ia (1,1,a,t). Pe cele 2.046 valori t care dau doi poli distincți în corp, K₁=at/[1+(1+a)t]. O expresie Laurent pentru acest coeficient cu exponenți în [−u,v], u,v≥0, cere u+v≥2.045. După eliminarea numitorului și înmulțirea cu tᵘ, diferența are grad cel mult u+v+1 și este nenulă la polul t=1/(1+a).

## 4. Preț local și limite

Pentru F(b)=b² mod W pornesc cu (a,b)=(0,z³²) și repet (a,b)←(b,a+F(b)+c b) cu c=0,0,1,1,0,0. Recurența în operatorul F dă pe al doilea registru F⁶(z³²)=Z. Fiecare pas este o forfecare și un schimb. Returul șterge și primul registru. Șase este minimul în familia cu semințe publice de grad sub 35, combinații liniare cu scalari publici și aplicații F. Cu cinci aplicații gradul înainte de reducere este cel mult 34·32=1.088. Pentru W=z³⁴(z+r) ar trebui să se obțină r²⁰⁴⁸ pentru toate cele 4.095 de valori r nenule, imposibil prin numărul de rădăcini.

**PROJECTED.** Pentru triunghiul monic împărțit în două subintervale, termenul încrucișat este un produs Toeplitz de rang cel mult n−1 prin convoluție transpusă. Folosesc T(1)=0 și T(n)=n−1+minⱼ(T(j)+T(n−j)). T(33)=135 și T(34)=141. O pătrare adunată într-un registru separat cere două triunghiuri și 68 de produse, deci 350. Prețurile de mai jos includ curățarea prin recalculare, fără reduceri HMR.

| Operație pe sens | Produse GF(4096) în model |
|---|---:|
| Cele șase treceri și desfacerea lor | 4.200 |
| Formarea și ștergerea lui R | 700 |
| Formarea și ștergerea câtului C | 282 |
| Adunarea lui C B redus | 473 |
| Ștergerea lui B prin W′ Y | 488 |
| **Total local** | **6.143** |

Pentru un produs cu factor de lungime a și celălalt de 35, tariful este 2(a+34)+2T(a−1)+(a+33). Primul termen acoperă produsul și ștergerea părții înalte, ultimul aplică reducerea. La 42 T/produs rezultă condiționat 258.006 T pe sens. Programarea directă folosește până la 207 cuvinte auxiliare pe lângă cele 70 de intrare, adică 3.324 de fire de date înaintea auxiliarelor de porți. Depășește mult 889 Q. Acesta este un rezultat algebric. Lipsesc rutarea coerentă, porțile, verificarea fazei și HMR, lățimea globală și integrarea Chien. Fără scor nou sau economie netă.

## 5. Verificare

[Scriptul](check.py) citește numai primele 70 de coloane ale fiecărui caz ca intrare. Amprenta întregii matrice este verificată înainte de calcul. Pentru fiecare intrare am comparat produsul W·S cu B până la ordinul 69+l inclusiv, am adus registrul sursă și auxiliarele aritmetice la zero la schimbul de rânduri și am refăcut banda și toate momentele numai din (W,Y). Amprentele formei canonice (D,K) coincid cu [referința lookahead](../receipts/lookahead.json) în toate cele trei loturi.

| Lot | Intrări | Erori | Verificări independente pe toate cele 4.095 de puncte |
|---|---:|---:|---:|
| Ponderat | 102.400 | 0 | 17 |
| Istoric | 14 | 0 | 7 |
| Dirijat | 664 | 0 | 36 |
| **Total** | **103.078** | **0** | **60** |

Scanarea independentă folosește primul caz al fiecărui grad prezent în fiecare lot. Identifică rădăcinile lui D și însumează K(x)·xⁱ pentru fiecare i de la 0 la 69. Cele 60 de scanări sunt un eșantion. Verificarea pe coeficienți acoperă integral loturile, inclusiv cele 1.489 de blocuri de lungime trei ponderate și blocurile dirijate până la 69. Separat, toate cele 4.095 de localizări de greutate unu au trecut verificarea lui Z față de tabelul rădăcinilor pătrate.

[Rezultate și amprente](receipt.json) · [Predare](handoff.json)

Vârful RSS raportat de gardă a fost de 97.964.032 octeți.

Comanda de reproducere în directorul alocat, cu prefixul CPU din instrucțiuni, este `python -I -B ..\guard.py check.py`.
