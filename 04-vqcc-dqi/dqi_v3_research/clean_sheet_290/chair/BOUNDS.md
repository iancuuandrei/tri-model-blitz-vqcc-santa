# Câtă informație trebuie să rămână la ultima ștergere

**VERIFIED, demonstrație condiționată.** Considerăm toate suporturile de 35 de poziții, cu amplitudini independente nenule. Fie xᵢ punctele ordonate după poziția lor în instanță. Analizăm momentul de după măsurarea unui ultim bit de date, când sunt prezente fizic cele 840 de fire S și cel mult h biți dependenți exclusiv de suport. Restul este resetat. Masca și orice rezultate ale măsurătorilor precedente sunt fixate. Cele două continuări după acest HMR trebuie să fie exacte pentru orice intrare și să coste zero T. Putem admite și termeni aditivi cunoscuți, afini în firele rămase, în bitul măsurat.

Ipoteza este îngustă. Nu acoperă corecții plătite, informație mixtă despre amplitudini și poziții rămasă în spațiul auxiliar, altă alegere a bazei în funcție de suport sau o ordine care face corecțiile înainte de restaurarea fizică a lui S. Nu este o limită generală asupra lui Q.

## 1. De la fază la un polinom de grad mic

**VERIFIED.** Pentru rezultate clasice fixate, la zero T porțile pe valori sunt afine, iar fazele introduse sunt cel mult pătratice în biții vii. HMR pe o funcție afină adaugă o funcție afină pentru un rezultat fixat. Cum ambele continuări după ultimul HMR au aceeași fază țintă, diferența lor trebuie să dea, modulo o constantă, bitul șters. Deci acel bit are o reprezentare pătratică în (S,b(U)), unde U este suportul și b(U) are h biți.

Pentru un suport fixat, bitul dorit este liniar în amplitudinile e. Egalitatea cu polinomul pătratic după substituția S(e) se extinde de la amplitudinile nenule la toate amplitudinile. Într-un bloc de 12 biți, o funcție care se anulează în afara originii este fie nulă, fie indicatorul originii de grad 12. Gradul cel mult doi exclude a doua variantă. Fixăm celelalte blocuri și extindem succesiv.

Partea polară în S nu depinde de b(U). Ea se anulează pe subspațiul generat de orice suport de 35. Orice două poziții sunt împreună într-un asemenea suport. Coloanele corespunzătoare tuturor pozițiilor, cu toți multiplii lor din corp, generează spațiul sindroamelor, fiindcă oricare 70 de puncte dau o matrice Vandermonde inversabilă după scalarea coloanelor. Prin biliniaritate, forma polară se anulează global. Pentru fiecare valoare a lui b rămâne o funcțională afină în S. Constanta se elimină luând diferența față de e=0 în extensia de mai sus.

Nedegenerarea urmei binare dă coeficienți c₁,…,c₇₀ în F astfel încât partea liniară este

    Σ_{r=1..70} Tr(cᵣ S_{r−1}) = Σᵢ Tr(P(xᵢ)eᵢ),
    P(X) = Σ_{r=1..70} cᵣ Xʳ.

Prin urmare există cel mult 2ʰ polinoame disponibile, toate cu termen constant nul. Această concluzie folosește doar algebra modelului de fază și factorul x din definiția oficială a sindromului.

## 2. Ultima direcție în amplitudinile brute

**VERIFIED.** Pentru bitul fixat Σᵢ Tr(μᵢ eᵢ), cu vector de coeficienți nenul, trebuie să avem simultan P(xᵢ)=μᵢ. P nu poate fi constant. Fiecare ecuație are cel mult 70 de soluții. Chiar ignorând distinctivitatea și ordinea, fiecare polinom acoperă cel mult 70³⁵ suporturi. Există C(4095,35) suporturi, deci

    2ʰ · 70³⁵ ≥ C(4095,35),      h ≥ 73.

Pentru un singur slot, P trebuie să se anuleze în alte 34 de puncte nenule, pe lângă originea obligatorie. Numărul de suporturi acoperite de un polinom este cel mult 70 C(69,34), deci h≥216. Dacă toți μᵢ sunt egali și nenuli, obținem cel mult C(70,35) suporturi și h≥221. Toate pragurile sunt certificate prin comparații între întregi în [calculul limitelor](obstructions.py).

## 3. Ce câștigă înmulțirea cu poziția

**VERIFIED.** Pentru gᵢ=xᵢ eᵢ, condiția devine P(xᵢ)/xᵢ=μᵢ. Dacă μᵢ nu sunt toți egali, polinomul P(X)/X este neconstant de grad cel mult 69. Astfel 2ʰ·69³⁵≥C(4095,35), adică h≥74. Pentru μᵢ constanți, există exact cele 12 direcții binare ale lui S₀=Σgᵢ. Ele sunt într-adevăr disponibile prin porți liniare. Așadar, la h≤49, dintre proiecțiile fixe ale lui g numai acest subspațiu de dimensiune 12 trece criteriul ultimei ștergeri. [Varianta scalată](SCAN.md) îl folosește direct la frontieră.

Nu adunăm aceste limite pentru măsurători diferite. O singură reparație comună ar putea distribui costul pe mai mulți biți. Argumentul privește întregul domeniu promis și nu se deduce din frecvențele dintr-un test.

## 4. Alt test pentru orice propunere de fază direct în S

**VERIFIED, grad algebric.** Pentru o mască dată, dacă o extensie booleană a fazei la întregul spațiu al sindroamelor are grad ≤35, ea este liniară. Într-adevăr, alegem 70 de poziții fixe și privim cele 840 de coordonate binare ale amplitudinilor lor ca bază a intrării. Pe toate configurațiile cu greutate binară ≤35 avem suport de cel mult 35 de poziții, deci faza impusă de mască este liniară în această bază. O funcție de grad ≤35 este determinată de valorile sale pe această bilă prin inversare Möbius. Inversarea liniară a bazei conservă limita de grad.

Rezultă că pentru o astfel de extensie masca trebuie să fie în imaginea transpusei matricei de sindrom. Este suficient să verificăm toate intrările cu suport de o poziție. Spațiul are dimensiune 840 din 49.140, deci o mască uniformă are această proprietate cu probabilitatea 2⁻⁴⁸³⁰⁰. Acesta este un test al ipotezelor de grad mic. Nu este o limită de ordinul sutelor de mii de porți.

## 5. Salturi mari inevitabile în schemele bazate pe minori

**VERIFIED.** Pentru orice k între 1 și 35 alegem puncte distincte nenule și D(X)=∏ᵢ(X+xᵢ). Punem eᵢ=1/(xᵢD′(xᵢ)). Formula de interpolare Lagrange aplicată coeficientului de grad k−1 din Xʳ dă S₀=…=S_{k−2}=0 și S_{k−1}=1. Primele k−1 matrice Hankel principale sunt singulare fiindcă au primul rând nul. Matricea de ordin k este antitriunghiulară cu antidiagonala unu. Astfel putem forța un salt de lungime 35 fără coliziuni sau amplitudini nule.

[Martorul numeric și statistica](../receipts/obstructions.json) includ toate greutățile, inclusiv cazul vid, și perechile explicite pentru k=35. [Codul C++](obstructions.cpp) alege primul rând încă disponibil cu pivot nenul, în ordinea inițială. Minorul de ordin r este nesingular exact când primii r pivoți aleși sunt din primele r rânduri. Pentru control, un al doilea eliminator cu altă ordine verifică fiecare minor din 400 de probe și toate anulările detectate.

**VERIFIED pe lot.** Pe aceleași 102.400 de probe ca experimentul cu derivata unitară, au apărut 786 de cazuri cu cel puțin un minor principal nul, 376 cu un minor de ordin par nul și 25.870 cu un numitor nul în triunghiul QD testat. Cel mai lung șir observat de minori nuli a fost unu. Martorul de mai sus are 34. Evenimentele se suprapun. Cifrele nu dau o rată de eroare pentru #76.

## 6. Proiecțiile suportului

**VERIFIED prin numărare.** Dacă o proiecție liniară are d fibre de mărime b înainte de eliminarea originii, numărul de suporturi fără coliziuni la greutatea k este C(d,k)bᵏ−C(d−1,k−1)bᵏ⁻¹, cu al doilea termen nul la k=0. Pentru norma x⁶⁵, cele 63 de fibre au mărime 65 și numărul este C(63,k)65ᵏ. Împărțim la C(4095,k) și ponderăm cu probabilitățile numerice din diagonalizarea matricei oficiale.

| Proiecție | VERIFIED, probabilitate de coliziune | VERIFIED, cazuri din 102.400 |
|---|---:|---:|
| Nucleu de dimensiune 1 | 10,88021% | 11.150 |
| Nucleu de dimensiune 2 | 29,28699% | 29.998 |
| Nucleu de dimensiune 6 | 99,95877% | 102.359 |
| Norma x⁶⁵ | 99,96385% | 102.369 |

Raportul inițial de geometrie folosea 400 de iterații ale puterii fără deplasare și aproxima p₃₅ prin 0,027909. Diagonalizarea dă 0,0276659241481. Aici folosim formula cu aceeași matrice ca în [articolul competiției, ecuația 42](https://arxiv.org/pdf/2610.23832#page=13). O coliziune invalidează ipoteza de rădăcini distincte după proiecție. Nu exclude o metodă care păstrează multiplicitățile.
