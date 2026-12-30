<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cât cere expunerea reziduului după fiecare grup

[Experimentul](suffix_rank.py) se referă la conversia dintre schimbarea liniară de bază și intrarea mixtă din [simularea comună](../receipts/joint_four_dense.json). Păstrăm pe loc primele patru coordonate t pentru a permite calculul lor ulterior pe porți, deja tarifat cu 5.642 T. Pornim de la cele 35 de coordonate t. Pentru fiecare frontieră j între 4 și 35, avem

    Xⱼ = (s₀, s₁, s₂, s₃, d₄, …, dⱼ₋₁, Rⱼ).

Aici Rⱼ este seria rămasă, de lungime 35−j, după eliminarea termenilor anteriori prin fracția continuă din [derivare](../../free_width_arch_13/chair/TAPE.md). Fiecare coordonată e în extensia pătratică. La j=35, X₃₅ este exact intrarea mixtă. X₀ cuprinde toate coordonatele inițiale. Prima trecere poate include direct calculul unui grup după primele patru poziții, fără a impune o frontieră la j=4.

## Certificatul binar

**VERIFIED.** Pe toate cele 2.818 de intrări de greutate 35 din lotul ponderat, fiecare dintre cele 33 de stări are rang afin 841, incluzând coloana constantă. Am calculat toate cele 528 de ranguri ale reuniunii a două stări. Pentru fiecare i<j, cu a=max(4,i), rezultatul este

    rang[1,Xᵢ,Xⱼ] − rang[1,Xᵢ] = 24(35−a).

Primele a cifre sunt comune. Acestea dau limita superioară 24(35−a) pe numărul de dimensiuni noi. Datele concrete o ating pentru fiecare pereche, inclusiv în sens invers. [Recipisa](../receipts/suffix_rank.json) păstrează rangurile individuale, diferențele și amprentele stărilor. Calculul invers recuperează seria originală, iar cifrele obținute prin seriile t coincid cu cele extrase independent în baza q.

## Ipotezele de preț

**PROJECTED.** Pentru fiecare trecere presupunem stările expuse explicit, porți altfel afine pe biți, fără memorie clasică suplimentară care să conțină datele, și primitive neliniare cu cel mult 12 dimensiuni binare noi la un cost de cel puțin 42 T. Permitem toate cele Q−840 fire suplimentare ca rezultate neliniare arbitrare la intrarea în fiecare trecere. Astfel obținem

    c(i,j,Q) = 84 ceil(max(0, 24(35−max(4,i)) − (Q−840))/12)

pentru ambele sensuri. Este un model condiționat de primitive. De exemplu, o poartă neliniară izolată care introduce o singură dimensiune la cost 1 T nu se încadrează în ipoteza de preț. Nici o codare care schimbă stările Rⱼ nu este exclusă de acest calcul.

Pentru fiecare mărime maximă de grup g, minimizăm suma costurilor peste toate partițiile, cu tranziții de la i la orice j din intervalul max(4,i)+1…min(35,max(4,i)+g). [Verificarea independentă](consolidate.py) recalculează minimul de la sfârșit spre început, folosind numai rangurile salvate.

| Limită pe mărimea grupului | Minim condiționat la 877 Q | Minim condiționat la 889 Q |
|---|---:|---:|
| 1 | 75.600 T | 73.080 T |
| 2 | 39.060 T | 37.800 T |
| 3 | 26.880 T | 26.040 T |
| 4 | 20.832 T | 20.160 T |
| 8 | 11.760 T | 11.424 T |

La 877 Q și cu segmentul măsurat neschimbat, pentru 285 B rămân 69.165,259 T. Expunerea reziduului după fiecare cifră depășește această limită cu cel puțin 6.434,741 T în model. Chiar la 300 B ar mai rămâne numai 9.936,641 T peste minimul condiționat. Gruparea a două sau mai multe cifre elimină această obstrucție particulară. Limita la grupuri de patru nu este un preț de implementare.
