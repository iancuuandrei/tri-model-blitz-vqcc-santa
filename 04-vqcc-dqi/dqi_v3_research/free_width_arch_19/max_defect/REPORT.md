<!-- SPDX-License-Identifier: Apache-2.0 -->
# Patru grade dintr-un singur determinant

**VERIFIED pe cuvinte.** Actualizarea 16→20 folosește un singur sistem Hankel de ordin patru. Nu formează perechea de prefix de grad 18 și nu păstrează coloana G,B. Inversa intră prin aceeași pereche de grad 20. Pe lotul ponderat am obținut 102.399 astfel de treceri și 757.078 de blocuri complete de patru grade.

**PROJECTED.** Nu ating 83.000 T la 889 Q. Pe traseul complet de grad 35, numai produsele care desfac și refac prefixul la dus costă 178.080 T în programul ales. Rezultatul util este reducerea coloanei auxiliare la cel mult trei corecții locale, aplicate imediat. Obținerea lor dintr-o pereche arbitrară rămâne scumpă.

## Granița și defectul

În F=GF(4096), q=X²+X+2048 are rădăcinile θ,θ̄ în extensia pătratică E. Pentru cele 70 de momente pun H=[q³⁵ Σ mⱼ X⁻ʲ⁻¹]₊ și S=H(X(t))/(1+t) mod t³⁵, unde X(t)=(θ+θ̄t)/(1+t). Pălăria unui polinom de grad declarat k include factorul (1+t)ᵏ. Perechea inițială este (1,0).

La gradul i păstrez D,A de grade declarate i,i−1 și sufixul intact Sᵢ…S₃₄. Folosesc baza 1,X,q,Xq,… și normalizez prin primul scalar nenul dintre Dᵢ și Aᵢ₋₁. Perechea este coprimă, q nu divide D și D̂S+Â se anulează modulo tⁱ. Pentru următoarele r≤4 poziții calculez

    z = D̂ (D̂S+Â)/tⁱ = D̂² (S[i:i+r] + (Â/D̂)[i:i+r]) mod tʳ.

Prezic fereastra prin împărțire. Coeficienții anteriori sunt temporari ai împărțirii. Nu-i păstrez în timpul descompunerii.

## Cum dispare coloana auxiliară

Pentru o pereche (p,y) de grad k, pun e=ord_q y, l=2e+1, b=y/qᵉ, d=p/b mod qᵉ⁺¹ și a=(p+db)/qᵉ⁺¹. Rămâne (b,a) de grad k−l. În cele 2l cuvinte eliberate scriu 2e zerouri urmate de cei l+1 coeficienți ai lui d. Primul rest al lui d la q este nenul, deci pot citi blocurile dinspre capăt. La sfârșit rămâne (c,0).

Dacă seria curentă este T=tᵉ/(d̂+tᵉ⁺¹T₁), înlocuirea lui p̂=d̂b̂+tᵉ⁺¹â în defect dă, cu s=k−e,

    1/z_vechi = 1/z_nou + tˢ/(p̂ b̂)
    z_nou = z_vechi + tˢ z_vechi² / (p̂ b̂ + tˢ z_vechi) mod tʳ.

A doua formă funcționează și la defect nul. Exponenții s scad strict, deci la r=4 contează numai 3, 2 și 1. Aplic direct termenul în z. Seria locală este f=z_final/c². Acesta este efectul numitorului din formula R16. Nu construiesc nicio coloană Bézout.

**Limita localității.** La gradul 20 iau D=(X+1)²⁰ și fie A=1, fie A=1835+2598(X⁴+X⁸+X¹²)+X¹⁶. Perechile au aceleași patru poziții inițiale sub pălărie, aceeași predicție la 20…23 și c=1. La același sufix și același z, coeficientul lui t în suma tˢ/(p̂b̂) este 1, respectiv 714. Am verificat ambele extensii la grad 24. Așadar primele patru poziții nu determină corecția în această clasă algebrică. D are rădăcină multiplă. Exemplul nu pretinde imposibilitate pe suportul public simplu.

## Blocul direct

Pentru un candidat de lungime h≤4, găsesc liniar Hₕ de grad sub 2h cu Hₕ(X(t))/(1+t)=f mod tʰ. Fie m₀…m₂ₕ₋₁ dezvoltarea lui Hₕ/qʰ la infinit. Construiesc matricea B cu indicii 0…h−1,

    Bⱼₖ = mⱼ₊ₖ₊₁ + X mⱼ₊ₖ,     U=det B,     V=Hₕ U mod qʰ.

Multiliniaritatea coloanelor dă în U minorii maximali ai matricei Hankel h×(h+1). Coloanele repetate dispar. Rezultă Σ Uₖ mⱼ₊ₖ=0 pentru j<h și deg V<h. În caracteristica doi permutările inverse se anulează în perechi. Cu Cⱼₖ=BⱼⱼBₖₖ+Bⱼₖ² obțin direct

    U = C₀₁ C₂₃ + C₀₂ C₁₃ + C₀₃ C₁₂.

Cele șase produse liniare și trei produse pătratice cer 6×3+3×5=33 produse F. Din încă 8, prin produsul transpus cu mₕ…m₃ₕ₋₁ continuate liniar, obțin V. Nu calculez un numărător de ordin doi în interiorul blocului de patru.

Accept exact când U mod q este nenul. Atunci nucleul are dimensiune unu. Un factor comun sau pierderea simultană a gradelor ar da doi multipli independenți în nucleu. Reciproc, la un grad valid, două soluții au determinant de grad sub 2h divizibil prin qʰ. Coprimalitatea și gradul atins dau unicitatea proiectivă. Orice asemenea soluție începe cu saltul impus de e=ord f. Cum qᵉ divide V și V este nenul, 2e+1≤h. Eliminarea acelui salt reduce problema cu 2e+1, deci prin inducție gradele acceptate sunt exact capetele de bloc. Ridic (U,V) prin blocurile extrase, în ordine inversă, folosind (P,Y)←(dP+qᵉ⁺¹Y,qᵉP). Perechile temporare reprezintă sufixe, iar prefixul apare numai la gradul cerut.

## Salt, oprire și retur

Aleg cel mai mare grad valid până la următorul multiplu de patru, plafonat la 35. Dacă primul defect nenul are ordin e și 2e+1>r, traversez granița într-un salt. Corecția începe la ordin cel puțin 2e+1, deci V=qᵉ și primele e+1 poziții din Û sunt c²/(z/tᵉ). Restul rezultă prin conjugare. Dacă nu mai există defect, completez perechea cu X³⁵⁻ⁱ. Ies D∗ monic și A∗ corespunzător lui q³⁵P+HD, cu aceeași completare. Gradul activ se recuperează din ordinul lui D∗ la X, pe suport nenul și finit.

La retur, din gradul n pun g=4⌊(n−1)/4⌋. Desfac de la stânga cât timp gradul rămas k depășește n−g, oprindu-mă și înaintea unui ultim bloc care consumă tot k. Astfel n−k este primul grad valid de la g spre dreapta sau capătul din stânga al saltului peste g. Ridic factorii extrași pe (1,0) și refac k poziții din Âₙ/D̂ₙ. Nu citesc un jurnal. Am verificat și inversa compusă printr-o singură împărțire la ieșire.

## Măsurători

| Lot | Intrări | Blocuri de patru | Granițe identice la retur |
|---|---:|---:|---:|
| Ponderat | 102.400 | 757.078 | 936.115 |
| Dirijat | 664 | 3.325 | 4.890 |
| Istoric | 14 | 105 | 130 |
| Sintetic cu suport simplu | 648 | 966 | 3.406 |

Am comparat fiecare graniță octet cu octet. Ambele inverse refac toate momentele. Perechea monică a fost verificată independent cu D și P. Lotul dirijat conține 57, 39 și 50 de salturi de 3, 5 și 7. Pe sintetice am impus separat toate lungimile impare 1…35 la ambele capete. Blocurile complete includ 28 de cazuri 1+3 și 142 de cazuri 3+1. Am respins explicit defectul prea târziu și locatorii terminali la zero ori la infinit. Am verificat toți minorii și resturile pe 2.048 de matrici, precum și 324 de forme de produs pe câte 73 de intrări.

## Cost aritmetic PROJECTED

Traseul ponderat 99.582, indexat de la zero, atinge gradul 35. Am reluat acest traseu cu împărțire prin produse transpuse și am confruntat fiecare graniță cu împărțirea lungă. Pentru lungimea n, costul în produse E este C(1)=1, C(n)=n−1+C(⌊n/2⌋)+C(⌈n/2⌉), plus o inversă E. Produsele polinomiale dense de lungime de ieșire L folosesc L evaluări. Iau 42, 99, 102, 228 T pentru produs F, produs E, inversă F, inversă E. Transformările liniare publice și Frobenius nu consumă T.

| Segment | F | E | Inv. F | Inv. E | T |
|---|---:|---:|---:|---:|---:|
| Dus complet | 5.018 | 1.126 | 17 | 175 | 363.864 |
| Retur prin aceleași granițe | 4.521 | 970 | 9 | 153 | 321.714 |
| Retur compus alternativ | 0 | 182 | 0 | 1 | 18.246 |

Prin aceleași granițe rezultă **685.578 T**, dintre care 36.573+31.131 T doar la 16↔20. Cu inversa compusă rezultă **382.110 T**. Sunt tarifele unui traseu, fără selecția coerentă a alternativelor, rutare, curățare sau semne HMR. Nu sunt limite inferioare generale.

Un cuvânt F are 12 biți, unul E are 24. Intrarea are 840 biți. O graniță ocupă 2i+1+2(35−i)=71 cuvinte F, adică 852 biți, fără indicele de grad. În timpul descompunerii, 2(i−k) cuvinte de factori înlocuiesc pozițiile eliberate. Nu persistă niciun termen al corecției. La r=4, z ocupă 8 cuvinte F, numărătorul și numitorul corecției câte cel mult 6, iar U,V împreună 9. Pentru saltul maxim, d și fereastra utilă din z au câte 36. Referința numerică poate folosi până la 70 de cuvinte pentru cât și 72 pentru numitorul transformat. Aceste lungimi nu certifică un vârf de 889 Q. Nu am construit circuitul sau conectarea la nucleul K și la fază.

**Proveniență Apache-2.0.** [R11 fold](../../free_width_arch_11/chair/fold.py) furnizează aritmetica F și hărțile de test. [R12](../../free_width_arch_12/max_bridge/REPORT.md) justifică reducerea la q și suporturile sintetice. [R13](../../free_width_arch_13/chair/TAPE.md) fixează răsucirea și convențiile aritmetice. [R16](../../free_width_arch_16/max_directpair/REPORT.md) fixează granița și inversa prin produs transpus. Determinantul, transportul defectului, martorul și regulile grilei sunt derivate aici.

[Program](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json). Reproducerea folosește prefixul CPU prescris și `python -I -B ..\guard.py check.py`. `build=false`, `net_saving=null`.
