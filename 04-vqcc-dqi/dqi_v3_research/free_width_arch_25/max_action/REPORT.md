<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două intrări fără r sau σ

**VERIFIED pe cuvinte.** Toate cele trei variante produc K canonic și refac `P*` doar din `D*` și K pe 102.400 de probe ponderate, 664 dirijate și 14 istorice. Am verificat și restaurarea numitorului, produsul Bézout independent și cele 70 de momente. **Pragul fizic de 105.000 T la 889 Q rămâne deschis.**

## Aplicarea directă

Cu [notația R24](../../free_width_arch_24/max_twisted/REPORT.md), β = lc(c) = lc(b), z = b/Q mod c. Fie M_f înmulțirea cu f modulo c și G forma `[X⁻¹](uv/c)`. Avem G⁻¹ = Bez(c,1) prin înmulțire triunghiulară la infinit. Reducerea primei variabile modulo c dă Bez(c,f) = M_f G⁻¹. Pentru matricea centrală T = G M_z rezultă

    G T⁻¹ G M_(1/Q) = Bez(c,z)⁻¹ M_(1/Q) = G M_(1/b) = Bez(c,b)⁻¹.

Împart b și ambele intrări la Q modulo c, aplic inversa Bézout și refac b. La retur împart doar b, inversez programul, apoi înmulțesc cele trei rânduri cu Q. La d≥2, e = (f mod q)/(c mod q) ocupă primele două poziții, apoi acestea devin ultimele două din (f+ec)/q. La d=1 folosesc evaluarea în rădăcina lui c.

Prima intrare devine U + T₀b cu scalarul de pe port. Celei de-a doua îi adaug un zero. Ultima linie din Bez(c,b) este βbᵀ, deci corecția schimbă numai ultimul coeficient al soluției. La ieșire bᵀy reface exact T₀, respectiv zero. Primele d−1 poziții dau soluția prin complementul Schur.

Pentru p = av + r₁ cu deg p = n, deg v = k, h = n−k, iau W cu coloanele 1,…,Xᵏ⁻¹,v,…,Xʰ⁻¹v. Descompunerea numărătorului Bézout dă

    Bez(p,v) = W diag(Bez(v,r₁), D) Wᵀ,    Dᵢⱼ = aᵢ₊ⱼ₊₁.

Câtul a rămâne în pozițiile k…n din p în timpul recursiei. Cobor cu W⁻¹ prin împărțirea fiecărei intrări la v. Aplic D⁻¹ printr-un triunghi și o inversare a ordinii. Urc prin programul transpus W⁻ᵀ. Returul folosește Wᵀ, D și W. Gradul lui v se recitește după returul recursiv. Un v constant încheie algoritmul. Pentru un continuant P, `[X⁻¹](XʲPz/c) = [X⁻¹](Xʲ(Pz mod c)/c)`. Primul j cu valoare nenulă este d−1−deg(Pz mod c). Acesta fixează saltul din T.

## Inversa la q încape în reprezentarea numitorului

**VERIFIED.** După prima împărțire, pe primele 2.048 de probe ponderate cu s=0, starea are rang afin 876. Păstrarea și a inversei lui c mod q cere 900 de fire. Aleg λ = √N(c mod q) și schimb (c,b) în (c/λ, λb). Matricea Bézout rămâne identică. Raportul lc(b′)/lc(c′) este λ², deci pot șterge λ și îl pot reface local. Inversa la q devine conjugarea, o operație liniară. Pentru aceeași tăietură rangul comun scade la **876**. Cele 73 de cuvinte persistente exclud temporarele.

Separat am verificat toate cele 4.097 de elemente a+bθ de normă unu pe ambele coloane ale bazei. Înmulțirea cu conjugatul se poate face prin trei adunări succesive de multipli, alternativ pe prima, a doua și prima poziție. Multiplicatorii sunt t, b, t+[b≠0], unde t=(a+1)/b pentru b≠0 și t=0 altfel.

## Limite și cost

* Cu și fără normalizare, frecvențele blocurilor coincid cu R24. Am găsit 384 de cazuri ponderate cu salt, dintre care 19 la primul pivot, și 93 de cazuri dirijate cu bloc de trei. Cele 10.080 de coloane suplimentare acoperă 45 de perechi valide, inclusiv [cei opt martori R12](../../free_width_arch_12/chair/EXCEPTIONS.md) și q | B, plus 235 algebrice. Apar toate cele 171 de combinații admisibile (indice, lungime) la d=18.
* **PROJECTED, dus și retur.** La [tarifele R12](../../free_width_arch_12/chair/PLACE.md) de 42, 99 și 102 T pe produs de bază, produs în extensie și inversare, varianta literală costă 237.414 T la grad maxim cu pivoți simpli. Cu normalizare costă 244.938 T. Cele 8×17 deplasări cu module generice separate cer singure cel puțin 110.568 T. La fiecare pas taxez un produs în extensie și coada (e₀Zᵢ+e₁Zᵢ₋₁) pe 16 poziții. Z₋₁ este coeficientul lui X din c mod q, iar Zᵢ sunt coeficienții câtului c div q pentru i≥0. Rangul ei este 17 deoarece separă toate valorile Z și admite interpolare transpusă.
* Dacă anulez factorii M_Q și M_(1/Q) înainte de eliminare, primul cât are grad unu și coeficient dominant unu. Scot bordura și încep cu B și A mod B, ca în [R10](../../free_width_arch_10/max_fuse/REPORT.md), după eliminarea lui Xˢ. Rămân 71 de cuvinte persistente. Pivoții se schimbă. Apar 356 de probe ponderate și 610 dirijate cu salt, până la lungimea 15. Maximul dinamic pe toate compozițiile gradelor 0…17 devine **97.386 T**. Pentru l cifre taxez l scalări, Σᵢ₌₀…ₗ₋₁ min(i,k) produse de cap și cel mult k+l−1 pentru coada aditivă, inclusiv la transpunere. Prin produsele directe utilizate în simulare rezultă 115.026 T. Lipsesc comenzile coerente, temporarele, ștergerea fizică și semnele HMR. Cadrele, scanarea și integrarea sunt în afara estimării.

[Program](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json). Reproducere cu prefixul CPU prescris și `python -I -B ..\guard.py check.py`. Aritmetica și hărțile de test vin prin [R11](../../free_width_arch_11/chair/fold.py), cadrele din [R09](../../free_width_arch_09/chair/dual35.py), verificarea independentă din [R10](../../free_width_arch_10/chair/no_projection.py). Apache-2.0. Fără build sau scor global.
