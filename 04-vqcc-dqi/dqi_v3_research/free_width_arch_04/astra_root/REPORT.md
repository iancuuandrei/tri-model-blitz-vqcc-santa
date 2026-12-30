<!-- SPDX-License-Identifier: Apache-2.0 -->
# Rădăcina (18, 28, 35) · 14 cuvinte

**PROJECTED — prag ratat cu cel puțin 91 T pe sens.** Cu termenul aditiv, accesul, controlul și curățarea gratuite, la 42 T/produs rezultă cel puțin (14 + 32 + 32) × 42 = **3 276 T** față de 3 185 T. Inversa pivotului rămâne disponibilă. Nu rezultă un scor nou.

## VERIFIED — obstrucție pentru două triunghiuri separate

Pe ramura activă avem d₀ = 1 și dY = aX modulo z¹⁴. Cer multiplicare generică prin a la dus și prin d la retur, fiecare pe aceleași porturi, cu 24 de fire curate la capete. Diagonala a₀ se taxează separat. Cu subdiagonalele nule, schimbarea lui a₀ între două valori nenule dă o diferență de rang binar 168. Un produs scalar schimbă rangul cu cel mult 12 prin telescopare, deci trebuie minimum 14 produse dedicate dacă numai acestea variază.

Fixez diagonala la 1. Fie K = GF(4096), V = K¹⁴, W = V ⊕ 𝔽₂²⁴ și J deplasarea cu un loc. Partea strictă este N(b) = ∑ₖ₌₁¹³ bₖJᵏ. Admit schimbări binare liniare fixe, inversabile, inclusiv între produse. Le absorb în coordonatele forfecărilor

    x ↦ x + Uᵢ(ℓᵢ(b) · Lᵢx),    LⱼUᵢ = 0 pentru j ≥ i.

Uᵢ și Lᵢ sunt aplicații binare liniare din K în W și invers, iar ℓᵢ(0) = 0. **Ipoteza-cheie** este că nicio scriere nu alimentează un produs ulterior. Transformarea fixă totală este identitatea pe V la b = 0. Prin urmare suma incrementelor pe V este exact N(b), inclusiv anularea auxiliarelor.

Fie Wᵢ suma imaginilor U₁…Uᵢ. Intersecția Fᵢ = Wᵢ ∩ V este invariantă la N(b), deoarece toate citirile ulterioare anulează Wᵢ. Dacă pᵢ este prima poziție posibil nenulă din Fᵢ (0…13, respectiv 14 pentru spațiul nul), Fᵢ conține toate cuvintele de după pᵢ. Aplicăm λJᵏ unui vector cu prima poziție pᵢ pentru orice λ din K și eliminăm dinspre capăt. Proiectăm W pe V astfel încât Wᵢ să ajungă în Fᵢ, ridicând o bază din W/V adaptată imaginilor succesive ale Wᵢ.

În coloana c alegem un cuvânt izolat nenul din primul Fᵢ cu pᵢ = c, sau unul arbitrar dacă nu există. Lᵢ îl anulează pentru pᵢ ≤ c. La ieșirea r > c contribuie deci numai c < pᵢ ≤ r. Biții funcțiilor ℓᵢ din orice interval de l poziții consecutive din 1…13 generează liniar toți cei 12 biți ai lui bₗ.

Fie Rₛ(l) suma rangurilor binare ale acestor funcții, modulo biții lui b₁…bₛ, pe toate ferestrele de lungime l, cu zero în exterior. Submodularitatea pe două ferestre decalate cu o poziție dă 2Rₛ(l) ≥ Rₛ(l−1) + Rₛ(l+1), deci Rₛ(l)/l descrește. Cele 14−l ferestre interioare dau Rₗ₋₁(l) ≥ Rₗ(l) + 12(14−l). Împărțind prin l și însumând, pentru m produse obținem

    12m ≥ R₀(1) ≥ 12 ∑ₗ₌₁¹³ (14−l)/l = 12 × 31,52187…   ⇒   m ≥ 32.

**Test următor · PROJECTED.** În 3 185 T încap 75 de produse. Dacă un triunghi păstrează ipoteza, celălalt are cel mult 29 de produse stricte. Se caută o factorizare cu LⱼUᵢ ≠ 0 pentru i < j la care termenii de ordin superior se anulează identic și toate cele 24 de fire revin la zero. Un singur termen rezidual o infirmă. Limita nu acoperă o factorizare comună a/d sau reutilizarea produselor diagonalei.