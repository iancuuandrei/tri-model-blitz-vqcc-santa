<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două discrepanțe într-o singură fereastră

Pe 35 de pași simpli, refacerea coloanei scade de la 14.841 la **8.041 instrucțiuni de corp pe sens**. Acest subtotal exclude calculul discrepanțelor. Actualizarea rămâne pătratică pe pereche.

## Fereastra și translația

Păstrez jumătățile independente din F și A. Partea joasă din A codifică primele ⌈i/2⌉ poziții din S prin produsul triunghiular F·S, inversabil fiindcă F₀≠0. Pentru i impar, centrul lui A aparține corpului de bază. Restul se citește prin conjugare și reflexie. Coloana și sufixul ocupă împreună 2i+1+2(35−i)=71 cuvinte GF(4096). La oprire sufixul translatat este nul, iar ultima pereche nenulă F₀ indică gradul. Gradul zero păstrează doar centrul 1.

Pentru n=i+k≤34 aleg cea mai mică putere p a lui 2 cu ⌊n/p⌋≤4. Cu uⱼ=Fⱼ/F₀ și coeficienții lipsă nuli, pun

    V = (1, u₁, u₁²+u₂, u₁³+u₃, u₁⁴+u₁²u₂+u₂²+u₄)
    Eₙ = Sₙ + [tⁿ] A/F = Sₙ + Σᵣ (Vᵣ/F₀)ᵖ [tⁿ⁻ᵖʳ] A Fᵖ⁻¹.

Rezultă din F·V=F₀ mod t⁵ și Frobenius. Pentru p>1 produsul omogen are grad p·i−1. Folosesc p·i evaluări publice în corpul de bază, câte una. Conjug adunarea prin scalări ale țintei pentru fiecare monom. Un factor nul dezactivează termenul. Limita liniară a translației folosește p≤8 și cel mult zece monoame.

## Perechea și inversa

La i par, cu Eᵢ≠0 și două poziții disponibile, calculez

    a = 1/(F₀² Eᵢ)
    z = a² F₀² Eᵢ₊₁ + conjugat(a) + ρ.

Din F′/F=a+t(conjugat(a)+G/F) și FA′+AF′=tⁱ rezultă formula pentru z. Raportul ρ=G₀/F₀ este inversa ultimei cifre simple, sau zero la început ori imediat după un salt lung. Pentru z≠0 inserez a și 1/z împreună. Altfel inserez doar a și refac Sᵢ₊₁ din noua coloană. La retur, două blocuri simple la capăt par identifică perechea.

După e zerouri, înmulțesc cele e+1 poziții următoare din E cu F² printr-o transformare triunghiulară și inversez unitatea rezultată. Desfac din stânga fiecare bloc de lungime 2e+1 prin B=A/tᵉ, d=F/B mod tᵉ⁺¹, C=(F+dB)/tᵉ⁺¹. Rămâne (B,C). În locurile eliberate scriu (dₑ,…,d₀,0ᵉ), citibile din dreapta fiindcă d₀≠0. Inserez ori elimin blocurile la baza stivei și refac produsul inversând operațiile. Coloana costă 2 la i=0, i²+3i+1 pe pereche la i≥2 și 1.223 la ultimul pas simplu.

## Validare și buget

Am refăcut toate cele 70 de momente în 103.732 de cazuri, dintre care 102.400 ponderate și 664 dirijate. Au trecut toate lungimile impare 1…35. Hashurile coloanei finale coincid cu versiunea fără perechi în toate cele cinci loturi. Interpolarea literală a trecut 2.975 de probe și 49 de trasee complete. Pentru loturile mari, simulatorul memorează subexpresii ale aceleiași formule.

Pe traseul simplu, translațiile singure costă pe sens 25.680 acumulări de produse de bază, câte 46.080 scalări și împărțiri de bază, câte 492 scalări și împărțiri în extensie, 217 condiții și 15 adunări mascate. Bugetul complet pe cuvinte este în receipt.json. Nu am evaluat porți, rutare coerentă, semne HMR sau scor.

Surse locale Apache-2.0 — BRIEF pentru discrepanță, R13/chair/TAPE pentru produs, R11/chair/fold pentru aritmetică și date, R14/max_foldjet pentru baze și probe, R17/chair/power_four pentru inversarea unității.
