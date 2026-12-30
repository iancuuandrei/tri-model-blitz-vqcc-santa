<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cum rezolvăm ambele părți drepte cu un ceas pe grad

**VERIFIED, domeniu.** Rândurile și ordinea ieșirilor sunt cele din [demonstrația duală](../../free_width_arch_09/chair/DUAL.md). Lucrăm cu B de grad 17 și C=A mod B de grad sub 17. Factorul comun este Xˢ până la un scalar. Fiecare dintre cele două părți drepte J are grad sub 17 și este multiplu de Xˢ. Pe porți se admit diferențe de grad de unu sau doi și orice oprire monomială. Programul nu primește s sau pozițiile salturilor.

## De ce funcționează coborârea și urcarea

Notez cu H(B,C) matricea coeficienților lui (B(X)C(Y)+C(X)B(Y))/(X+Y), în ordine crescătoare. În H(B,C)y=J, produsul x=H(B,1)y satisface Cx=J modulo B prin descompunerea numărătorului. Primele s poziții ale lui y sunt nule. Identitatea revₙ₋₁ x=(revₙ B)y mod zⁿ dă exact coordonatele cerute la ieșire. Unicitatea se obține după anularea lui Xˢ și impunerea lui deg x<n−s.

Dacă B=qC+R, n=deg B, k=n−deg C și r=n−k, pun M=[1,X,…,Xʳ⁻¹,C,XC,…,Xᵏ⁻¹C]. În caracteristica doi se obține direct

    H(B,C) = M diag(H(C,R),Jq) Mᵀ
    (Jq)ᵢⱼ = qᵢ₊ⱼ₊₁,  pentru 0 ≤ i,j < k.

Coborârea aplică M⁻¹, deci împarte fiecare parte dreaptă la C și salvează cifrele câtului. La centrul circuitului aplicăm Jq⁻¹. La urcare aplicăm M⁻ᵀ și refacem B,C. Returul folosește Mᵀ, Jq și M, în ordinea impusă de produs. Când C=0, B=λXⁿ și ambele rânduri active sunt nule. Alegem soluția zero pe aceste poziții. [Prima construcție](dual_solver17.py) aplică direct blocurile. [Inversa comună](shared17.py) și [rambursarea semnelor la următoarea coborâre](unwind17.py) sunt două etape intermediare.

## Un salt de două grade făcut cu împărțiri liniare

În [varianta separată](split17.py), la gradul n, a are n+1 cuvinte și c are n, ambele în ordine descrescătoare. În mod obișnuit, primele două cuvinte din a primesc câtul, restul primește B mod C, iar la pasul următor perechea este (c,a[2:]). Schimbarea numelor firelor este publică. Împărțirea inițială și produsul trunchiat folosesc funcțiile verificate independent în [calculul pe patru pivoți](../max_fuse/REPORT.md).

La un salt, c începe cu 0 și următorul său cuvânt este nenul. Fie q=αX²+βX+γ. Folosim întâi XC, obținut prin rotația lui c spre stânga. Câtul este αX+β. Restul R₁=B+(αX+β)XC este γC+R. Prima operație asupra fiecărei părți drepte scade multiplul lui XC, anume cifra superioară a împărțirii la C. Schimbăm c[:-1] cu a[2:] și rotim c înapoi. Perechea următoare devine ([0,R₁],C). Al doilea pas produce (0,γ) și restul R. Același pas calculează cifra inferioară a fiecărei părți drepte. Împreună aceste operații sunt M⁻¹ chiar dacă γ sau β este zero.

La a doua jumătate schimbăm pozițiile celor doi conducători salvați. Pe bandă rămân (0,β),(α,γ). La urcare o poziție conducătoare nulă urmată de una nenulă identifică începutul blocului. Oprirea produce exclusiv perechi nule. La oprire mutăm scalarul λ dintre pozițiile de cap ca să păstrăm divizorul nenul la fiecare ceas. Mișcarea se inversează folosind antetul fizic și marcajul jumătății a doua. Chiar și o pereche (0,0) la începutul unui salt rămâne distinctă de oprire prin α.

## O singură scalare pentru fiecare cifră

În [carry17.py](carry17.py), numesc H cifra salvată prima și L a doua. În ordinea (L,H), blocul Jq are rândurile (β,α) și (α,0). Ca să rezolvăm sistemul, sunt suficiente următoarele operații, în ordinea ceasurilor fizice.

1. Împărțim H la α. Când conducătorul de pe bandă este zero, adunăm temporar conducătorul următor în acel loc. Pe un salt acesta este α. Pe o oprire ambii sunt zero și cifra este zero.
2. La ceasul următor, dacă poziția anterioară începea cu zero, adunăm βH în L folosind H deja scalat. Împărțim apoi L la α. Schimbăm L și H condiționat de același bit. Pe două opriri consecutive ambele cifre sunt nule și operațiile suplimentare lasă datele intacte.

La retur inversăm ordinea ceasurilor și înlocuim împărțirile cu înmulțiri. Cele două marcaje de zero parcurg diagonala cu o întârziere de un ceas. Pe ramura oprită scalarea prin zero este folosită numai pe o cifră promisă nulă. Involuția de ansamblu a fost testată pe acest domeniu. Nu pretindem că scala zero este o permutare pe un registru arbitrar.

## Semnele și cazurile limită

La coborâre se măsoară separat marcajele pentru oprire și cele două jumătăți ale saltului. La urcare le reconstruim din cuvintele fizice și plătim individual fiecare semn HMR. Datoriile existente la intrarea în nucleu sunt identice la ieșire. Toate produsele și schimburile au cost în registrele folosite. Nu există un fir de grad extern sau un control selectat din datele de referință.

[all_patterns.py](all_patterns.py) construiește înapoi din λXˢ toate șirurile de 1 și 2 cu sumă cel mult 17. Numărul lor este 6.764, incluzând șirul vid. Pentru fiecare avem trei familii de cifre, inclusiv una în care toți coeficienții sub conducător sunt zero. Alegem ieșirile y cu primele s poziții zero și construim țintele J=Cx mod B printr-un produs separat. Astfel, testul nu își produce propriul răspuns prin aceiași pași Euclid. Sunt acoperite toate tiparele de grade, cu un eșantion de coeficienți pentru fiecare. [Recipisa](../receipts/carry17.json) conține separat cele 20.292 de coloane sintetice și cele 102.468 de intrări de referință.
