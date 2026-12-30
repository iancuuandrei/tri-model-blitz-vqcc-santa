<!-- SPDX-License-Identifier: Apache-2.0 -->
# Factorul pătratic și faza comparației

**VERIFIED, cost local.** Conversia ordonată folosește 288 T pe dus și 289 T pe retur la cel mult 876 de qubiți, cu 83 de măsurători HMR pe sens. O aplicăm de 16 ori, câte o dată după fiecare operație Jᵣ. Aceasta din urmă este încă o funcție de referință clasică, fără preț atribuit.

## Contractul exact

Înaintea conversiei cer o operație între două tablouri de câte 2r cuvinte

    Jᵣ(S) = (R₀,…,R₂ᵣ₋₅, s, p, S₀, S₁)
    s = a+b,   p = ab,   Rᵢ = Sᵢ + uaⁱ + vbⁱ.

La k=r rădăcinile sunt cele două puncte reale cele mai mici a<b. La k=r−1 avem a=u=0 și b este minimul real. Altfel ambele sloturi sunt nule. După 24 de CX cu R₀ și R₁ avem (s,p,M₀,M₁), unde M₀=u+v și M₁=au+bv. Starea de ieșire a conversiei este (b,v,a,u).

**Inversa lui Jᵣ.** Din s,p și M₀,M₁, secvența scoasă are recurența Mᵢ₊₂=sMᵢ₊₁+pMᵢ. Nu apar împărțiri și nu avem de selectat rădăcini la retur. R se extinde cu patru termeni ca în [calculul dual](ALGEBRA.md), apoi adunarea lui M restabilește S. Astfel operația este injectivă pe promisiune. Încă trebuie implementate în loc atât formarea lui R,s,p din S, cât și reconstrucția coerentă la retur. Calculul [CPU](quad_interval.cpp) le face pentru a testa toate interfețele. Nu le considerăm gratuite.

## Ce am preluat și ce am schimbat

[Rezultatul Neon](../neon_shared/REPORT.md) folosește un singur h=s⁻¹, totalizat la 0, pentru trei operații. Normalizarea pătraticii produce z=p h² și soluția y a lui y²+y=z cu bitul 0 nul. O soluție există fiindcă z=(a/s)(1+a/s) când s≠0. Alegerea între cele două soluții poate fi amânată. Pun c=sy, d=s+c, V=hM₁+yM₀ și U=M₀+V. Atunci perechile neordonate sunt (c,U) și (d,V). Aceleași formule funcționează la un singur punct, inclusiv x=1. Când s=0 avem pe promisiune p=M₀=M₁=0.

Costul comun neordonat este 243 T pe sens. Varianta Neon cu ordonare numerică folosea încă 95 T pe sens și elibera temporar h. [Implementarea nouă](quad.py) ordonează după recuperarea amplitudinilor și menține h până la corecția de fază. Păstrăm n,w,h pe 24 de fire. În timpul comparației folosim un indicator și zece produse parțiale. În timpul unui transfer folosim 12 temporare. Vârful rămâne 36 de fire suplimentare.

### Pe dus

Fie Eⱼ produsul biților complementați ai lui s de la j la 11 inclusiv. E₁₁ este direct un bit complementat. Calculez zece produse pentru E₁₀…E₁. Obțin bitul de inversare cu 11 CCX folosind identitatea

    f = c₁₁ + Σⱼ₌₁¹¹ Eⱼ (cⱼ + cⱼ₋₁).

Suma telescopică dă bitul lui c de pe cea mai înaltă poziție nenulă din s. La s=0 dă c₀=0. Șterg Eⱼ cu corecții CZ cât timp s este viu. Aplic c ← c+fs și schimb condiționat U,V. Costul este 12 CCX și 12 CSWAP. Acum poziția conținută în c este minimul a. Recuperarea indicatorului prin

    bit₀(ha) = bit₀(hc_vechi + f h s) = f

este valabilă și în cazul nul. Măsor f cu HMR și compensez semnul prin aplicația biliniară bit₀(ha), folosind CZ condiționate. Costul de ordonare pe dus este 10+11+24=45 T.

### Pe retur

Generez mai întâi f=bit₀(ha) prin 12 produse, câte unul pentru fiecare bit din h și o paritate din a. Refac pozițiile și valorile neordonate cu 24 de porți taxate. Recreez cele zece produse Eⱼ, apoi măsor indicatorul și rambursez termenul liniar și toate cele 11 produse ale formulei telescopice prin Z și CZ condiționate. Restabilesc auxiliarele. Costul suplimentar este 12+24+10=46 T. Cele 83 de semne pe sens includ toate aceste corecții și eliberările de la transferuri.

## Comparația care păstrează aceeași intrare

| VERIFIED, conversii cu aceeași ordonare | T dus | T retur | 16 utilizări dus și retur |
|---|---:|---:|---:|
| Neon, varianta SORTED | 338 | 338 | 10.816 |
| Comparare cu h păstrat | 288 | 289 | 9.232 |

Diferența de 1.584 T aparține aceluiași modul cu aceleași intrări. Cele două variante au fost evaluate direct în [testul conversiei](../receipts/quad.json). Rezultatul nu dovedește nicio reducere netă față de #76. Celelalte două moduri Neon cu permisivitate asupra ordinii au alt contract. În particular, ordinea doar între grupele superioare nu este cea folosită de schimburile mici de la capătul circuitului.

## Domeniul testelor

**VERIFIED.** Conversia a trecut lotul comun de 102.400 de probe ponderate și 40 de cazuri dirijate, 114 cazuri dirijate suplimentare, câte 51.200 de condiționări la k=34 și 35, 5.676 de instanțe din cele două familii de rang și 8.191 de cazuri incluzând fiecare diferență s nenulă atât cu o pereche reală cât și cu două. Nu însumăm aceste loturi ca probe oficiale. Pentru testele ponderate ale conversiei izolate au fost verificate 16.998.400 de semne HMR pe ambele sensuri. [Testul lanțului](interval.py) confruntă fiecare intrare a celor 16 blocuri cu starea de la același pas în versiunea care păstrează patru momente.
