<!-- SPDX-License-Identifier: Apache-2.0 -->
# Același circuit pentru numitor și numărător

[Simetria în fracția cu pași impari](../max_terminal/REPORT.md) conduce la o variantă pentru banda de perechi. Cele două benzi diferă. În continuare d are ℓ+2 coeficienți și blocul are 2ℓ+2 poziții, inclusiv ℓ zerouri la început. Ordinul din fiecare bloc se păstrează la inversarea listei de blocuri.

## Care polinom rezultă

Pentru fiecare bloc pun M(d)=[[d,z^(ℓ+2)],[z^ℓ,0]] și J=diag(z²,1). Atunci M(d)J=JM(d)ᵀ. Dacă produsul în ordinea de extracție este

    T=M₁…Mᵣ = [[F,z²G],[p,z²q]],

primul rând reprezintă chiar cei doi continuanți de la ieșirea [sintezei](PAIRED.md). Acțiunea fiecărui bloc asupra cozii r este z^ℓ/(d+z^(ℓ+2)r). De aici S=p/F pe seria brută. Produsul în ordine inversă este JTᵀJ⁻¹, deci primul rând este (F,z²p). Acest calcul are sens și la z=0 ca identitate polinomială, după anularea factorului z².

La un suport de m puncte, det(T)=z^(2m). Rezultă Fq+pG=z^(2m−2) când m>0. Scriu D=revₘ F, V=revₘ₋₁ G și P=revₘ₋₁ p. La inversarea polinoamelor se obține **VP=1 mod D**. Astfel, la orice rădăcină simplă nenulă a lui D, greutatea căutată este P/D′. Scara comună nu cere normalizare. La m=0, D=1 și P=0.

[Testul de inversare](rot35.py) include comparația exactă a lui FS cu p modulo z⁷⁰ și a produsului VP cu unitatea modulo D. [Circuitul cu rotație](direct35.py) primește coeficienții în ordinea originală și calculează fizic D și P. Determinarea lui P nu livrează încă P/D′.

## Inversarea perechilor

Fie aᵢ,bᵢ perechile succesive. Marcajul de început al unui salt este

    jᵢ = (1+jᵢ₋₁) [aᵢ=0] [bᵢ≠0],   j₋₁=0.

O pereche complet nulă poate fi partea a doua a unui salt valid. De aceea condiția pe jᵢ₋₁ este esențială. Se schimbă cele două perechi adiacente controlat de jᵢ, apoi se inversează public ordinea perechilor. Toate marcajele sunt disjuncte. Începutul de la i ajunge la 33−i. Un șir de perechi nule înainte sau după blocuri nu produce marcaje. Citirea inversă a aceleiași reguli pe banda nouă curăță toți biții de control.

În prima variantă, după schimb, cele h=35−m perechi nule de la început sunt mutate înapoi la sfârșit. Pentru a calcula h fără un contor de grade extern, folosesc faptul că o pereche i din sufix este inactivă exact când aᵢ=bᵢ=0 și jᵢ₋₁=0. Suma XOR a diferențelor (35−i) XOR (34−i) pentru acești i este h prin telescopare. Se rotesc împreună câte 24 de fire de date și un bit de marcaj. Cei șase pași de rotație au cost 6×34×25=5.100 T pe sens. Numărul h se șterge pe banda rezultată prin aceeași formulă.

## Eliminarea rotației

[A doua variantă](idle35.py) folosește direct blocurile inversate cu perechile nule la început. Pentru fiecare ceas fizic aplic două transformări în jurul pasului standard.

1. Dacă ambele cuvinte care intră sunt zero, inversez bitul unitate din A₀. Pe un pas gol starea veche este (1,0) cu restul pozițiilor zero. Ea devine (0,0). La o a doua pereche autentică a saltului, primul pas a pus deja D₀=uA₀≠0 în locul primului cuvânt. Testul distinge deci inclusiv salturile care se terminau în doi coeficienți nuli.
2. După pas, fie D și Q rândurile fizice noi. Inversez bitul unitate din D₀ când Q₀ și Q₁+D₂ sunt ambele zero. La primul ceas este suficient Q₀=0. La o pereche obișnuită sau la deschiderea unui salt, Q₀ este vechiul A₀ nenul. La închiderea unui salt, Q₀ se anulează, însă Q₁+D₂ este exact A₀ de la deschiderea lui. Numai starea goală declanșează ambele corecții.

Pentru a șterge marcajul de salt la retur, verific și că rândul anterior era activ. Altfel un ceas gol urmat de o pereche nenulă ar lăsa un control rezidual. Prima versiune a testului sintetic a prins tocmai acest caz. Primul ceas tratează separat transformarea (0,u,v,w) în (0,w+1,u,v) prin două schimburi controlate.

În acest fel, orice număr de ceasuri inițiale goale lasă starea (1,0) extinsă cu zerouri. Nu se păstrează un bit de pornire. La capăt, dacă Q₀=0 se desface reprezentarea ultimului salt. Pentru suportul vid această operație adună numai zerouri. Inversarea la lungimile fixe 36 și 35 dă **D*=X^h D și P*=X^h P**. Rădăcinile nenule sunt aceleași. Pe suport, (D*)′=X^h D′, deci P*/(D*)′=P/D′.

**Restricție importantă.** La h≥2, zero este o rădăcină multiplă. Nu se poate presupune că (D*)′ este o unitate modulo D*. Este suficient un reprezentant K care satisface P*=(D*)′K mod D*. [Prima construcție](TERMINAL.md) și [varianta în coordonate de serie](DUAL.md) folosesc această identitate și verifică egalitatea pe suportul nenul.

Niciunul dintre aceste programe nu extrage fizic banda din cele 70 de momente. Ratele de acoperire se raportează separat pentru calculele pe cuvinte, permutarea pe porți și sinteza completă a perechii.
