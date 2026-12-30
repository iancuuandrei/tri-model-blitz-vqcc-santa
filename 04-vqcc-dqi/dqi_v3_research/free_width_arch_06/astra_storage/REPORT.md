<!-- SPDX-License-Identifier: Apache-2.0 -->
# astra_storage · Stocarea unei parități la 5→7

**Verdict · fără build.** Există o codificare reversibilă în 71 de cuvinte la frontieră. Programul evaluat pentru acces și restaurare costă 400 de produse și 16 inversări pe sens, cu memorie de lucru suplimentară. Varianta mai simplă care păstrează A întreg și înlocuiește B cu o paritate pierde informație chiar pe intrări cu 35 de pași unitari.

## O coliziune exactă

În [recipisă](receipt.json), `collision_pairs.even` conține două intrări cu câte 35 de poziții distincte nenule și ponderi nenule. Din cele 70 de momente diferă **numai S₁**, 397 versus 396. Ambele au c=1, același pachet și A=(1007,131,131,1007,0,0). Chiar și X=(71,71,70,0) coincide. Totuși H este (71,71,1314,1381) versus (71,71,1380,1315). Prin urmare nicio funcție neliniară a lui A, a cozii și a momentelor fără S₁ nu poate da răspunsul corect în ambele cazuri. Aici intră și păstrarea ultimelor cinci momente consumate. Mai mult, dacă înmulțim toate ponderile din ambele intrări cu același λ nenul, Dᵢ se împarte la λ pentru i impar și rămâne identic pentru i par. H se înmulțește cu λ. Diferența izolată pe S₁ poate avea deci orice valoare nenulă. O proiecție binară liniară fixă folosită alături de A trebuie să aibă rang 12 pe subspațiul lui S₁.

Cele trei perechi din [check.py](check.py) exclud **orice** substituție a lui B prin cele cinci valori αS₂ᵢ+βS₂ᵢ₊₁ cu α,β fixe, păstrând numai A, coada, controlul și pachetul. Perechile `even` și `odd` tratează coeficienții nuli. Pentru `sum`, diferențele pe cele două parități sunt identice. Înmulțind toate pozițiile cu t=α/β, momentul n capătă factorul tⁿ, deci combinațiile coincid. Prin recurență D′ᵢ(z)=t^(−2⌊i/2⌋)Dᵢ(tz), iar H′ⱼ=t^(10+j)Hⱼ. Se conservă egalitatea lui A, inegalitatea lui H și regularitatea. Am testat și cele 4.095 de rapoarte prin gradul 7. Proba nu exclude coeficienți care variază cu i sau păstrarea altor date.

Martorii sunt separați de lotul furnizat. Pentru fiecare pereche am folosit două suporturi cu un punct comun, 1. Pe reuniunea de 69 de puncte, coeficienții de grade 0…9 ai bazei Lagrange aplică diferența prescrisă a momentelor. Împărțim apoi ponderea punctului comun. Programul recalculează direct toate cele 70 de momente, cei 35 de pivoți și rădăcinile numitorului final pentru fiecare intrare.

## Codificarea care se inversează

La tăietura m păstrez (A₀,L₁…Lₘ,O₀…Oₘ₋₁), urmate de S[2m:70]. Aici Oᵢ=S₂ᵢ₊₁, Eᵢ=S₂ᵢ, fᵢ=Lᵢ+zNᵢ, rᵢ=1/Dᵢ,₀. Sunt 2m+1 cuvinte de prefix. La m=5 rămân 60 pentru coadă. La intrarea din A,B extrag multiplicatorii prin împărțire descrescătoare, apoi obțin O prin ultima egalitate de mai jos. La intrarea alternativă din S calculez L direct.

    Lᵢ₊₁ = 1 / Σⱼ₌₀…ᵢ Dᵢ,ⱼ² Eᵢ₋ⱼ
    Nᵢ₊₁ = Lᵢ₊₁² Σⱼ₌₀…ᵢ Dᵢ,ⱼ² Oᵢ₋ⱼ
    Eᵢ = rᵢ rᵢ₊₁ + rᵢ² Σⱼ₌₁…ᵢ Dᵢ,ⱼ² Eᵢ₋ⱼ
    Oᵢ = rᵢ₊₁² Nᵢ₊₁ + rᵢ² Σⱼ₌₁…ᵢ Dᵢ,ⱼ² Oᵢ₋ⱼ

Primele două sume sunt coeficienții 2i și 2i+1 ai lui Dᵢ²S. După eliminarea numărătorului de grad sub i aceștia sunt Dᵢ,₀²(x,y). De aici rezultă cele patru identități. Din L,O refac succesiv N și rândurile inclusiv B. Din rₘ furnizat refac rᵢ=Lᵢ₊₁rᵢ₊₁, apoi E în ordine crescătoare. Nu împart prin coeficientul de grad maxim și nu cer rădăcini distincte ale lui A.

## Proiecția și prețul

Pun C=AB, V=[AS]₀,ₘ, W=[BS]₀,ₘ₋₁. Determinantul AW+BV=z^(2m−2) dă H=(AS+V)(BS+W)/z^(4m−2). Cum VW are grad sub 2m−2, rezultă pentru p,q în {0,1}

    H₂q₊p = T₂q₊p + Σⱼ₌₀…ₘ₋₁ C₂ⱼ₊p S₂ₘ₋₁₊q₋ⱼ².

Sunt suficiente S₅…S₉ și T₀ la gradul 5. C costă 10 produse. Pentru fiecare paritate transpun înmulțirea unui polinom de lungime 5 cu unul liniar, la 5 noduri finite și infinit. Doar termenul de la infinit citește T₀, iar el modifică doar perechea superioară. Îl aplic primul la dus și ultimul la întors. Cele două parități consumă încă 12 produse.

M numără un produs variabil, I o inversare. Evaluările simple P din A,B, D spre rânduri și DE spre rânduri și momente costă respectiv 44 M + 4 I, 37 M și 59 M. La P, împărțirea costă 25 M + 4 I, iar refacerea lui O costă 19 M. La D folosesc 19 M pentru pante și 18 M pentru rânduri. Recuperarea lui E adaugă 22 M. Număr separat calculul și anularea rețelelor după copierea prin XOR.

| Operație pe sens | M | I |
|---|---:|---:|
| Intrare din A,B, cu ștergerea datelor înlocuite, 2(P+D) | 162 | 8 |
| Refacere, actualizare H, copiere A,B și anularea temporarelor, 2(DE+10 M)+12 M | 150 | 0 |
| Ștergerea codificării din A,B restaurate, 2P | 88 | 8 |
| **Legătura din starea vie** | **400** | **16** |
| Varianta din S prin H₅, înlocuind prima linie cu 198 M + 12 I | 436 | 20 |

Varianta brută folosește 40 M + 6 I pentru codificare și pachet, apoi DE pentru a elibera paritatea înlocuită. Ea înlocuiește și prefixul 0→5. Cele două rânduri ulterioare sunt comune. Tariful ipotetic de 42 T/M ar permite doar 34 M pentru cei 1.437 T suplimentari, chiar cu inversări gratuite. Este o comparație pentru acest program.

**Verificare pe cuvinte.** Din 103.078 de cazuri, 102.329 ajung la 5 și 102.268 la 7. Zero diferențe la codificare din ambele surse, restaurarea lui A,B și a momentelor, H, cele două rânduri, retur și păstrarea datelor inactive. Banca temporară de 10 cuvinte a schimbului și temporarele aritmetice nu încap în cele două cuvinte libere. Nu am sintetizat porți, control, semne HMR, fază, salturi sau interfața finală. Q, costul în T, scorul și economia netă rămân necunoscute. Singurul scor certificat rămâne #76, 306,231705418 B.
