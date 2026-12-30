<!-- SPDX-License-Identifier: Apache-2.0 -->
# Două recurențe pentru aceleași momente

Folosesc seriile în x, cu toate operațiile în caracteristica doi. Intrarea S are 70 de coeficienți. La fiecare pas, seria activă este R=U/V cu V₀ nenul. Inițial (U,V)=(S,1). Aleg c=1 pentru fracția Stieltjes și c=2 pentru recurența pe perechi. Dacă R este zero, las numai zerouri până la sfârșitul benzii.

### Blocul comun

Pentru ℓ=ord(U), h=2ℓ+c și k=ℓ+c, notez J=U/x^ℓ și d=(V/J) mod x^k. Banda primește ℓ zerouri urmate de cei k coeficienți ai lui d. Primul dintre aceștia este nenul. Pasul este

    U'=(V+d J)/x^k,             V'=J
    F'=d F+x^k G,               G'=x^ℓ F
    R=x^ℓ/(d+x^k R').

Rândurile F,G încep din 1,0. F₀ rămâne nenul. La retur, din ordinul lui G' obțin ℓ, apoi F=G'/x^ℓ. Împărțirea F'/F modulo x^k dă d, iar (F'+dF)/x^k dă G. La c=1, F are lungime declarată ⌊n/2⌋+1, iar G are lungime ⌈n/2⌉ după n poziții. Unul dintre cei doi coeficienți de sus este 1 prin inducție. La c=2, n=2m, lungimile sunt m+1 și m.

Pentru a verifica și lungimea, consider raportul complet redus U/V al momentelor de greutate w. Are deg V=w și deg U<w când w>0. Caracteristica punctelor nenule și distincte asigură lipsa anulărilor cu numărătorul. Convenția pentru raportul zero este lungimea zero. Pentru c=1, lungimea este max(2 deg V,2 deg U+1). Pentru c=2 ea este 2 max(deg V,deg U+1). În ambele cazuri, dacă deg V>deg U+c−1, termenul dominant din V supraviețuiește în V+dJ. În celelalte cazuri, gradul lui J determină lungimea următoare, chiar dacă termenii de sus se anulează. Nu apar factori comuni deoarece gcd(V,J)=1 și J₀≠0. Lungimea descrește cu h, deci pe intrarea promisă fiecare bloc este complet și oprirea este la 2w. La c=2, pentru deg V=deg U+1 ambii termeni pot atinge egalitatea după actualizare.

### Anularea termenilor încrucișați

Relația determinantului se scrie FV+x^c GU=1. Rezultă prin înlocuire în pas sau din cazul inițial. Definim P=FU și W=GV. Deoarece F este o unitate, ord(P)=ℓ. Din FV=1+x^c GU și ord(U)=ℓ obțin

    d = 1/(P/x^ℓ) mod x^k
    x^h (P'+W) = x^ℓ d + d² P
    W' = P.

Pentru relația a doua, înmulțesc F' cu U', apoi înlocuiesc FV+x^c GU cu 1. Astfel, la c=1 un pas simplu are numai un multiplicator d₀². La c=2 doi coeficienți consecutivi dau d₀²+x²d₁², cu o poziție liberă între termeni. În ambele cazuri pătratele se calculează liniar pe biți.

### Reconstrucția la fiecare paritate

După n poziții există polinoame L,M cu xⁿU=FS+L și xⁿV=x^c GS+M. Inițial L=0 și M=1. Din relațiile de transfer rezultă L'=dL+x^ℓ M și M'=x^k L. În particular, deg(FL)<n. Pentru c=1 se poate verifica prin inducție cu deg L≤⌊(n−1)/2⌋ și deg M≤⌊n/2⌋. Pentru c=2, n=2m, avem deg L≤m−1 și deg M≤m. Așadar coeficienții activi ai lui P sunt exact

    Pⱼ = [x^(n+j)] F² S = Σᵢ Fᵢ² Sₙ₊ⱼ₋₂ᵢ.

În particular, pentru c=2 avem P₀ și P₁ din două produse scalare cu aceiași multiplicatori. P₀ folosește pozițiile pare și P₁ pe cele impare. Pentru oricare c, capul din P se recuperează din d prin P[:h]=x^ℓ/d mod x^h. Coeficientul lui Sₙ₊ⱼ este F₀²≠0, deci se poate reface chiar și sufixul de după ultima oprire, unde P este zero.

Calculele se verifică prin [inversări de serii](stieltjes.py), [perechea U,V](transfer.py), [filtrul P,W](parity.py) și [recurența pe perechi](double35.py). Amprentele benzii se compară pentru aceeași valoare c. Între c=1 și c=2 se compară momentele și perechea normalizată de la ieșire. Ordinea de parcurgere din cod grupează coloanele numai pentru referința numerică.

### Limita de spațiu

Identitățile nu furnizează acces gratuit la S₀,…,Sₙ₋₁ după suprascriere. Nici păstrarea simultană a ambelor cozi integrale P și W nu încape la început. Prețul unei secvențe de sinteză din d măsoară doar acel segment. Costul intrării în această reprezentare rămâne de stabilit printr-o construcție pe fire.
