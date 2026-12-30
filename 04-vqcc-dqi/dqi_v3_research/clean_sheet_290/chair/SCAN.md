# Faza direct din poziții și valori

**VERIFIED, componentă izolată.** Intrarea internă este lista ordonată a pozițiilor ocupate, cu datele asociate. Ieșirea este aceeași listă și faza cerută. Prețul în modelul de porți este 20.125 T, la un vârf local de 861 de qubiți. Lipsesc transformările dinspre și înapoi spre cele 70 de sindroame. Prețul lor nu este inclus.

Modelul de calcul este cel din [articolul competiției, secțiunile II și III.2](https://arxiv.org/pdf/2610.23832#page=12). Ideea de a codifica pozițiile prin Elias–Fano vine din [raportul Astra](../astra/REPORT.md), cu descrierea reprezentării în [Vigna, figura 1](https://arxiv.org/pdf/1206.4300#page=3). Folosirea unui indice cu un singur bit activ este înrudită cu [Babbush și colaboratorii, Unary Iteration](https://arxiv.org/pdf/1805.03662#page=9). Prețurile de aici se referă la porțile taxate în VQCC. Nu transferăm costurile fizice din aceste lucrări.

## 1. Ce se păstrează

**VERIFIED.** Pentru poziția oficială j, punem a=j+1, x=2^j în F de ordin 4096, cu modul 0x1053. Sortăm după a și adăugăm la început 35−k perechi (0,0). Scriem aᵢ=128 hᵢ+ℓᵢ. Pentru i de la 0 la 34 stabilim H[i+hᵢ]=1 într-un șir de 66 de biți inițial nuli. Indicii sunt strict crescători chiar când coordonatele superioare se repetă. Datele ocupă 66+35×7+35×12=731 de qubiți. Masca poziției fictive este zero.

Am testat trei variante pe aceleași intrări.

- În prima, cele 35 de cuvinte sunt amplitudinile eᵢ. Folosim direct măștile.
- În a doua, luăm gᵢ=xᵢeᵢ pe pozițiile reale și zero pe cele fictive. Ultimul cuvânt este S₀=Σgᵢ. Aplicăm 34×12 porți CX pentru a obține g₃₄ în locul lui S₀, apoi le inversăm după fază. Măștile devin (L_{x⁻¹})ᵀ M, unde L este matricea binară de înmulțire. Astfel g·(L_{x⁻¹})ᵀ M=e·M. Reducerea pe linii sintetizează transformarea ca XOR-uri clasice, apoi o inversăm. Această variantă expune direct un cuvânt al sindromului la ambele capete. Calcularea lui g din e la pregătirea datelor de test nu este o poartă gratuită dintr-un convertor.

- În varianta folosită de [arhitectura cu extrageri](EXCHANGE.md), cheia este direct x în loc de j+1. Pozițiile se ordonează după valoarea numerică a lui x. Cele 35 de cuvinte sunt valorile g. Adresarea măștilor se permută prin cablare statică și se aplică aceeași schimbare clasică de coordonate. Astfel, selectorul poate produce direct elementul de corp și valoarea scalată. [Registrul acestei variante](../receipts/scan_field.json) are 2.964.809 operații, la aceleași 20.125 T.

## 2. Cum citim poziția superioară

**VERIFIED prin inducție.** Pornim cu 32 de fire R, numai R₀ activ. La pasul i, pentru j de la 0 la 30 aplicăm CSWAP(Rⱼ,Rⱼ₊₁) controlat pe H[i+j]=0. Controlul negativ folosește X înainte și după. Pentru i>0 și h anterior pozitiv, perechea care ar putea coborî indicele este blocată de markerul anterior la i+h_anterior−1. După el, zerourile dintre markeri avansează bitul activ până la hᵢ. Markerul următor îl oprește. La capătul 31 nu mai este nevoie de oprire. Același argument cu limita din stânga tratează primul pas.

O transformare XOR pe supramulțimi dă U[S]=Σ_{j⊇S} Rⱼ. Pe un vector cu un singur bit activ aceasta este valoarea monomului S în cei cinci biți ai lui hᵢ. U[0]=1 se resetează prin X. Pentru fiecare S cu cel puțin două elemente luăm b bitul său cel mai mic. Identitatea U[S]=U[S fără b] U[b] permite HMR și CZ condiționat de rezultat. Parcurgem S descrescător ca ambii părinți să fie prezenți. Rămân cinci fire.

## 3. Evaluarea tuturor măștilor

**VERIFIED.** Pentru fiecare bit b al măștii, transformăm tabelul clasic A prin XOR pe submulțimi în 12 direcții. În caracteristică doi aceasta este propria inversă. A[S,T,b] este suma valorilor măștii b pentru toți indicii superiori incluși în S și inferiori incluși în T, priviți ca mulțimi de biți. Suma coeficienților cu S inclus în h și T inclus în ℓ recuperează exact masca de la (h,ℓ). Fiecare indice strict mai mic în ordinea de incluziune apare de un număr par de ori. Astfel argumentul este valabil pentru orice mască.

Pregătim simultan cele 120 de monomuri neliniare ale celor șapte biți ℓ. Pentru cei cinci biți ai lui h parcurgem în adâncime mulțimile de biți în ordine crescătoare în interiorul fiecărui produs. Avem cel mult patru produse temporare simultan. Pentru fiecare S nevid și bit de date b, pregătim p=U[S]·e[b]. Pentru S vid folosim bitul de date direct. Termenul cu T vid se aplică prin Z pe p condiționat de A[S,0,b]. Fiecare alt T folosește CZ pe p și monomul inferior, condiționat de A[S,T,b]. Suma binară este semnul dorit. În varianta scalată, g și măștile transformate înlocuiesc e și măștile inițiale.

Fiecare produs temporar este șters prin HMR și CZ condiționat pe factorii încă disponibili. Reconstruim cele 26 de monomuri superioare, constanta și inversăm transformarea XOR pentru următorul slot. La final putem șterge R în ordine crescătoare prin identitatea

    R[j] = H[34+j] · (1 + Σ_{p>j} R[p]).

Dacă bitul activ este la dreapta, al doilea factor e nul. Dacă este la stânga, poziția din H e după ultimul marker. La egalitate, ambii factori sunt unu. Plata fiecărei măsurători folosește Z pe H și CZ între H și fiecare R de la dreapta, toate condiționate de bitul măsurat. Nu este necesar un al doilea parcurs al listei.

În [simulator](scan.py), o măsurătoare cu rezultat m și valoare v produce exponentul m·v. Verificarea v=corecție dovedește anularea pentru ambele valori ale lui m. Niciun m nu schimbă fluxul operațiilor pe valori. Este suficientă verificarea independentă a fiecărui coeficient. Simulatorul grupează termenii de fază prin distributivitate pe întregi Python cu câte un bit pe probă. Acumulatorul este doar instrument de simulare. Circuitul folosește direct porțile Z și CZ enumerate.

## 4. Registrul de porți

**VERIFIED pentru această ordine.** Toate porțile taxate sunt necondiționate clasic.

| Operație | Pe slot | Total T |
|---|---:|---:|
| Avansare prin CSWAP | 31 | 1.085 |
| Produse inferioare CCX | 120 | 4.200 |
| Produse superioare în adâncime CCX | 26 | 910 |
| Produs cu bitul de date CCX | 372 | 13.020 |
| Reconstrucția indicelui CCX | 26 | 910 |
| **Total** | **575** | **20.125** |

Vârful este 731+max(32,5+120+4+1)=861. Alocatorul refolosește fiecare fir numai după resetare și verifică starea inițială la ieșire. Fiecare execuție folosește 19.072 HMR, 19.536 CZ și 32 Z pentru corecții, plus 1.706.880 CZ și 13.440 Z pentru măști. Sunt 49.153 de biți clasici, incluzând cele 12 zerouri de umplere și un bit HMR reutilizat. Nu există Z_POW. [Varianta brută](../receipts/scan.json) are 2.376.763 operații, iar [cea scalată](../receipts/scan_scaled.json) are 2.965.625, fără directive de declarare a registrelor.

**VERIFIED pe aceleași date.** Fiecare variantă a trecut 102.400 de probe ponderate și 40 de probe dirijate cu toate greutățile, limitele și grupările de poziții. Am folosit toate cele 4.095 de măști independente pe fiecare probă aleatoare. Am verificat 1.952.972.800 de coeficienți HMR per variantă pe lotul ponderat. Am comparat faza cu accesul direct la datele necomprimate, am verificat toți indicii după fiecare pas și am comparat amprenta măștilor după inversare. Cele trei variante au același lot. Zero nepotriviri. Nu există împărțire la o variabilă cuantică. Matricile clasice folosesc numai puncte publice nenule.

**PROJECTED pentru ansamblu.** La un vârf global de 865 de qubiți, conversia dus și retur, inclusiv orice istoric și toate reparațiile de fază, are împreună mai puțin de 305.231,175351 T la zero erori. La 889 rămân sub 287.901,263129 T. În timpul fazei, conversia poate lăsa cel mult 4, respectiv 28 de qubiți suplimentari ocupați. Dacă etapele ar trebui să păstreze întregul sindrom în paralel, aceste bugete de spațiu ar fi depășite. Modulul nu se poate substitui direct căutării Chien din #76.

