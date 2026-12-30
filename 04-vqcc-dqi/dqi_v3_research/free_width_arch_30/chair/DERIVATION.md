<!-- SPDX-License-Identifier: Apache-2.0 -->
# Extragerea fără cifre sau lungimi furnizate

## Convenții și domeniu

Folosesc exclusiv exemplul public DQI cu 70 de momente. După inversarea ordinii și pătrarea fiecărui coeficient, schimbarea de bază liniară din [R13](../../free_width_arch_13/chair/CONTROLS.md) dă 35 de coordonate peste E, extensia pătratică a lui GF(4096) cu θ²+θ=2048. Avem t=(X+θ)/(X+θ̄), q=X²+X+2048 și S=H(X(t))/(1+t). H este partea polinomială a lui q³⁵ înmulțit cu seria momentelor transformate. Relația cu faza pe suport este cea din [R28](../../free_width_arch_28/chair/DERIVATION.md).

**VERIFIED, domeniu algebric.** Următoarele formule acoperă orice succesiune de blocuri simple și triple de lungime totală cel mult 35, terminată cu zerouri. Nu acoperă un bloc de lungime cel puțin cinci. Un bloc simplu aplică

    a=S(0),   d=1/a,   Snou=(1/S+d)/t + conjugat(d).

Pentru un bloc triplu scriem S=tR, R(0)≠0, W=1/R. Blocul emite 0,d,b unde d=W₀ și b=W₁+conjugat(d). Prin formula omogenă din [R12](../../free_width_arch_12/max_bridge/REPORT.md), șirul nou este

    (W + d + t(b+conjugat(d)) + t²(d+conjugat(b)) + t³ conjugat(d))/t².

Constantele de adunat la cele două poziții următoare sunt deci d+conjugat(b) și conjugat(d).

## Pivotul artificial și cele două corecții

Pentru a=0, introduc 1 doar pe durata inversării. După scoaterea constantei, coada lui 1/(1+tR) este R/(1+tR). O scriu Ψ₁(R), unde Ψ_c(R)=R/(1+cR). În caracteristica doi, Ψ_c compusă cu Ψ_d este Ψ_(c+d). Dacă înaintea unei noi poziții nule am Ψ_c(tR), după pasul artificial rezultă Ψ_(t+tc)(R). După j asemenea poziții consecutive, cu c inițial zero,

    c=t+t²+...+tʲ,     1/Ψ_c(R)=1/R+c.

La o poziție activă adaug înapoi coeficienții lui c după scoaterea constantei. Nu trebuie calculată inversa lui R într-un circuit separat. Pentru un bloc triplu, poziția finală conține b. Înainte de pas o schimb condiționat cu primul zero al blocului. Aplic cele două ajustări ale cozii din formula anterioară înaintea schimbului și refac schimbul după pas. În interiorul unui bloc triplu, cifra din mijloc este nenulă. Între două cifre active sunt cel mult două poziții artificiale, la îmbinarea a două triple. După oprire, o coadă nulă rămâne nulă indiferent de j.

Omiterea succesivă a corecției de ordin unu, a celei de ordin doi, a termenului d+conjugat(b) și a termenului conjugat(d) a modificat 3.775, 1.095, 3.770 și 3.761 dintre cele 3.961 de rezultate. Aceste controale negative verifică sensibilitatea testului pe cuvinte.

## Marcajele se șterg pe aceleași fire

La indicele i folosesc Kᵢ=Pᵢ₋₂(1+Pᵢ₋₁), Pᵢ=[cifraᵢ=0](1+Kᵢ), Zᵢ=Pᵢ+Kᵢ, cu indici negativi nuli. K indică poziția înaltă a triplei. P marchează începuturile de triple și sufixul de oprire. Z marchează toate pozițiile artificiale. Înaintea unui pas care nu este înalt, valoarea la zero are aceeași nulitate ca cifra emisă. Astfel marcajele se pot calcula și din sens invers. Când Zᵢ este zero, se aplică după inversare corecțiile Zᵢ₋₁ și Zᵢ₋₁ Zᵢ₋₂. Întoarcerea le retrage înainte de inversare.

[Programul uniform](source30.py) folosește trei ferestre consecutive de 15, 11 și 9 poziții. La o tăietură recalculez din cifrele anterioare cel mult 26 de marcaje și șterg toate marcajele mai vechi decât ultimele patru. Împărțirea testului de zero din [coloana cu salturi](sparse30.py) se adaptează spațiului disponibil. În timpul inversării sunt cel mult 15 marcaje P, un control și 24 de fire de lucru. Vârful măsurat este de 840+15+1+24=880 Q. Niciun semn HMR al extracției nu rămâne de plătit la trecerea în coloană.

## Inversarea cu termen constant unu

Scriu seria efectivă a+tB ca a(1+tdB). După inversarea lui a prin [R23](../../free_width_arch_23/neon_local/check.py), înmulțesc fiecare coeficient din B cu d. Inversez seria cu termen constant unu folosind [R17](../../free_width_arch_17/chair/ratio.py). Înmulțesc încă o dată coada cu d. Pentru fiecare set de produse, [R11](../../free_width_arch_11/max_pair24/check.py) achită împreună semnele HMR prin norma factorului comun. Inversarea seriei este involutivă. Ordinea controalelor exterioare se inversează la retur.

Pe ponderate și pe cazurile dificile am utilizat [simularea accelerată](fast30.py) doar la extracție. Pentru trei registre disjuncte, un CCX conjugat prin stelele CX are efectul exact z ^= paritate(L)·paritate(R) pe fiecare țintă selectată. Stelele se anulează pe ambii operanzi. La măsurare, fiecare mască CZ_IF primește separat același produs de parități. La suprapuneri rulează simulatorul original. Contabilitatea include ambele stele și toate operațiile logice. [Verificarea](consolidate.py) cere egalitate cu numărul fiecărui tip de poartă din executarea necomprimată pe 3.961 de intrări și cu amprentele independente de la ambele capete. Comprimarea simulatorului nu reduce costul declarat.

## Fuziunea între trepte

În [varianta cu scalări combinate](fusion30.py), primele trei poziții ale seriei curente sunt materializate, inclusiv pozițiile necesare corecțiilor unei triple. Celelalte conțin coeficientul dorit împărțit prin factorul efectiv D al pasului anterior. D este cifra anterioară când a fost activă și 1 când a fost artificială. Pentru o cifră înaltă, un schimb cu zeroul ei inițial și un X controlat instalează temporar 1. La sfârșit se reface aceeași cifră, chiar dacă era nulă.

Dacă d este inversul noului pivot efectiv, înmulțesc primele două poziții ale cozii și D cu d. În registrul precedent apare Dd. Înmulțesc toate celelalte poziții o singură dată cu Dd, apoi aplic aceeași inversare cu termen constant unu. Înmulțesc doar primele trei poziții noi cu d și împart Dd prin d. Celelalte poziții au acum exact factorul amânat d. La ultima legătură se materializează întreaga ieșire. La retur obțin Dd împărțind D la pivotul efectiv restaurat, împart coada lungă prin Dd și refac D. Indicii publici ai legăturilor sunt independenți de date.

## Calculul exact al reducerii

Numerotez primii pași de la zero. O legătură care se termină la i, cu 1≤i≤31, elimină câte o scalare a m=32−i coeficienți pe sens. În sens direct se adaugă două produse de 99 T, 84 T la împărțire, 273 T pentru achitarea comună și, pentru i≥3, două schimburi a câte 24 de biți cu testele lor. Notăm cu cᵢ=555+50[i≥3] acest cost. La retur, pe lângă cᵢ plătim fie două inversări de 354 T, fie diferența de 84(m−1) T pentru grupul exclusiv de împărțiri. A doua formulă scade produsul celor două componente comune care există doar în grupul cu înmulțiri.

    economie(i) = 198m − 2cᵢ − min(708, 84(m−1)).

În familia aceasta, o legătură mută exact costul de la ieșirea precedentă și intrarea curentă. Prima grupă consumă permanent cele două poziții de control și ultima produce minimum trei poziții, deci numărul resurselor comune din acestea nu depinde de cealaltă legătură. Costul este aditiv, iar alegerea optimă dintre cele 2³¹ submulțimi rezultă din semnul fiecărui termen. Sunt avantajoase exact i=1…22. La i=22 câștigul este de 62 T, la i=23 cea mai bună dintre cele două alegeri pierde 100 T. [Programul de numărare](ledger30.py) verifică suma pe fiecare cifră și sens. Optimizarea este locală acestei familii.

## Ce ar trebui schimbat pentru 285 B

**PROJECTED.** Chiar dacă eliminăm gratuit toate cele 615.780 T ale inversărilor cu termen constant unu, rămân 268.320 T la extracție. Mai general, o metodă care plătește fie și un singur produs E de 99 T pe fiecare coeficient ulterior, la fiecare pas, pe sens, plătește 2×595×99=117.810 T doar pe acestea. La 880 Q după coloana și citirea măsurate rămân 92.324 T pentru pragul de 285 B. Pot încăpea cel mult 466 de produse E pe sens dacă restul extracției este gratuit. Prin urmare transferul pe mai multe poziții trebuie să evite cel puțin 129 de astfel de produse pe sens sau să modifice prețul ori interfața. Aceasta este o condiție pentru programul tarifat explicit, nu o limită generală pentru circuitele reversibile.
