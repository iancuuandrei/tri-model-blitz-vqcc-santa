# Fable · audit de măsurare și evidență · clean sheet sub 290B

**Verdict.** Pragurile din BRIEF sunt corecte. Dovezile existente nu certifică nimic pentru un circuit nou. Trei lucruri schimbă felul în care trebuie citite rapoartele rundei 1: (1) cele 307.200 de probe „oficiale” ale #76 sunt incluse în cele 512.000 native, iar competiția folosește o sare privată, deci orice rulare locală este o prognoză a unei extrageri nevăzute; (2) un test curat pe 102.400 de probe ratează în 51–82% din cazuri defectele de frecvența celor care au lovit deja #55 și #63; (3) tabelul pe etape din arhivă este o reconstituire, cu două „economii” sub pragul de zgomot. Nu am proiectat circuite, nu am citit .kmb, nu am rulat și nu am importat verificatorul.

Etichete: CERTIFIED = rulare oficială arhivată a întregului circuit. VERIFIED = aritmetică exactă sau recalcul propriu, cu domeniul spus. PROJECTED = model sau presupunere.

## 1. Bugete exacte la zero erori

**VERIFIED** (Decimal, 60 de cifre, pe regula publică: ecuațiile 4 și 42 din articol și liniile 13–22 din docstringul verificatorului). La k=0, N=102.400, δ=2⁻¹²⁸: ε⁺=8,660587·10⁻⁴ și R₀=1,1912604648115832. Scorul #76 se reproduce la 306.231.705.417,759. Toate cele 12 praguri din BRIEF coincid cu valoarea exactă la sub 5·10⁻⁷ T. Cinci dintre ele (864, 870, 879, 882, 889) sunt rotunjite în sus, fără efect practic. Forma sigură este totalul întreg pe o extragere de 102.400.

| Q | T strict sub | Total încărcat maxim pe extragere | Față de media #76 | Prețul ultimului qubit |
|---|---:|---:|---:|---:|
| 840 | 345.010,805417 | 35.329.106.474 | +19.743,88 permis | 822,9 T |
| 865 | 325.356,175351 | 33.316.472.355 | +89,25 permis | 753,6 T |
| 866 | 324.605,209242 | 33.239.573.426 | −661,71 necesar | 751,0 T |
| 875 | 317.961,958272 | 32.559.304.527 | −7.304,97 necesar | 728,0 T |
| 882 | 312.934,970900 | 32.044.541.020 | −12.331,95 necesar | 710,8 T |
| 889 | 308.026,263129 | 31.541.889.344 | −17.240,66 necesar | 694,1 T |

Restul valorilor Q sunt în [check_output.txt](check_output.txt).

- La media T a lui #76, cel mai mare Q admis este 865. La Q=889 trebuie tăiat 5,30% din T.
- Intrarea ocupă 840 de qubiți, deci orice proiect cu media T ≥ 345.010,81 este exclus la orice lățime. Invers: T=330.000 cere Q≤858, 320.000 cere Q≤872, 310.000 cere Q≤886, 300.000 cere Q≤900, 280.000 cere Q≤932.
- R₀ ține numai de N=102.400. La N=204.800 pragul pentru Q=889 ar fi 324.608,82. Un raport care folosește alt R măsoară altceva. Articolul spune că toate soluțiile exacte plătesc același R≈1,19.
- Prețul unei probe greșite: o eroare într-o extragere ridică R cu 0,4593%, adică 1.493,835 T la media #76 (confirmă cifra din runda 1). La pragul de 290B asta înseamnă 1.408,2 T la Q=889 și 1.487,4 T la Q=865. Dacă se mediază trei extrageri și una are o eroare, costul este 470,8 T. Două erori costă 2.596,6 T, 25 de erori costă 6,27%.
- Regula publică taxează erorile și refuză scorul abia la ε⁺≥1/16. Afirmația din arhivă că verificatorul respinge orice eroare (F-DQI-10) este o politică a echipei, nu comportamentul descris în articol. Ținta acestei runde rămâne zero erori.
- Control încrucișat: scorul de 307,785B al lui #55-Full cu două erori oficiale dă T=325.918,88 dacă erorile sunt în două extrageri diferite și scorul este media celor trei. Valoarea așteptată este 325.918,43. Celelalte două citiri dau 325.992,95 și 350.827,14. Formula și medierea pe trei extrageri sunt deci consistente cu arhiva.

## 2. Ce nu certifică dovezile existente

**Suprapunerea probelor.** CERTIFIED: cele trei rulări oficiale ale #76 au aceleași săruri și aceleași totaluri ca primele trei native. Probe aleatoare distincte: 512.000, nu 819.200. Cele 4.352 istorice sunt cazuri alese, nu extrageri, și nu intră în nicio rată. În runda 1 toate testele consiliului au folosit aceeași cohortă de 102.400 (sămânța 0x76D310). „3.379.200 de egalități” și „1.433.600 de tranziții” înseamnă tot 102.400 de probe independente. Un defect absent din cohortă este absent din toate testele deodată.

**Sarea privată.** Articolul spune că sămânța vine din SHA-256 al fișierului, combinat în competiție cu o sare privată. Orice octet schimbat dă intrări noi. Rulările locale, inclusiv cele CERTIFIED, sunt extrageri diferite de cea a clasamentului. Nu știu câte extrageri și ce N folosește clasamentul.

**Evenimente rare.** VERIFIED ca aritmetică, PROJECTED ca aplicare la un circuit nou.

| Rata pe probă | Ratată de 102.400 | Ratată de 307.200 | Ratată de 512.000 |
|---|---:|---:|---:|
| 2⁻¹² (un element de corp nul) | 1,4·10⁻¹¹ | ≈0 | ≈0 |
| 3·10⁻⁵ | 4,6% | 0,01% | ≈0 |
| 10⁻⁵ | 35,9% | 4,6% | 0,6% |
| 2/307.200 (#55-Full, arhivă) | 51,3% | 13,5% | 3,6% |
| 1/512.000 (#55-Clean, arhivă) | 81,9% | 54,9% | 36,8% |
| 2⁻²⁴ | 99,4% | 98,2% | 97,0% |

- Zero erori din 512.000 dau o limită superioară de 5,85·10⁻⁶ la 95%. La această limită, o extragere nouă de 102.400 eșuează cu 45,1%, iar trei cu 83,4%. Raportul de verosimilitate între „reparat” și „rata 1/512.000” este doar 2,72. Cifrele #76 nu disting cele două ipoteze. Arhiva însăși scrie zero_error_guarantee: false.
- Eroarea de greutate 29 a lui #63 a apărut în a cincea extragere nativă, după trei extrageri oficiale curate. Este un caz real în care trei treceri oficiale nu au certificat.
- Pentru 95% șanse de trei extrageri curate trebuie p ≤ 1,67·10⁻⁷ (2⁻²²·⁵). Statistic, asta cere circa 17,9 milioane de probe fără eroare. Singura cale practică este demonstrarea mulțimii excepționale.
- Nu cunosc câte geometrii sau variante au fost încercate înainte de #76. Dacă au fost mai multe, zero din 512.000 este optimist.

**Legea greutăților.** VERIFIED: am recalculat w_k² independent (bisecție Sturm și recurență, fără NumPy). Greutatea medie este 31,046737331746641 și diferă de fișierul coordonatorului cu 7·10⁻¹⁵. P(k≤18)=3,47·10⁻⁶: 0,35 probe așteptate pe extragere, cel puțin una în 29,9% din extrageri și în 65,5% din seturile de trei. Greutățile mici nu sunt „niciodată”. Probe așteptate pe extragere: k=19 → 1,1; k=20 → 4,1; k=21 → 14,0; k=22 → 43,8. Cohorta rundei 1 a văzut doar 19–35, deci k≤18 este netestat. Pentru un risc sub 5% pe trei extrageri, proiectul trebuie să fie exact pentru orice k≥17; sub 1%, pentru k≥16. Regula rundei cere oricum toate greutățile.

**Tabelul pe etape din arhivă.**
- CERTIFIED este doar totalul. Mediile pe etape sunt reconstituite din gărzile clasice, iar Chien este reziduul, deci absoarbe orice eroare de reconstituire. Suma etapelor este egală cu totalul prin construcție.
- #63 și #76 au intrări diferite, deci comparația nu este împerecheată. VERIFIED: abaterea standard a mediei unei extrageri este 0,0885 T (circa 28 T pe probă), iar eroarea standard a diferenței între două medii de câte trei extrageri este 0,072 T.
- VERIFIED: am separat extragerile 4–5 de 1–3 ale aceluiași #76. Diferențele sunt −0,036 T la returul convertorului și +0,006 T la returul sintezei. „Economiile” #63→#76 pe aceleași etape sunt −0,047 și +0,007, deci sunt zgomot. Chien (3,99), returul terminal (97,12), returul extragerii (148,41) și etapele statice sunt rezolvate.
- Toate cele nouă etape ating 889, deci prețurile pe etape sunt condiționate de acea lățime și de acele frontiere. Nu se adună într-un proiect nou. Varianta Q=900 din arhivă avea alt T (323.445).
- T static este 325.796, media încărcată este 325.266,92. Diferența de 529,08 T (0,162%) vine din gărzi. La #76 totalul static este o limită superioară a mediei.
- Repere de scară, nu propuneri: economia cerută la Q=889 este 91,0% din suplimentul de retur (18.949,88 T) și 39,2% din reziduul Chien.

## 3. Praguri de decizie între proiecte noi

1. Două proiecte se compară numai prin Q²·T. Un qubit valorează 2T/Q, între 694 T la Q=889 și 823 T la Q=840.
2. Zone moarte: T ≥ 345.010,81 la orice Q; Q ≥ 866 fără economie față de #76; Q=889 cu T ≥ 308.026,263129.
3. Marja de 500 T din BRIEF nu are părinte într-un proiect nou. Propun citirea T ≤ T*(Q) − 500, adică scor sub 289,529B la Q=889. Ea acoperă o eroare într-una din trei extrageri mediate (470,8 T), dar nu o eroare într-o extragere punctată singură (1.408 T).
4. O condiție de tip „element nenul” netratată (2⁻¹²) produce circa 25 de erori pe extragere și se respinge direct. Condițiile independente de ordin 2⁻²⁴ netratate: cel mult 2 pentru 95% șanse de trei extrageri curate, niciuna pentru 99%. PROJECTED, model cu elemente uniforme.
5. Dacă T static este sub T*(Q), partea de T nu mai cere eșantionare. Dacă pragul este atins doar de media dinamică, cifra rămâne PROJECTED până la măsurare și raportul trebuie să dea abaterea pe probă.
6. Diferențe sub 0,3 T între rulări neîmperecheate nu se interpretează.

## 4. Rubrică pentru rapoartele rundei 1

Fiecare punct primește da sau nu.

1. **Scor întreg.** Există un Q global și un T total cu toate retururile, iar R₀·Q²·T este calculat. Lipsă înseamnă că raportul nu conține un scor.
2. **Q.** Este vârful pe tot circuitul, cu cei 840 de qubiți de intrare și ambele direcții, din alocare cu refolosirea firelor. Un vârf pe etapă sau o dimensiune nu contează.
3. **T.** Registru de porți fără suprapuneri, cu totalul static separat de media dinamică.
4. **Marjă.** T*(Q) − T ≥ 500, cu mențiunea dacă depășește 1.408.
5. **Etichete.** Niciun număr PROJECTED nu este adunat cu unul CERTIFIED sau VERIFIED fără etichetă. Prețurile pe etape ale #76 nu sunt folosite ca piese.
6. **Eșantion.** Sămânță, N, histograma greutăților. Se spune dacă este cohorta 0x76D310. Probele independente se numără ca probe distincte.
7. **Mulțimea excepțională.** Listă completă a condițiilor de tip pivot, numitor sau coeficient principal nenul, cu probabilitatea și tratarea exactă a fiecăreia. Lipsă înseamnă că nu este candidat.
8. **Greutăți mici.** Comportament demonstrat pentru k=0..18 și pentru k<35, nu eșantionat.
9. **Ramuri și semne HMR.** Pentru fiecare ramură clasică: frecvența sub w_k² și numărul de execuții în test. Ramurile neexecutate sunt neacoperite.
10. **Selecție.** Câte variante au fost încercate. Fără alegere ulterioară de semințe sau săruri.

Teste suplimentare recomandate înainte de orice build: o sămânță nouă, nefolosită la proiectare; cel puțin 2.000 de probe pentru fiecare greutate 0..35; intrări construite care ating fiecare condiție din punctul 7. O intrare construită valorează mai mult decât un milion de probe aleatoare.

## 5. Verificare reproductibilă

[zero_error_budget.py](zero_error_budget.py), bibliotecă standard, fără generator aleator, 0,3 s, un fir. Rulare: `python -B zero_error_budget.py`. Ieșirea este în [check_output.txt](check_output.txt). Reproduce R₀, pragurile, prețul erorilor, legea greutăților, tabelul evenimentelor rare și pragul de zgomot al etapelor din RESULTS.json arhivat (doar citire). SHA-256 al scriptului: `ec7bddc5b2572a862212697bffb4c44b9bef97f5ddaededd24d4611b1b7e253a`.

Test falsificabil pentru consiliu: dacă cineva rulează #76 pe o a șasea sare, media T trebuie să cadă în 325.266,87 ± 0,27 (3σ). O abatere mai mare ar infirma estimarea de zgomot de aici.

## 6. Limite

- Am citit articolul prin HTTPS, mărginit, numai pasajele din jurul ecuațiilor 4, 39 și 42 și paragraful despre SHA-256 și sare ([paper_read.txt](paper_read.txt), [paper_read_2.txt](paper_read_2.txt)). Nu am citit tot articolul. Nu am deschis lucrarea originală Clopper–Pearson.
- Din verificator am citit doar liniile 1–28. r=2016 vine din ecuația 39 a articolului și din codul coordonatorului.
- Ratele istorice de eroare (#55, #63) sunt luate din arhivă și din RESULTS.md al #76. Nu am deschis rapoartele #55 și #63.
- Probabilitățile predictive cu a priori uniform (16,7% pe extragere, 37,5% pe trei) sunt ilustrative și depind de a priori.
- Limita „T static ≥ media” este verificată numai pe #76.
