# InvSqrt · Corecția inclusă în prima împărțire

**Pragul de 58.000 rămâne neatins.** Controlul anterior a obținut 59.791,84. Cel mai bun circuit nou testat are scorul așteptat **95.074,39** pe 43 de qubiți. Am eliminat vechiul bloc de corecție în două perechi și tabelul său de 256 de constante. Prima împărțire a devenit însă mai scumpă.

Modelul care elimină și sumele parțiale pe întreaga lățime în primele șapte decizii a trecut testele aritmetice de dus și retur. Încă nu avem o implementare în porți pentru acesta. Aș testa sinteza comună a transporturilor și a celor trei biți de rest recuperați la retur. Refacerea separată a operanzilor depășește bugetul chiar în condiții optimiste.

## Ce s-a măsurat

| Circuit complet | Prima împărțire cu retur | Restul aritmeticii | Fază | Scor așteptat | Google local |
|---|---:|---:|---:|---:|---:|
| [36 de qubiți](lean/invsqrt.kmb) | 4.416 | 987 | 241,53228 | 203.203,16 | 203.203,12 |
| [43 de qubiți](combined43/invsqrt.kmb) | 982,5 | 987 | 241,53228 | 95.074,39 | 95.074,44 |

Ambele fișiere au fost acceptate de verificatorul Google local nemodificat și de vqk, cu câte un eșantion pentru fiecare dintre cele 3.133.452 de intrări. Am folosit sarea implicită. Nu am rulat regimul de 64 de eșantioane per intrare și nu am trimis un circuit la concurs. Prețurile așteptate provin din instrucțiunile KMX emise, inclusiv operațiile condiționate de măsurători. Reprezentările KMX și KMB au fost comparate și recodificate cu Kickmix. [Scoruri și hashuri](results.json) · [Verificarea formatelor](roundtrip.json)

Pe 36 de qubiți trebuie să îndeplinim strict condiția

    costul primei împărțiri < 58.000 / 36 − 987 − 241,53227927 = 382,57883184.

Pe 43 de qubiți limita scade la 120,30493. În această versiune, primele șapte decizii costă 542 de produse, schimbarea și restaurarea divizorului 232, iar ultimele 11 decizii 208,5. [Contabilitatea pe etape](combined43/cost.json) include sensul direct și returul.

## Schimbarea matematică

Folosim intrarea normalizată n, q = ⌊√n/8⌋, d = 2q + 1 și centrul c = 4d. Pentru cele trei excepții mici rămâne activă normalizarea din circuitul de control. Alegem coordonata

    s = c − c²/√n
    1/√n = (1 − s/c)/c
    n − c² = 2cs + 3s² + 4s³/c + 5s⁴/c² + …

Avantajul este că rezultatul căutat e liniar în s. În studiul anterior cu praguri exacte, evaluarea funcției raționale la fiecare decizie era prea scumpă. Aici aproximăm variația pragului între două decizii. Pentru un pas w cu semnul σ, partea pătratică se actualizează cu 6σsw + 3w². Calculul folosește deplasări ale prefixului deja decis.

În [design.py](design.py) stocăm s în unități de 2⁻¹⁵, iar restul în unități de 2⁻⁶. Pentru j = 5, …, −1 facem șapte actualizări neliniare cu pași de 2^(j−3) în coordonata reală. La j = 0 introducem o singură aproximație cubică, în funcție de amplitudine și de doi biți ai divizorului. Apoi fixăm panta. Dacă Z este prefixul de șapte decizii pozitive, atunci

    ℓ = 2Z − 127
    d* = 16d + ⌊(3ℓ + 2)/4⌋ = ⌊(64q + 3Z − 158)/2⌋.

Ultimii 11 pași folosesc doar d* și deplasările sale rotunjite. Pe întregul domeniu, 31 ≤ Z ≤ 95 și 4.063 ≤ d* ≤ 8.223. Scara în biți și regulile de rotunjire sunt importante. Parametrii și cele 33 de unghiuri fine sunt în [chosen.json](chosen.json).

Din câtul P al celei de-a doua împărțiri obținem U = 2P + 1, cu o mască XOR de 1 pentru k = 8 și de 3 pentru k = 9. Controlul de scală se recuperează din ultimul cât Y, restul r și câteva cifre ale lui q. Indexarea pornește de la zero.

    U₀ = r₀ ⊕ Y₇ ⊕ Y₆ ⊕ q₅ ⊕ q₁ ⊕ ((Y₆ ⊕ Y₅) AND (q₀ ⊕ q₁)).

[Controlul numeric](numeric.json) a găsit zero erori de fază, de interval, de depășire și de recuperare a scalei. Marja minimă este 25.992.321 de unități de 2⁻⁶⁴ rotații. [Implementarea](close.py) reduce codarea scalei de la 20 la 4 produse și ieșirea de la 153,5 la 127,5 față de prototipul anterior în două perechi. Economia locală de 42 de produse nu se transferă automat la controlul de 59.791,84.

## Cum dispar sumele intermediare

[columns.py](columns.py) scrie direct grupuri de biți din noul rest. În fiecare grup citește cifrele corespunzătoare ale restului vechi, termenului liniar, celor două deplasări ale prefixului și termenului cubic. Grupul emite cifrele finale și un transport între 0 și 4. Nu se păstrează un cuvânt separat pentru suma dintre termenul liniar și prima deplasare. Acesta este un model întreg al tranziției. Prețul unei celule reversibile care produce aceleași cifre rămâne de stabilit.

Am ales [împărțirea pe grupuri](adaptive.json) prin programare dinamică folosind creșterea rangului drept criteriu local. Pentru grupuri de maximum șase biți, în ordine de la coloana cea mai puțin semnificativă activă, rezultă

    6+6    1+6+6    2+6+6    3+6+6    2+6+6+2    5+6+6    1+6+6+3.

[reverse_groups.py](reverse_groups.py) inversează această transformare primind doar D și d. Deplasarea finală în unități întregi e impară, deci D codifică și semnul ultimului rest. Istoricul celor 18 decizii se recuperează prin

    H = (2¹⁸ − 1 − D − (1 − (D mod 2)))/2.

Dacă y = (x + t) mod 2ᵇ pentru o cifră de b biți, atunci (2ᵇ−1−y) + t are aceleași transporturi ca x + t, iar rezultatul redus este 2ᵇ−1−x. Inversa poate folosi aceeași logică cu cifre complementate. [Testul de retur](return_domain.json) a comparat toate cele 19 stări și cele 15 transporturi pe fiecare intrare. Nicio diferență. Testul verifică funcția întreagă. Curățarea cuantică și semnele HMR ale acestei variante grupate nu au fost sintetizate.

## Recuperarea directă a restului

La retur lipsesc trei biți ai restului final. Ultimul bit este 1 XOR bitul 10 din d*, iar semnul este bitul zero al lui D. Fie I₀ = d* și Iᵢ = ⌊(d* + 2^(i−1))/2ⁱ⌋ pentru i între 1 și 10. Avem Iᵢ = ⌊d*/2^(i−1)⌋ − ⌊d*/2ⁱ⌋ și, deci, Σ Iᵢ = 2d* − ⌊d*/1024⌋. În plus, variațiile pătratice se anulează între pași, rămânând (3ℓ² + 1)/4.

Dacă w = Z − 64, h este jumătatea corecției cubice semnate și bᵢ sunt cele 11 decizii pozitive din coada lui H, atunci biții 1–3 ai restului sunt

    [ d* − 1 − ⌊d*/2048⌋ − 3w(w+1)/2 − h − Σ bᵢ Iᵢ ] mod 8.

[recovery.py](recovery.py) exprimă cele trei ieșiri prin șapte funcții booleene comune. Pentru verificare le evaluează prin numărări de biți. Nu presupune că aceste numărări sunt gratuite într-un circuit. Formula a reprodus restul final pe toate cele 3.133.452 de intrări. [Rezultat](recovery.json)

## Ce exclude bugetul

Considerăm 36 de qubiți, același preț al fazei, celelalte etape la 987 de produse și registre auxiliare curate la capetele primei împărțiri. La un istoric fix al măsurătorilor, o poartă CCX sau CSWAP poate crea cel mult o direcție liniară nouă peste GF(2). Un eșantion de 65.536 de rânduri, cu 64.827 de intrări distincte, este suficient pentru aceste limite inferioare. Adăugarea altor rânduri nu poate scădea rangul.

Pentru cele șapte grupări de mai sus, registrul de intrare și cel de ieșire au rangurile 27 și 31. Reuniunea lor cu resturile, panta și transporturile cerute are rangul 216. Dacă aceleași coloane apar la dus și la întors, sunt necesare cel puțin 189 + 185 = 374 de produse. [Certificatul de bază](certificate.json) · [Limite pentru transporturi](codes_with_slope.json)

| Cerință suplimentară la retur | Limită inferioară, ambele sensuri | Concluzie pentru pragul de 382,57883 |
|---|---:|---|
| Refacerea serială a resturilor joase înainte de inversarea cozii | 413 | Depășește pragul |
| Expunerea celor șapte funcții și a celor 14 operanzi pe trei biți | 401 | Depășește pragul |
| Expunerea numai a celor șapte funcții suplimentare din formulă | 378 | Rămân mai puțin de 4,58 produse peste această limită |

Pentru prima linie, refacerea serială atinge rangul 76. La trecerea spre inversa propriu-zisă, cel mult 37 de direcții pot fi disponibile simultan pe 36 de fire și constanta. Rezultă (216−27) + (76−31) + (216−37) = 413. Pentru celelalte două linii, rangul necesar la retur devine 243 sau 220. [Verificarea operanzilor](operand_bound.json)

**378 este o limită inferioară.** Nu avem o construcție de 378 de produse. Limitele depind de ce funcții sunt materializate, de interfața curată și de etapele păstrate. Ele nu exclud o reprezentare care combină transportul cu biți ai datelor, schimbă traseul invers sau reduce costul celorlalte etape.

## Reproducere

Într-o copie extrasă a arhivei, intrați în directorul `direct`. Folosiți Python cu NumPy și SciPy, cu un fir pentru OpenBLAS, MKL, OpenMP și NumExpr. Primele două generatoare rescriu fișierele circuitelor din acea copie. Nu este necesar fișierul candidate.json din cercetarea pe perechi. [support.py](support.py) conține doar funcțiile comune ale compilatorului.

```text
python -B lean.py
python -B combined.py 43
python -B receipts.py
```

Pentru a reface separat verificarea numerică, calculele de rang și testele de retur, folosiți următoarea secvență.

```text
python -B certificate.py
python -B columns.py
python -B codes.py
python -B schedule.py
python -B reverse_groups.py
python -B recovery.py
python -B operand_bound.py
python -B receipts.py
```

Verificatoarele externe rămân cele instalate în proiect. O execuție locală echivalentă pe circuitul de 43 de qubiți folosește comenzile de mai jos, cu calea către instrumentele instalate.

```text
vqk verify invsqrt combined43/invsqrt.kmb --threads 1 --shots-per-x 1
python -B verify_submission_invsqrt.py combined43/invsqrt.kmb --batch-size 6132 --max-workers 1 --shots-per-x 1
```

