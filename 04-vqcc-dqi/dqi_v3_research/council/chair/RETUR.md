# S2 și S1 · Ce poate fi eliminat pe retur

## S2 · Recodarea prin norma pivotului

**VERIFIED.** La un pas de lungime r, pe drumul de dus, generatorul scrie A=fN+PD și păstrează D. Aici f este cuadratica publică a pasului, N are r coeficienți, D are r+1 și P are doi. Generatorul din arhiva interioară se află în dqi_source/src/controller_work/night_c27/synthesis/fused_crt_synthesis.py. Contabilitatea curentă este în [sites.py](../../source76/sites.py) și corpul operației în [npclose.py](../../source76/stack/code/npclose.py).

La dus cele r+2 evaluări consumă 42(r+2). P este măsurat și masca sa va fi plătită la revenire. La întoarcere avem valorile a=A mod f și d=D mod f și trebuie recuperat capul p=a/d în extensia K de ordin 2²⁴, cu inversa la zero definită ca zero. Celelalte r evaluări costă 42r. Dispariția a două evaluări pe retur economisește 84 T. Pentru restaurarea capului se plătesc însă 99+42+84+15+19+60+15+4=338 T statice. Ultimele patru sunt condiționate.

| Operație | T static |
|---|---:|
| Produs cu conjugatul lui d | 99 |
| Norma în corpul de ordin 4.096 | 42 |
| Cele două înmulțiri cu conjugatul normei | 84 |
| Norma în subcorpul de ordin 64 | 15 |
| Inversarea cu șase biți de lucru | 19 |
| Patru înmulțiri pe sferturi | 60 |
| Refacerea normei pentru semnele HMR | 15 |
| Faza condiționată | 4 |

La 33 de pași apar 33×254=8.382 T statice suplimentare, adică 8.379,930104 T/shot prin reconstituirea condițiilor din arhivă. Capetele impare din 15..31 pot avea măști amânate până după propagarea permutărilor. Simpla recuperare locală a câtului nu probează restituirea acestor semne.

**VERIFIED, obstacol nou pentru recodarea aleasă.** Scriem A=fT+a, D=fB+d, n=d·conj(d), p*=a·conj(d) mod f. Pentru d nenul rezultă p*=np, iar câtul nenormalizat este

    Q* = n T + p* B + p*₁ d₁

Ultimul termen este constantul rezultat din împărțirea produsului celor două resturi liniare la f. Dacă d=0 și a=0, alegerea n=0 ar șterge T, deși T poate fi nenul. Același fenomen se produce și pe traiectorii regulate. Datele de test au avut 74.291 de intrări afectate, 128.753 de tranziții în total. În aceste cazuri algoritmul de control cu inv0 continuă să păstreze câtul. [Martorii](zero_witnesses.json) indică pozițiile și coeficienții.

Corecția locală n⁺=n+[n=0] păstrează informația. [projective.py](projective.py) verifică perechile p*=n⁺p și Q*=n⁺Q în 3.379.200 de pași. Ea nu produce de una singură o recurență reversibilă completă.

**PROJECTED, filtru de cost.** Considerăm un program care materializează o asemenea scară la fiecare pas. Blocul de date T,B are r și r−1 coeficienți. Pentru actualizarea biliniară hT+uB, cu scalari independenți h și polinom liniar u, aplicația din (T,B) în familia de ieșiri pentru toți (h,u) este injectivă. Fixăm pe rând (h,u)=(1,0) și (0,1). Prin aplatizarea tensorului, cel puțin 2r−1 produse de bază sunt necesare în modelul biliniar pe F. Argumentul este valabil și pentru h nenul prin diferența dintre două valori nenule. Prin însumare peste r=2..34 rezultă 1.155 produse. La 42 T pe produs înseamnă 48.510 T, peste cei 36.102 T static ai returului actual chiar înainte de construirea pivotului și de curățare. Aceasta exclude programul separat evaluat. O reprezentare cu scală implicită pe mai mulți pași sau cu produse partajate nu este acoperită.

## S1 · Reprezentarea lui carry

**VERIFIED.** [carry.py](carry.py) a urmărit vechea geometrie #76 pe probele comune. Primele două noduri refac unitatea. La nodurile 3..15 se păstrează inversa pivotului, iar la 16 pivotul. Vezi [r2_early.py](../../source76/r2_early.py), [carry_flip.py](../../source76/stack/fixed_input/runs/20261119T020200Z-return-payments/carry_flip.py), [s1_dual.py](../../source76/s1_dual.py) și [codul nodului 16](../../source76/polarized_gf16_kernels.py).

Pentru nodul a fie zₐ pivotul descendent când scara inițială este unu, după eventuala permutare. Cu c₂=1 avem cₐ=inv(cₐ₋₁ zₐ) până la 15, iar c₁₆=c₁₅ z₁₆. Putem obține 1/zₐ doar din capete și bitul de permutare. Pornim la nod cu (1,P) sau (P,1), P fiind capul evaluat local. Parcurgem capetele mai vechi în sens invers prin (n,d)←(d,κn+Pⱼd). Coordonata d de la final este 1/zₐ. Cele două calcule au coincis la fiecare dintre cele 1.433.600 de tranziții verificate. Recalcularea completă este doar un control algebric.

**VERIFIED, restricție asupra unei implementări liniare.** Pentru surse arbitrare nenule norma K→F are 4.097 de preimagini pe fiecare valoare nenulă. Sunt necesari cel puțin 13 biți pe lângă norma de 12 dacă nu există informație laterală. Am testat și cazul cu informație laterală reală. Pe cele 2.818 rânduri de greutate 35 s-au evaluat coloanele binare ale celor 33 de capete, cele patru valori de la capete de interval, norma, constanta, predicatul părții joase și toate permutările urmărite. Rangul a crescut de la 853 la 877 când s-au adăugat cei 24 de biți din carry. Astfel nicio paritate netrivială a acestora nu este o funcție afină a coloanelor precedente pe acest eșantion. Un set finit de martori este suficient pentru respingerea unei identități afine generale. Rangurile sunt dimensiuni de funcții pe eșantion, nu lățimi cuantice.

Restituirea prin înmulțiri rămâne de studiat. Ar trebui să se folosească produsele deja calculate la trecerea S1–S2. La 875 de qubiți avem doar 35 peste intrarea de 840. Dacă s-ar elibera 12 din cei 865 ocupați, ar rămâne 22 pentru operațiile consumatoare. Menținerea celor 24 de auxiliari actuali ar însemna încă 877 qubiți.

## S1 · Obstrucție pentru o întreagă succesiune de schimbări de coordonate

**VERIFIED, modelul precizat aici.** Problema este dacă putem trece de la un apel aligned166 la următorul printr-o schimbare arbitrară e←e+Fᵢ(n,d), eliminând din canalul acumulat. Păstrăm actualizarea (n,d)←((d+hn)/κ,n). Coeficienții publici nenuli se absorb în coordonatele fiecărui pas. Cerem pentru fiecare pas un increment biliniar binar în (h,n), independent de d, pe domeniul întreg. Funcțiile Fᵢ sunt inițial arbitrare.

La h=0 funcțiile de pe cele două fețe coincid după schimbarea coordonatelor. Pentru n nenul, translația d←d+hn acoperă tot corpul. Diferența Fᵢ(n,d+hn)+Fᵢ(n,d) fiind independentă de d, funcția este afină în d. Pasul adiacent impune același lucru în n pentru d nenul. Alegem o bază afină alcătuită din elemente nenule în fiecare coordonată. Prin interpolare pe grila celor două baze, funcția este biafină în afara originii. Extinderea pe axe este unică în afara originii, iar valoarea izolată din origine se anulează în diferență.

Fie B partea biliniară. Aditivitatea în n a lui B(n,hn) impune B(x,hy)=B(y,hx). Cu x=1 rezultă B(y,h)=J(hy) pentru o aplicație binară liniară J. Toată libertatea rămasă în increment este de forma U(hn)+J(hn²). Cu z=√h, aceasta folosește doar z²n și zn, deoarece ridicarea la pătrat este liniară pe biți.

În coordonatele actuale contribuția neajustată este (αz+β·conj(z))n. La jumătatea A avem α=β=1. La B, β=√κ și α=1+β. Toate valorile β sunt nenule. Cele trei blocuri z²n, zn, conj(z)n sunt independente în cele 72 de coordonate binare. Într-adevăr, o relație scalară se scrie prin împerecherea urmă cu n și ar impune o identitate az²+bz+cz⁴⁰⁹⁶=0 peste întregul K de ordin 2²⁴, imposibilă pentru coeficienți netriviali. Schimbarea de stare nu elimină nicio proiecție binară nenulă a canalului al doilea doar prin primul canal și corecții de acest tip.

[aligned.py](aligned.py) verifică identitatea pe 103.680 de perechi de coloane, la cele 180 de poziții de dus. Returul folosește aceleași aplicații aditive. În corpurile de ordin 4, 8 și 16 s-a rezolvat întregul sistem liniar pe funcțiile arbitrare pentru doi pași adiacenți. Dimensiunile au fost 8, 11 și 14, adică 3d+2 la d biți. Rezultatul nu dovedește o limită de 166 porți. Nu acoperă un program care consumă simultan capete vecine, o promisiune asupra traiectoriilor sau un tensor comun cu fazele de pe retur.
