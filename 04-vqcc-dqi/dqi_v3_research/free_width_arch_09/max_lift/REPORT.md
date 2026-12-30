<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · un salt fără schimbarea rândurilor la gradul 25

**VERIFIED.** La 23→25→27, păstrarea convenției între ferestre economisește **256 T dus-întors** față de martorul cu schimb la fiecare limită. Ambele circuite pornesc și termină pe aceiași 852 de pini de date, cu vârf Q=889. Costurile includ selecția, inversele din corp, semnele HMR și revenirea finală la ordinea canonică.

## Convenția

Scriu A,B în ordine crescătoare în z. Pe firele vechi A,B rămân două bănci x,y. Cele patru poziții E devin e,f,w,t. După două grade atinse, D=(w,t,x) și cofactorul fizic este (e,f,y).

Pentru E₀=0 și E₁≠0, fie (u,v,r)=1/(E₁+E₂z+E₃z²) modulo z³ și H=(u+vz+rz²)/A modulo z³. Recurența canonică dă D=(u,v,r,K), Q=(0,A), unde Kᵢ=Bᵢ+H₀Aᵢ₊₃+H₁Aᵢ₊₂+H₂Aᵢ₊₁. Un coeficient absent este zero.

1. Prima interpolare folosește H₂+1 la salt. Pune y=K+A[1:] și f=r+A₀. Pentru un pas unitar același produs folosește (0,F₀,F₁), cu F=1/(AE) modulo z².
2. A doua interpolare adaugă 1 coeficientului constant când pasul unitar secund e oprit. La salt rezultă x=A+(f,y)=(r,K). Astfel D este deja pe loc. Rămâne Q̃₀=Q₀, Q̃[1:]=Q[1:]+D[2:] la salt. După doi pași unitari Q̃=Q.
3. La intrarea în fereastra următoare, χ=[B̃₀=0] selectează adunarea lui A[2:] în B̃[1:]. Înglobez χ în coeficientul constant pentru coadă. Calculez B₀ separat, ultimul la dus și primul la întors. Indicatorul dispare înainte ca valoarea lui să fie pierdută. Punctul zero al interpolării reconstruiește și un cuvânt de cap.

Pe portul intermediar, nenulitatea perechii (w,e) codifică (1,1) doi pași unitari, (1,0) salt, (0,1) un pas și (0,0) oprire. La un singur pas, (e,f,y) este noul prim rând, x+(f,y) cel vechi, iar reziduul rămas este (0,t). La oprire completă se recuperează A=x+(f,y), B=y și E=(0,0,f,t). Aceste două ieșiri scurte sunt testate separat. Pentru inversă se inițializează un simulator nou din ieșirea fizică și 37 de zerouri.

## Factura pe porți

| Circuit | 23→25 | 25→27 | Pe sens |
|---|---:|---:|---:|
| Schimb la ambele limite | 4210 | 4402 | 8612 |
| Convenție până la 27 | 3934 | 4550 | 8484 |

În fiecare sens se elimină 12×24=288 T, se adaugă 12 T în cap și 148 T pentru citirea convenției. Acești 148 T provin din două produse în plus pentru separarea lui B₀, un produs pentru refacerea cuvântului de lucru și două teste de zero. Masca celei de-a doua etape se schimbă în 23 T. Pachetul inv₀(e) rămâne același. La oprirea după un singur pas, două schimburi condiționate de câte un cuvânt parchează t cât timp se formează coeficientul secund.

Pe lanțul complet testat, 110.233 intrări au aceleași amprente externe. Dintre ele, 101.827 sunt ponderate, 14 istorice, 202 dirijate și 8.190 sintetice. În lotul ponderat apar 23 de salturi la 23 și 15 la 25. Dintre primele 23, unul este urmat de un singur pas și 22 de doi pași unitari. Testul sintetic include 4.095 de salturi consecutive cu f=0 pe portul intermediar, câte unul pentru fiecare A₀ nenul. Am mai testat 4.623 de opriri înainte de 25, în afara comparației dintre porturile finale.

În varianta cu convenție păstrată, lanțul are 1.112 măsurări la dus și 1.136 la întors, cu 32 în plus pe sens față de martor. Împreună cu ferestrele scurte s-au verificat 252.852.100 perechi semn–intrare pentru varianta nouă și 245.797.188 pentru martor. Zero erori de valoare, fază ori auxiliare. Calculul pe cuvinte folosește recurența canonică și verifică echivalența cu jump2 după scalarea reciprocă.

**PROJECTED.** Pentru aceeași construcție, o îmbinare la m+2 economisește 12m−148 T pe sens, pozitiv de la m=13. Comparația se limitează la două circuite noi. Martorul include saltul. Tariful anterior 84m+1192 acoperea doar interiorul perechii ordinare cu alte porturi.

**Limită.** Prima tăietură trebuie să fie atinsă. Proiecția E pentru 25 se află deja pe fire disjuncte în probă. Alegerea lungimii testului pentru traseele oprite la 23 sau 24 aparține bancului de probe. Rămân de construit rutarea coerentă a acestor ieșiri, proiecția și conversia B/R, salturile mai lungi și conectarea decodorului. Fără scor global, build=false și net_saving=null.

Reproducere în acest director cu `python -I -B ..\guard.py check.py`.

