<!-- SPDX-License-Identifier: Apache-2.0 -->
# R29 · Salturi triple și completare fără factori multipli

**VERIFIED.** Pentru coloana de la cele 35 de cifre naturale R13 până la perechea conjugată R28, proba de fază și returul complet, am măsurat **79.598 T la 880 Q**. Intrarea are 840 de fire. La probă rămân 852 de fire și 972 de semne HMR. Programul acceptă blocuri de lungime 1 și 3, inclusiv blocuri consecutive. Nu primește marcaje.

| Parte | Dus T | Retur T |
|---|---:|---:|
| Recodare și restaurare | 1.717 | 3.574 |
| Ferestre și semnături | 35 | 1.820 |
| Oprire | 118 | 118 |
| Test la q | 759 | 759 |
| Copia controlată a cifrei | 792 | 792 |
| Selecția restului | 1.560 | 1.560 |
| Interpolare | 24.990 | 24.990 |
| Produs sau împărțire în extensie | 3.366 | 12.648 |
| **Total** | **33.337** | **46.261** |

Față de [jump_replay](../../free_width_arch_28/receipts/jump_replay.json) costul coloanei scade cu **31.782 T**. Acolo ieșirea încă avea factorul $X^h$. Față de [coloana simplă](../../free_width_arch_28/receipts/conjugate.json) salturile și comenzile adaugă **10.918 T**.

## Produsul cu o singură cifră controlată

Pentru $q=X^2+X+2048$ intercalăm blocul $(0,a,b)$ în $(a,0,b)$, apoi citim din dreapta. La un ceas activ scriem $(qG+dF/q^z,F)$, unde $z=[F\bmod q=0]$. Dacă $d=0$ termenul cu $F$ este zero chiar la separator. Cele trei ceasuri dau succesiv

$$
(U,F),\quad(qF,U),\quad((a+qb)F+q^2G,qF),\qquad U=bF+qG.
$$

Fie $r=\deg_{\max}F$. În cele $r$ puncte distincte folosite pentru cât formăm o singură dată $M=zd$ (24 CCX). La fiecare $x$ produsul are factorii

$$
F(x),\qquad d(x)+(1+1/q(x))M(x).
$$

Al doilea factor provine din parități pe registre disjuncte de $F$ și de țintă. Valorile se interpolează cu ponderile $1/q(x)$ după corecția liniară a restului. Câtul are grad sub $r$. Semnele lui $M$ se plătesc imediat prin CZ pe $z,d$. Pentru rest scriem $F=F_0+qF_1+\cdots$, apoi aplicăm $F_0\gets F_0+zF_1$ înainte și după produsul de 99 T sau împărțirea de 372 T. Pe o cifră nenulă acest pivot e unitate. Pe separator și la oprire restul nul permite $0^{-1}=0$. La $r=0$ ajunge cablajul, la $r=1$ nu există deplasare și la $r=2$ al doilea coeficient are doar 12 biți.

## Marcajele și lățimea

Cu $p_{-2}=p_{-1}=0$ calculăm
$p_i=[t_i=0]\land\neg(p_{i-2}\land\neg p_{i-1})$ pe banda naturală. Prin inducție, $p_i$ marchează primul loc al fiecărui salt și toate locurile inactive. Astfel $I_i=p_i p_{i+1}$ este testul de inactivitate, cu $I_{34}=p_{34}$. În sens invers, pentru $i\le32$ recuperăm $p_i$ ca $I_i\oplus([u_{i+1}=0]\land\neg I_{i+1}\land\neg p_{i-1})$ din banda intercalată $u$. Ultimele două poziții nu pot începe un salt.

Pentru $B=0,6,\ldots,30$ folosim $c_B=\min(7,\max(0,h-B))$, acumulat prin diferențe XOR din $I_i$. Dacă $c_B=7$, poziția $34-B-6$ este inactivă și poate păstra $c_{B+6}$. În rest $c_{B+6}=0$. La fiecare frontieră desfacem schimbul și măsurăm vechea fereastră. Bugetul maxim în produs este $840+12+3+1+24=880$ Q. La oprire scoatem $H_r$ și adăugăm $H_{r+1}$ cu coeficienții pătrați, ca în R28. La final extragem radicalul pe toate cele 71 de cuvinte.

La retur, după $B$ ceasuri, semnăturile pe **ambele** rânduri dau $W=\min(h,B)$. Testăm $X$ și un factor pătratic din fiecare strat relevant. Toate sunt prime cu $q$. La separator coeficientul cifrei este zero, iar la un salt se poate inversa actualizarea în localizarea în care $q$ este unitate. Prin urmare niciun factor testat nu devine accidental comun. Pentru $B=35$ recuperăm $c_{30}=\max(0,W-30)$. La celelalte frontiere $c_{B-6}=\max(0,W-B+6)+[c_B>0]$. Semnele lui $W$ se plătesc prin diferențele XOR ale biților de ordin, cu Z și CZ pe marcaje.

La întoarcere putem măsura și $z_i$ în loc să refacem testul de 24 biți. Pentru $0\le i\le32$,
$z_i=p_i\oplus[t_{i+1}=0]\oplus p_{i+1}$.
XOR-ul ultimilor doi termeni detectează exact separatorul cu $b=0$. În timpul ștergerii lui $p_{i+1}$, testul central este chiar penultimul nod AND. Folosim trei Z condiționate de rezultat înainte de a elibera acel nod.

## Verificări și limite

Am verificat **106.348 de intrări** într-o singură simulare pe planuri de biți. Cele 102.400 de probe ponderate nu au salturi. Dintre cele trei exemple suplimentare R28, două au salturi la indicii 20 și 5 de la zero pentru rândurile 652286 și 819153. Rândul 932885 testează doar coloana. Amprentele pentru banda ponderată și perechea completată coincid cu R28. Cele 3.943 de benzi sintetice acoperă toate lungimile de umplere și toate cele 33 de poziții ale unui salt.

Pentru $A=10+6X$, benzile valide $(1,A)$ și $(1,0,A,0)$ au aceeași intercalare, dar $h=33$ și $h=31$ dau $c_{30}=3$ și $1$. Ieșirile diferă și ambele intrări sunt restaurate. Cele **1.405.069.776** de perechi semn–intrare nu au avut erori. Un test negativ a depistat o corecție CZ omisă. Vârful RSS a fost de 123.891.712 octeți.

**PROJECTED.** Nu am integrat extragerea celor 31 de cifre, salturile de cel puțin cinci, conversia cu pivoți singulari sau scanarea. Nu raportez scor ori economie globală.

[Reproducere](check.py) cu prefixul CPU impus și `python -I -B ..\guard.py check.py`, conform [BRIEF](../BRIEF.md). [Recipisă](receipt.json) și [predare](handoff.json). Apache-2.0. Primitivele de corp, oracolul pe blocuri, tensorii, simulatorul HMR, împărțirea și interpolarea provin din [R28 max_jumps](../../free_width_arch_28/max_jumps/check.py), SHA-256 `9747842b007cdd0211e694dec92cdb012fc4248850a4b205766fe177ec015a49`, cu relațiile [R13](../../free_width_arch_13/chair/TAPE.md). Familia este [R24](../../free_width_arch_24/neon_compat/check.py), cu [oprirea R28](../../free_width_arch_28/chair/idle28.py) și [conjugarea R28](../../free_width_arch_28/chair/conjugate.py).

