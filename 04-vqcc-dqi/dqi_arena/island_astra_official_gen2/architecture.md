# How the decoder works

The generator has three stages. It synthesizes the field operations in the working basis, computes a locator while releasing syndrome qubits, then evaluates the required phase and reverses the arithmetic. It does not import circuit fragments, read verification shots or inspect a verifier seed.

## Field arithmetic

The polynomial basis at the boundary uses the modulus $x^{12}+x^6+x^4+x+1$ and primitive element 2. Inside the circuit each symbol is $a+bu+(c+du)z$ with coordinates in $\mathbb F_8$, $u^2+u=1$ and $z^2+z=u$. Both basis changes consist of CNOTs and wire permutations.

The full product uses CRT interpolation over $\mathbb F_4$. Two degree-five inputs have a product of degree at most ten. The four finite points, infinity and three irreducible quadratic residues supply eleven coordinates. Each simple point uses three binary products and each quadratic uses nine, giving $5(3)+3(9)=42$ Toffolis. The generator constructs the residue matrices and checks all 144 pairs of binary basis vectors. Bilinearity extends that check to every pair of field inputs.

The inverse uses two quadratic norms and a three-bit reciprocal. With zero mapped to zero the cost is $15+6+3+12+30=66$ Toffolis. An X-basis measurement followed by conditional Z and CZ operations removes each bilinear temporary. The short-inverse schedule copies the result out and releases the tower before use. It recomputes the tower for the final sign repair when workspace is tight.

## Locator recurrence

Write $a_i=\alpha^i$, $h_k=\sum_i e_i a_i^{k+1}$ and define the linear functional $\mu(x^k)=h_k$. The active polynomial $U$ is orthogonal to the first $j$ monomials. Its predecessor is $V$. Start with $U=1,V=0$.

For an ordinary step set $d=\mu(x^jU)$, $f=\mu(x^{j+1}U)$, $t=d^{-1}$ and $s=t^2 f$. These give the top two coefficients of $V+(px+q)U$. If $a,b$ are the leading coefficients of $U$, use $p=t/a$ and $q=(s+pb)/a$. A zero pivot keeps the active polynomial and pads both rows. An isolated missing pivot uses a quadratic quotient on the next step. Transposed polynomial multiplication evaluates the neighboring moments together.

Each step measures the oldest live syndrome word in the X basis. Its outcome is independent of the word. The reverse sweep reconstructs the word before applying the delayed sign correction. It uses the first nonzero among three low coefficients of $U$, with two candidates at the final two degrees. For the last four degrees the reverse filter runs before reconstruction. Replaying a moment at the top degree avoids retaining another word across that filter.

### Two initial zero moments

Suppose $h_0=h_1=0$ and $h_2\ne0$. At degree two the active row is still 1 and the predecessor is zero. Set $t=1/h_2$ and $s=t^2 h_3$. The cubic update is

$$
U_3(x)=t x^3+s x^2+(t^2 h_4+s^2 h_2)x+(t^2 h_5+s^2 h_3).
$$

Substitution gives $\mu(U_3)=\mu(xU_3)=\mu(x^2U_3)=0$. The linear coefficient already exists in the auxiliary register. The circuit computes the constant with two products and uses both terms only when the two upper words vanish. Forward and reverse together cost 262 Toffolis for this branch. This rule addresses the initial gap. An interior jump of degree three can still fail.

## Shifted evaluator

At the end of the forward sweep $U$ vanishes at the support. The high half of the syndromes is still available. Let $t=35$ for this section and form

$$
W(x)=\sum_{k=0}^{t-1}h_{2t-1-k}x^k,\qquad Y(x)=U(x)W(x)\bmod x^t.
$$

At any nonzero root $a$, set $L(x)=U(x)/(x+a)$. Its coefficient of $x^k$ is $\sum_{i=0}^k U_i a^{i-k-1}$. Hence

$$
a^{-t}Y(a)=\mu(x^t L)=a^{t+1}e_a U'(a).
$$

The desired value is $a^{-2t}Y(a)/(aU'(a))$. The denominator is exactly the odd-power part of $U$ because the field has characteristic two. The known scale $a^{-2t}$ costs only Clifford operations. The evaluator occupies the existing reversed syndrome words. A recursive triangular multiply updates the high block first, adds the cross terms, then updates the low block. Its diagonal $U(0)$ is nonzero for a valid locator. The reverse pass visits the blocks in opposite order. The pair costs 15,420 Toffolis.

The search processes 455 multiplicative cosets of nine points with an in-place transform. At each position the equality test costs 11 Toffolis. Masking the reciprocal at the three-bit level costs three more, giving $11+66+3=80$ per position. A final bilinear pairing with the classical measurement mask uses conditional CZ gates. The 33-ancilla streamed variant emits one term at a time. The default retains the 12-bit result, using 44 local ancillas and fewer instructions. The highest qubit count occurs outside this phase.

## Limits of this layout

The live data immediately before phase evaluation consists of 36 locator words, 35 predecessor words and 35 high syndrome words. That is 1,272 qubits before any arithmetic temporaries. Reaching 1,180 qubits requires replacing or compressing at least one of these rows. The reported counts include all scratch and all 840 input qubits.

A separate polynomial interpolation route would replace the pointwise divisions by solving a polynomial identity. Write $U(x)=P(x^2)+xQ(x^2)$. A solution of $P(x^2)K+xQ(x^2)L=Y$ gives $K+L=Y/(xU')$ on the roots. This needs a reversible polynomial solver, including singular leading coefficients at lower weights. The submitted circuit uses the measured shifted evaluator. No resource savings from the interpolation idea enter its score.
