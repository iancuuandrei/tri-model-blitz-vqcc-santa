Inverse square root for VQCC at n_p=10
======================================

From a fresh extraction on 64-bit Windows, run

    python -I -B -u generate.py

The tested environment uses CPython 3.13.7, the packages pinned in
requirements.txt, and MinGW g++ on PATH. It needs no network, model, input
table, public circuit or sibling checkout. The C++ file is a numerical helper
compiled locally. The Python entrypoint creates tmp, analysis and output under
this directory. Use a fresh extraction for each independent reproduction.

The generator derives the reachable sign relations from an integer interval
envelope, uses CaDiCaL and Glucose via PySAT for small multiplication networks,
factors partial Boolean functions into quadratic pieces, generates carry
schedules and scale decoders, and solves the full-domain angle LP. Computed
files under analysis and tmp are local products of this run. build.py emits
both KMX and KMB using a 36-wire allocator. The binary writer serializes the
text emitted in this same build. No competitor stream is read by the process.

The arithmetic uses the normalized value x*4^k, a seven-bit variable root,
an odd divisor, two non-restoring divisions and a signed correction. The
correction sums signed-digit pairs through i+j=13, a four-bit midpoint cube
and a -4 offset, forcing the bottom bit to the old upper limb parity. The
main non-restoring division uses three differential decisions and a final
four-product decision. Two pairs of residue classes share the low-bit
selection network. Neighboring high phase controls share an intermediate
product. Scale bits measured at the endpoint are settled during the inverse.

output/invsqrt.kmb is the circuit. output/build.json records directional
costs and all accepted affine simplifications. proof.py checks the full
input domain and independently parses the emitted text. It treats each
measurement as a new variable. It exhausts the external controls of each
conditional interval and proves data rejoin and zero remaining coefficients
for all local outcomes. It then checks all rotation controls and phases
against exact integer inverse square root targets. No finite collection of
sampled salts serves as a substitute for this proof.

The independent fast screen uses an external vqk installation

    vqk verify invsqrt output/invsqrt.kmb --threads 2 --shots-per-x 1

Google's verifier and its runtime are external. No prize eligibility or
official score is asserted by this source release.

