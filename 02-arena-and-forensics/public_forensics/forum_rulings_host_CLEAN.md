## TOPIC 768065:  (by , )

  - **Deepak Ezhumalai** (2026-12-17T11:29:23.063000): Thanks for the clarification on generators. Two follow-up questions on public Apache-2.0 kits, which several public generator lineages share:

Kernels decoded from a public compiled circuit. Suppose a public Apache-2.0 generator contains bilinear multiplication kernels (lists of (u, v, w) terms for GF(2^24) products). The kit's authors decoded these from another author's compiled public circuit (also Apache-2.0, credited), and the kit includes code that verifies each kernel exhaustively on basis pairs. The search that originally found them is not public. Does a generator using these kernels count as "re-implementing a published idea" (allowed), or as a table without its search code (not allowed)?

Stored intermediate results inside a public generator kit. Some public Apache-2.0 generators ship small saved search outputs alongside their source, e.g. a routing network or a gate program in JSON, together with the code that consumes them, but not the code that originally searched for them. If we build on such a kit, is that acceptable as part of a "public permissively licensed generator with attribution", or must we be able to regenerate every such file ourselves?

In both cases the final circuit is produced entirely by code, all upstream licences and credits are kept, and no compiled .kmb/.kmx is used as an input.

Thank you!

  - **Yehuda Rubin** (2026-12-16T16:37:53.040000): Hi, thanks for clarifying the generator requirements!

I'd like to clarify two specific cases regarding eligibility for the $50,000 overall first-place prize, assuming compatible licenses, full attribution, and deterministic circuit generation from source.

A public DQI generator uses mathematical finite-field multiplication formulas originally inferred from an earlier public circuit. If we independently verify these formulas mathematically and generate every gate from source, is this eligible?
A public chemistry optimization includes saved numerical parameters, optimization code, rounding code and search logs, but some original GPU scheduling scripts, seeds and intermediate checkpoints are missing. Is deterministic reconstruction from these parameters sufficient, or is a completely new optimization run required?
In both cases, no external precompiled circuits are used as inputs.

We want to ensure full compliance with the cash prize requirements before investing further development time.

Thank you!

  - **factzoo ** (2026-12-16T09:59:49.850000): Follow-up question: one public Apache-2.0 generator we are evaluating describes part of its pipeline as 'recovered native KMX assembly'. If a generator includes recovered native KMX assembly rather than generating those instructions from its own code, is that eligible for prizes under the allowed-generators rule, assuming LICENSE/NOTICE/attribution are preserved? Or must every instruction be produced by the generator code itself?

  - **Zanthous** (2026-12-23T00:51:32.710000): We have now entered an era where restricted access models are much more common and give a significant advantage. I think there should be a clarification around reasonableness and these models. For example, gaining access to gpt-ada and using it.

  - **Jram2030** (2026-12-22T16:07:31.823000): +1 to Shivam's and Deepak's questions above, same situation here. Our code builds every .kmb and our own fit makes submission.npz, but the fit starts from a credited public Apache-2.0 table whose fitting code was never released. Would be great to know either way.

  - **Shivam Rajdev** (2026-12-17T06:04:28.640000): Thanks for the clear ruling on fitted tables. One follow-up: if our artifact ships the code that refines a chemistry table, but that refinement starts from an earlier table that was published as data under Apache-2.0, without the code that made the earlier table, does the artifact qualify? Or does the code behind the starting table have to be included too?

  - **cornel05** (2026-12-15T15:30:47.740000): One additional clarification concerning the same reproducibility requirement:

Does the answer also apply to fixed instruction-rewrite tables, optimization schedules, and embedded patch data used by a publicly licensed circuit generator?

If the generator deterministically reconstructs the exact submitted circuit using these appropriately licensed, version-pinned inputs, must the original programs that discovered or generated these inputs also be released?

Is there a distinction between numerical fit parameters and instruction-level optimization artifacts for cash prize eligibility?

  - **cornel05** (2026-12-15T14:50:08.993000): Thank you for the December 15 clarification. We have a specific follow-up regarding reproducibility for cash prize eligibility.

Suppose a publicly licensed circuit generator uses fixed, version-pinned numerical parameters produced by an earlier fitting or census process.

The circuit generator source is available, and the submitted circuits can be reproduced exactly without consuming any externally compiled circuits. However, the original fitting and census programs are not publicly available.

Assuming the parameter artifacts themselves are appropriately licensed and their hashes, provenance, and usage are documented:

Are these fixed parameter artifacts acceptable inputs for a cash-prize-eligible circuit generator?
Or must the original fitting and census programs also be provided as reproducible source code?
If those programs are unavailable, would an independently implemented equivalent parameter-generation procedure satisfy the requirement?

We would appreciate clarification on the distinction between reproducible circuit generation and reproducible generation of its numerical inputs.

  - **Jan Steindl-Starlinger** (2026-12-15T09:46:34.133000): Thanks for this consolidated clarification. We are building our final artifact now and want to get four edge cases right before we spend weeks on it:

Re-implementing a public circuit's design. Some Apache-2.0 public circuits have no released generator. If we study such a circuit and write our own generator that emits the same construction from rules (loops and formulas, no circuit lines read or embedded), with attribution, does that count as an own generator / re-implementation of a publicly described idea? Or does the idea need a written public description?
Numbers taken from public outputs. May the artifact ship, as input data, numbers taken from a public Apache-2.0 release, for example the factorization and angle words in a public submission.npz, or a lookup table read out of a public compiled circuit, if our generator emits every circuit from that data? Or must we also include the search/fit code that originally produced those numbers? If that code was never published, is the data excluded?
Pre-compiled pieces inside a public generator. If a public Apache-2.0 generator release contains some pre-compiled .kmx pieces that its build only converts (for example to .kmb), is a submission rebuilt with that release eligible?
Edit-list generators. Is a generator that starts from its own (or the official reference) circuit and applies a released list of text edits or scripted rewrites eligible, or does that count as "embedding raw circuit text"?

Thanks!

## TOPIC 768323:  (by , )

  - **URAD** (2026-12-15T18:15:04.440000): I like this post^^ lol

  - **デワンシュ** (2026-12-15T18:29:48.903000): Yeah, same!

## TOPIC 755495:  (by , )