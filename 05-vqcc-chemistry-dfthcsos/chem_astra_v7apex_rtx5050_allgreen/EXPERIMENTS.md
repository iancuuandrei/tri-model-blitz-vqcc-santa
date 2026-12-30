# Measured branches

Use the setup from REPRODUCE.md. These commands extend the winning branch. Run each GPU block with CUDA_VISIBLE_DEVICES set to 0 and each CPU block with the variable empty. All non-build commands below are Python arguments for the same interpreter with -B -u. On a fresh replay retain the new results in a separate directory. Some search paths are conditional on the preceding pass and exact optimizer trajectory.

## Extra GPU stages

~~~text
serial.py D/lock/probe/protected/2 D/focus/focus/lock
serial.py B/continuous B/probe/protected B/lock/probe/protected/2 B/focus/focus/lock
serial.py A/continuous A/probe/protected/refined A/lock/probe/protected/2 A/focus/focus/lock
~~~

## CPU bases and grid preparation

~~~text
coldcheck.py D phase3
coldcheck.py D phase5
endgame.py D --stage lock --suffix _protected
endgame.py D --stage lockR --suffix _shl
prepare83.py Ds t6/10/24/15/690/1/8/2/25 s24/1/24/6/690/0/6/1/0 s22/1/22/6/690/0/6/1/0 q18/12/18/12/690/1/1/1/0 t8/10/22/15/690/1/5/1/12 t10/11/20/15/690/2/4/1/0 t12/12/18/15/690/2/4/1/0 t14/13/16/15/690/2/3/1/0
prepare83.py Ds p24/1/24/6/690/8/6/1/0 p22/1/22/6/690/8/6/1/0 q22/10/22/12/690/1/1/1/0 q16/12/16/12/690/1/1/1/0 q20/11/20/12/690/1/1/1/0 t8b/7/22/15/696/1/5/1/8
duo.py Ds t6/fit6/7/3/0 t8b/fit8b/26/3/0
polish83.py submission_11_127_37_f10_fit6.npz followers
polish83.py submission_11_127_37_f07_fit8b.npz all
prepare83.py D f8/8/22/15/696/1/7/2/30 f11/11/24/15/696/1/9/2/34 f9/9/22/15/690/1/7/1/25
duo.py D f8/fit8/8/4/0 f11/fit11/8/3/0 f9/fit9/16/3/0
surface.py D fit8 opt0x2 sweep8 6 22
surface.py D fit11 opt0x2 sweep11 4 20
surface.py D fit9 opt0x2 sweep9 5 22
polish83.py submission_11_127_37_f08_sweep8.npz all
opt83.py submission_11_127_37_f08_sweep8.npz all
polish83.py submission_11_127_37_f11_sweep11.npz all
endgame.py B --stage lock
endgame.py A --stage lock
prepare83.py A q18/12/18/12/696/0/1/1/0 q16/13/16/12/696/0/1/1/0 q14/12/14/12/696/0/1/1/0 t12/12/18/15/696/0/3/1/0
~~~

Use V7_FAST=1 for the following CPU branch, then restore V7_FAST=0.

~~~text
prepare83.py D pairB/6/19/15/696/9/10/3/26
duo.py D pairB/fitB/1/3/0
surface.py D fitB opt0x2 sweepB 2 14
~~~

## GPU-constrained recovery

~~~text
serial.py Ds/batch1/p24X180X6/p22X180X6/t6X160X6/t8bX170X6/t8X155X6/t10X140X5/t12X130X5/t14X130X5/q22X150X5/q20X140X5/q18X150X5/q16X150X5
serial.py A/batchA/q18X150X5/q16X150X5/q14X150X5/t12X150X5
~~~

## CPU joint recovery and proof

~~~text
finish83.py Ds recoverp24/checkp24/260 recoverp22/checkp22/260
finish83.py Ds recoverq20/outq20/90 recovert14/outt14/90 recovert12/outt12/90 recovert10/outt10/110 recovert8/outt8/160 recovert8b/outt8b/200 recovert6/outt6/200
repair83.py
diagnostics83.py
finish83.py A recoverq18/outq18/90 recoverq16/outq16/90 recoverq14/outq14/90 recovert12/outt12/110
audit83.py
assemble83.py
verify83.py
ledger83.py
report83.py
~~~

The main ledger identifies each grid by the state hash, shape, tree and stage. Old stage headings can report zero ordinary parity plans on structured grids. The corresponding nf in plans.json and the follower counts in projections.csv include the structured transitions.

