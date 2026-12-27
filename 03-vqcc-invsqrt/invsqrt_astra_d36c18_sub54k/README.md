# D36-C18 local experiment

The released circuit is [invsqrt.kmb](invsqrt.kmb). The source is in [source.zip](source.zip) and [bundle](bundle/README.md). See [METHOD.md](METHOD.md) for scores, limitations and the fixed-cut rank calculation.

The native generator and the optional external checks run from bundle. The other top-level Python files and circuits directory are the copied starting snapshot. The source directory retains the development variants and intermediate verification records. The two replay directories are disposable copies used to validate the extracted archive and the Windows synthesis workflow.

The current score is 74,505.09 on the full-domain, one-shot vqk screen. The official three-salt check was reserved for a qualifying result and has not run. Nothing was uploaded.
