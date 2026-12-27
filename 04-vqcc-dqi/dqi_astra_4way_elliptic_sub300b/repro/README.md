# DQI half-size converter and adaptive scan

Extract the entire archive under an empty directory on Linux or WSL2. Supply the original competition data directory containing the official subdirectory, Python 3.13 with NumPy and kickmix-engine 0.6.0, g++ with C++17 and bash. Example invocation follows.

    DQI_DATA=/absolute/path/to/data DQI_VENV=/absolute/path/to/.venv bash run.sh --compile-only

Omit the last argument to run primitive tests, the half-solve comparison, the five engine draws, three official draws, and the historical regressions. Use a fresh extraction for each build. The generator specializes the upstream Python emitters in its private fusion directory. Scripts place temporary files in this tree. The verifier and native library are read through checked links to the original files. No third-party compiled circuit, binary extension or generated optimization script is supplied.

The generator under 04-google-quantum-vqcc/sota_strike/dqi_astra_313b_to_sub295b retains its upstream directory name for source compatibility. Its dqi.kmb and dqi.resources.json are the compiled result and ledger. The directory receipts/candidate holds the full draw records.

The rank-154 outer product in fourway.py consumes the two leading payloads simultaneously. The rank-99 dual product updates the end node. The scan uses the native 32-point additive FFT with the exact modal gauge selector from the Arena Q900 study. The 216-term elliptic construction and other multi-output products in rr_wave.py are emitted and tested separately. The narrow terminal uses the 297-gate three-product schedule including its extra trace output. The FULL_JET experiment changes the temporary contract and is excluded from the standard width-limited build.

The loader checks the two upstream archive digests, the official library and the verifier. validate.py loads the unchanged benchmark module from the official directory. It does not choose seeds, replace the sampler, or edit scoring. In a normal run the five salts are the default, fourway-A, fourway-B, fourway-C and fourway-D. The first three are also the official draws. The replay of the archived failure fixtures is diagnostic only. This archive contains multiple third-party licenses and notices, including the GF(8) attribution. See LICENSE and NOTICE.

