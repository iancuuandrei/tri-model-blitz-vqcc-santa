# DQI experiment at 889 qubits

Start with [the measured results](RESULTS.md). The [candidate circuit](dqi.kmb) and [source archive](source.zip) belong together. Extract the archive to a fresh directory and follow [the build instructions](REBUILD.md). The archive contains the native generator, field and search programs, manifests, license and upstream notices.

The [evidence archive](evidence.zip) contains the raw Google and engine reports, resource logs, full-sweep charge reconstruction, failed-batch replay, and cold build checks. The [draw table](draws.csv) has one row per checker and salt. The first three rows from each checker refer to the same inputs. [SHA256SUMS.txt](SHA256SUMS.txt) covers the release files.

[Method and comparison](METHOD.md) explains the algebra, cost model and evidence limits. [The aligned-chart calculation](chart_invariants.md) explains why the rank-9 small-field test does not directly transfer to this extractor. [The interactive comparison](comparison.html) switches between the measured group costs against the public M28 account and the static gate changes from V2.

## Research directory

This workspace also holds earlier controls and intermediate generator revisions. The top-level stack and its adjacent builder scripts belong to the terminal-only control. The focus directory contains the circuit checked in WSL. The standalone directory contains the native generator used to create the release source ZIP. The coldproof directory is the independent extraction used to replay the searches and compile the circuit from that ZIP. Use a fresh extraction of source.zip for new builds.

