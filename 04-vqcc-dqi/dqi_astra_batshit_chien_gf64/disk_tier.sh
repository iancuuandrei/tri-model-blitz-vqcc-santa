# SPDX-License-Identifier: Apache-2.0
# Standard Debian libmemtier. Direct only very large malloc allocations to a
# temporary file under this run. No simulator or verifier code changes.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p tmp/large
function unpack_package() {
    local uri=$1 sha=$2 file="tmp/${1##*/}"
    if ! test -s "$file"; then
        curl -fsSL "https://deb.debian.org/debian/$uri" -o "$file"
    fi
    echo "$sha  $file"|sha256sum --check --status -
    dpkg-deb -x "$file" tmp/memkind
}
if test "${1:-}" = prepare; then
    unpack_package pool/main/m/memkind/libmemkind0_1.14.0-2_amd64.deb 8b2456564e1a8bd0d16870287962948d13a6c9641181d38304a134cf199757fe
    unpack_package pool/main/n/ndctl/libdaxctl1_76.1-1_amd64.deb af5f9ffe642ae25301eb88fdb2fa9e3c06dcfc5e131fbcee7575adf0adcc9abb
    unpack_package pool/main/n/numactl/libnuma1_2.0.16-1_amd64.deb 639e1ab6bd66ead40db8a22c332d7199679fa22db261cac34444eb8eb4c17dda
    exit 0
fi
lib="$PWD/tmp/memkind/usr/lib/x86_64-linux-gnu"
test -f "$lib/libmemtier.so.0"
limit="${LARGE_ALLOC_THRESHOLD:-1073741824}"
export MEMKIND_MEM_TIERS="KIND:DRAM,RATIO:1;KIND:FS_DAX,PATH:$PWD/tmp/large,RATIO:1;POLICY:DYNAMIC_THRESHOLD"
export MEMKIND_MEM_THRESHOLDS="INIT_VAL:$limit,MIN_VAL:$limit,MAX_VAL:$limit"
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$lib/libmemtier.so.0"
exec "$@"
