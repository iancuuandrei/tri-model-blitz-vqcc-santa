# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p tmp
if ! test -e tmp/fusekit/usr/include/fuse3/fuse.h; then
    curl -fsSL 'https://archive.ubuntu.com/ubuntu/pool/main/f/fuse3/libfuse3-dev_3.18.2-1_amd64.deb' -o tmp/fuse3-dev.deb
    echo 'bd8bebe5791e2b55529d190a073ee89a94790d36791c83d55adbf81384ad0166  tmp/fuse3-dev.deb'|sha256sum --check --status -
    dpkg-deb -x tmp/fuse3-dev.deb tmp/fusekit
fi
if ! test -x tmp/pagefs || test pagefs.cpp -nt tmp/pagefs; then
    g++ -std=c++20 -O2 -Wall -I tmp/fusekit/usr/include/fuse3 -pthread pagefs.cpp -o tmp/pagefs -l:libfuse3.so.4 -l:libzstd.so.1
fi
where=$(mktemp -d "$PWD/tmp/pagefs-run-XXXXXXXX")
tmp/pagefs -s -f -o default_permissions "$where" >&2 &
p=$!
function unmount_page_store(){
    if mountpoint -q "$where"; then fusermount3 -u "$where"; fi
    wait "$p" || true
    rmdir "$where"
}
trap unmount_page_store EXIT
for i in {1..100}; do
    kill -0 "$p" 2>/dev/null || exit 3
    if mountpoint -q "$where";then break;fi
    sleep 0.1
done
mountpoint -q "$where"
export WORKSPACE_PAGING_DIRECTORY="$where"
bash file_memory.sh "$@"
