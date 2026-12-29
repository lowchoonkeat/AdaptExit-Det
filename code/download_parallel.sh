#!/bin/bash
# Finish the SKU110K tarball with parallel ranged downloads (single connection is throttled by the server).
# Usage: bash download_parallel.sh   (run in <repository root>/data). Resumable per part.
URL=http://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz
TOTAL=12196152718
F=SKU110K_fixed.tar.gz
S=$(stat -c %s $F)
PART=$((512*1024*1024))
n=0; off=$S
while [ $off -lt $TOTAL ]; do
  end=$((off+PART-1)); [ $end -ge $TOTAL ] && end=$((TOTAL-1))
  (
    want=$((end-off+1)); f=part_$n
    for try in 1 2 3 4 5 6 7 8 9 10; do
      have=$(stat -c %s $f 2>/dev/null || echo 0)
      [ $have -ge $want ] && break
      curl -s -r $((off+have))-$end -o - $URL >> $f
    done
  ) &
  n=$((n+1)); off=$((end+1))
done
wait
for i in $(seq 0 $((n-1))); do
  want=$(( $( [ $i -lt $((n-1)) ] && echo $PART || echo $((TOTAL-S-PART*(n-1))) ) ))
  [ "$(stat -c %s part_$i)" -eq $want ] || { echo "part_$i incomplete"; exit 1; }
done
for i in $(seq 0 $((n-1))); do cat part_$i >> $F; rm part_$i; done
echo "download complete: $(stat -c %s $F) bytes"
