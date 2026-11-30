# Transfer the full AfriInstruct dataset from Spark

Run the source commands on Spark (`137.215.40.243`). The destination is the A100 VM `afrigemma-sft-a100-80gb`, reachable at `casper@35.239.81.182` if its SSH firewall permits Spark. The destination ED25519 host key fingerprint is `SHA256:oBwctykyX5jBSYNjq7kmB5qHAsXD0TNykz1wo3/sg1k`.

Transfer the prepared data directory from the completed NeMo run. Preserve both manifests, the summary, the relative shard paths, and every row. The expected artifact is approximately 4.8 GiB. The A100 VM already has an extracted 1% pilot in a separate directory. [Original run report](https://github.com/u25724267-svg/Automodel/blob/main/examples/vlm_finetune/gemma4/AFRIINSTRUCT_LORA_FULL_1K_RUN_REPORT.md)

## Verify the source on Spark

Run these commands in Bash. Keep the same shell for the transfer commands below so they can reuse the variables.

```bash
set -euo pipefail

source_dir=/home/casper/afriinstruct/e2b-full-v1
dest_host=casper@35.239.81.182
dest_parent=/home/casper/AfirkaLLM/unsloth/unsloth_setup_files
dest_dir="$dest_parent/e2b-full-v1"
workdir=$(mktemp -d /tmp/afriinstruct-transfer.XXXXXXXX)

cd "$source_dir"
test -s train_meta.json
test -s validation_meta.json
test -s summary.json

train_shards=$(find processed/train -type f -name '*.jsonl' -printf x | wc -c)
eval_shards=$(find processed/validation -type f -name '*.jsonl' -printf x | wc -c)
train_rows=$(find processed/train -type f -name '*.jsonl' -exec cat {} + | wc -l)
eval_rows=$(find processed/validation -type f -name '*.jsonl' -exec cat {} + | wc -l)

printf 'Train: %s rows in %s shards\nEval: %s rows in %s shards\n' \
  "$train_rows" "$train_shards" "$eval_rows" "$eval_shards"

if (( train_rows != 8708033 || eval_rows != 87640 ||
      train_shards != 288 || eval_shards != 128 )); then
  printf '%s\n' 'Counts differ from the completed NeMo run. Report the counts before transferring.' >&2
  exit 1
fi

find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum > "$workdir/e2b-full-v1.SHA256SUMS"
printf 'Checksums saved to %s\n' "$workdir/e2b-full-v1.SHA256SUMS"
```

## Push directly from Spark

This uses an account or SSH key already authorized on the A100 VM. Ask the operator to authenticate in their terminal if needed. The commands verify the destination host key before using it.

```bash
if ! ssh-keyscan -T 8 -t ed25519 35.239.81.182 > "$workdir/known_hosts"; then
  printf '%s\n' 'The A100 VM did not respond to direct SSH. Use the GCS fallback below.' >&2
else
  observed=$(ssh-keygen -lf "$workdir/known_hosts" | awk 'NR == 1 {print $2}')
  expected=SHA256:oBwctykyX5jBSYNjq7kmB5qHAsXD0TNykz1wo3/sg1k
  test "$observed" = "$expected"
  ssh_options=(-o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$workdir/known_hosts"
    -o HostKeyAlgorithms=ssh-ed25519 -o ConnectTimeout=10)
  printf -v ssh_transport '%s ' ssh "${ssh_options[@]}"

  if ssh "${ssh_options[@]}" "$dest_host" "hostname && test -w '$dest_parent'"; then
    rsync -a --partial-dir=.rsync-partial --info=progress2 -e "$ssh_transport" \
      "$source_dir/" "$dest_host:$dest_dir/"
    rsync -a -e "$ssh_transport" \
      "$workdir/e2b-full-v1.SHA256SUMS" "$dest_host:$dest_parent/"
    ssh "${ssh_options[@]}" "$dest_host" \
      "cd '$dest_dir' && sha256sum --quiet -c '$dest_parent/e2b-full-v1.SHA256SUMS' && du -sh ."
  else
    printf '%s\n' 'SSH login or destination write access failed. Use the GCS fallback below.' >&2
  fi
fi
```

Once the checksum command exits successfully, report the destination path and both row counts to the user. The A100-side agent can then prepare the full data for Studio using the verified manifests.

## GCS fallback

If Spark cannot reach or sign in to the A100 VM, use a private Cloud Storage prefix supplied by the user. Spark needs write access and the A100 VM needs read access to the same prefix. Use a new prefix for this transfer. [Cloud Storage copy command](https://docs.cloud.google.com/sdk/gcloud/reference/storage/cp)

On Spark, set `GCS_DEST` to the approved `gs://` prefix and run:

```bash
: "${GCS_DEST:?Set GCS_DEST to the approved private gs:// prefix}"
archive="$workdir/afriinstruct-e2b-full-v1.tar.zst"
tar --zstd -cf "$archive" -C "$source_dir" .
gcloud storage cp --no-clobber \
  "$archive" "$workdir/e2b-full-v1.SHA256SUMS" "${GCS_DEST%/}/"
```

Send the two exact Cloud Storage object paths to the A100-side agent. On the A100 VM, use the same `GCS_DEST` to download and verify the archive:

```bash
set -euo pipefail
: "${GCS_DEST:?Set GCS_DEST to the private gs:// prefix used on Spark}"
dest_parent=/home/casper/AfirkaLLM/unsloth/unsloth_setup_files
dest_dir="$dest_parent/e2b-full-v1"
test ! -e "$dest_dir"
incoming=$(mktemp -d "$dest_parent/.afriinstruct-transfer.XXXXXXXX")
mkdir "$incoming/extracted"

gcloud storage cp "${GCS_DEST%/}/afriinstruct-e2b-full-v1.tar.zst" \
  "${GCS_DEST%/}/e2b-full-v1.SHA256SUMS" "$incoming/"
tar --zstd -xf "$incoming/afriinstruct-e2b-full-v1.tar.zst" -C "$incoming/extracted"
(cd "$incoming/extracted" && sha256sum --quiet -c "$incoming/e2b-full-v1.SHA256SUMS")
mv -T --no-clobber "$incoming/extracted" "$dest_dir"
test ! -d "$incoming/extracted"
cp "$incoming/e2b-full-v1.SHA256SUMS" "$dest_parent/"
du -sh "$dest_dir"
```
