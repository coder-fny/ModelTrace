#!/bin/sh
set -eu
cd "$(dirname "$0")"
base=https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash/resolve/master
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for name in tokenizer.json tokenizer_config.json; do
    curl -fsSL --retry 2 "$base/$name" -o "$tmp/$name"
done
(cd "$tmp" && shasum -a 256 -c - <<'EOF'
c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b  tokenizer.json
6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547  tokenizer_config.json
EOF
)
mv "$tmp"/*.json .
