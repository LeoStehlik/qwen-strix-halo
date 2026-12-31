set -eu
name=Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf
curl -q --proto '=https' --proto-redir '=https' -fLsS --retry 2 --max-time 440 -o "$name.part" "https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/resolve/66d7eb473e4a26ce6331e7cf78a2551b439e341a/$name"
echo "a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac  $name.part" |sha256sum -c -
mv "$name.part" "$name"
