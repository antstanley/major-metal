#!/bin/sh
# Stage exactly the files exercised by the installer tests.
set -eu

target=aarch64-apple-darwin
asset=major-metal-$target
cargo build --release --locked --target "$target" --bin major-metal --example blake3sum
mkdir -p target/dist
install -m 755 "target/$target/release/major-metal" "target/dist/$asset"
install -m 755 install.sh target/dist/install.sh
blake3sum="$PWD/target/$target/release/examples/blake3sum"
cd target/dist
test "$(lipo -archs "$asset")" = arm64
codesign --verify --strict "$asset"
"./$asset" --version
shasum -a 256 "$asset" > "$asset.sha256"
"$blake3sum" "$asset" > "$asset.blake3"
"$blake3sum" --check "$asset.blake3"
