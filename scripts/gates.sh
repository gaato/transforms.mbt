#!/bin/sh
# The checks every change must pass. The tests include a hash of output
# bits that must match on every backend, so all four are tested; and the
# generated interfaces are the public API, so a change to one must be
# deliberate and reviewed.
set -eu
cd "$(dirname "$0")/.."
moon fmt --check
# The documentation rules shared by every gaato MoonBit repository; the
# self-test first checks that the audit still catches what it should.
moon run scripts/docs_audit.mbtx --self-test
moon check --target all
for target in wasm-gc js native wasm; do
  moon test --target "$target"
done
interfaces() {
  find . -path ./_build -prune -o -name pkg.generated.mbti -print \
    | sort | xargs sha256sum
}
before=$(interfaces)
moon info
after=$(interfaces)
if [ "$before" != "$after" ]; then
  echo "pkg.generated.mbti changed: the public API moved; review the change" >&2
  exit 1
fi
