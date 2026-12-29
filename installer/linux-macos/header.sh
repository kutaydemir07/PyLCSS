#!/bin/sh
# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0.
#
# Setup of PyLCSS @VERSION@ for @SYSTEM@. Start it in a terminal:
#
#     bash @FILE@
#
# This text is followed by an archive with PyLCSS, Python and the setup program,
# which is unpacked to a temporary folder and started.

stop() {
    printf '\n%s\n' "$1" >&2
    exit 1
}

umask 022
[ "$(uname -s)" = "@KERNEL@" ] || stop "This setup file is for @SYSTEM@."
machine=$(uname -m)
if [ "$(uname -s)" = Darwin ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ]; then
    machine=arm64  # also in a terminal that runs under Rosetta
fi
[ "$machine" = "@MACHINE@" ] || stop "This setup file is for @SYSTEM@. This computer has a processor of the type $machine."
if [ "$(uname -s)" = Linux ] && ! getconf GNU_LIBC_VERSION >/dev/null 2>&1; then
    stop "PyLCSS needs a Linux distribution with glibc, such as Ubuntu, Debian or Fedora."
fi

checksum() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum; else shasum -a 256; fi | cut -d ' ' -f 1
}

# Not in /tmp, where some systems do not allow programs to run.
cache=${XDG_CACHE_HOME:-$HOME/.cache}
mkdir -p "$cache" && temporary=$(mktemp -d "$cache/pylcss-setup.XXXXXX") || stop "Could not write to $cache."
trap 'rm -rf "$temporary"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP

printf 'Unpacking PyLCSS @VERSION@...\n'
tail -c +@OFFSET@ "$0" > "$temporary/payload.tar.gz" || stop "Could not write to $temporary. Check the free disk space."
[ "$(checksum < "$temporary/payload.tar.gz")" = "@SHA256@" ] || stop "This setup file is incomplete or damaged. Download it again."
tar -xzf "$temporary/payload.tar.gz" -C "$temporary" || stop "Could not unpack PyLCSS. Check the free disk space."
rm -f "$temporary/payload.tar.gz"

"$temporary/python/bin/python3" -I -B "$temporary/setup/install.py" "$@"
exit $?
