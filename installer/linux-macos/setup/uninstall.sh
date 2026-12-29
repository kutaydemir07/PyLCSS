#!/bin/sh
# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See app/LICENSE.
#
# Remove PyLCSS. Projects, settings and trained surrogate models stay.

root=$(cd "$(dirname "$0")" && pwd -P) || exit 1
if [ ! -f "$root/install/installation.json" ] || [ ! -d "$root/runtime/python" ]; then
    echo "PyLCSS is not installed in $root." >&2
    exit 1
fi
if ps -axo args= | grep -F "$root/runtime/python/bin/" | grep -vq grep; then
    echo "PyLCSS is running. Close it first." >&2
    exit 1
fi
printf 'Remove PyLCSS from %s? [y/N]: ' "$root"
read -r answer
case $answer in [yY]*) ;; *) exit 1 ;; esac

# Examples that the user saved over are newer than the note of the installation.
documents=$(xdg-user-dir DOCUMENTS 2>/dev/null)
[ -n "$documents" ] && [ "$documents" != "$HOME" ] || documents=$HOME/Documents
edited="$documents/PyLCSS/Edited examples $(date '+%Y-%m-%d %H%M%S')"
(cd "$root/app/data" 2>/dev/null && find . -type f -newer "$root/install/installation.json" |
    while IFS= read -r file; do
        mkdir -p "$edited/$(dirname "$file")" && cp -p "$file" "$edited/$file"
    done)
[ -d "$edited" ] && echo "The examples that you changed were saved in $edited."

data=${XDG_DATA_HOME:-$HOME/.local/share}
cache=${XDG_CACHE_HOME:-$HOME/.cache}
if [ "$(uname -s)" = Darwin ]; then
    rm -rf "$HOME/Applications/PyLCSS.app"
else
    rm -f "$data/applications/pylcss.desktop" "$data/mime/packages/pylcss.xml"
    rm -f "$data/icons/hicolor/256x256/apps/pylcss.png"
    [ "$(readlink "$HOME/.local/bin/pylcss")" = "$root/PyLCSS" ] && rm -f "$HOME/.local/bin/pylcss"
    command -v update-desktop-database >/dev/null && update-desktop-database -q "$data/applications"
    command -v update-mime-database >/dev/null && [ -d "$data/mime/packages" ] && update-mime-database "$data/mime"
fi
rm -rf "$data/PyLCSS/logs" "$data/PyLCSS/solver_runs" "$cache/PyLCSS"
rm -rf "$root/app/pylcss" "$root/app/data" "$root/app/scripts" "$root/app/external_solvers" "$root/app/THIRD_PARTY_LICENSES"
# Only files that setup put there. Parts drawn in FreeCAD are in app/data_freecad.
while IFS= read -r file; do
    [ -n "$file" ] && rm -f "$root/app/$file"
done < "$root/install/app-files.txt"
rm -rf "$root/runtime" "$root/install" "$root/PyLCSS" "$root/uninstall.sh"
rmdir "$root/app" "$root" 2>/dev/null
[ -d "$root" ] && echo "Your files in $root were kept."
echo "PyLCSS was removed."
exit 0
