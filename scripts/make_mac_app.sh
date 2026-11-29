#!/bin/bash
# Build a double-clickable StemForge.app (Dock icon included) for macOS.
#
#   bash scripts/make_mac_app.sh
#
# Result: ~/Applications/StemForge.app
#   - opening it starts the server (without AceStep) and your browser at
#     http://localhost:8765
#   - the Dock icon stays while the server runs; clicking it again re-opens
#     the browser tab
#   - Quit (Cmd+Q or Dock > Quit) stops the server
#   - server output goes to ~/Library/Logs/StemForge.log
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_DIR="$HOME/Applications"
APP="$APP_DIR/StemForge.app"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

command -v osacompile >/dev/null || { echo "osacompile not found (this script is for macOS)"; exit 1; }
mkdir -p "$APP_DIR"
rm -rf "$APP"

cat > "$TMP/StemForge.applescript" <<APPLESCRIPT
property repoPath : "$REPO"
property serverUrl : "http://localhost:8765"

on serverUp()
	try
		do shell script "/usr/bin/curl -sf --max-time 2 " & serverUrl & "/api/health >/dev/null"
		return true
	on error
		return false
	end try
end serverUp

on run
	if not serverUp() then
		-- The whole group is detached from AppleScript's output pipe (> /dev/null);
		-- otherwise "do shell script" waits forever for the server to exit.
		do shell script "{ cd " & quoted form of repoPath & " && export PATH=\$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:\$PATH && export DYLD_LIBRARY_PATH=/opt/homebrew/lib:\$DYLD_LIBRARY_PATH && exec uv run python run.py --no-acestep >> \$HOME/Library/Logs/StemForge.log 2>&1; } > /dev/null 2>&1 < /dev/null &"
	end if
	repeat 90 times
		if serverUp() then exit repeat
		delay 1
	end repeat
	if serverUp() then
		open location serverUrl
	else
		display alert "StemForge did not start" message "See ~/Library/Logs/StemForge.log for details."
	end if
end run

on reopen
	open location serverUrl
end reopen

on quit
	try
		do shell script "pkill -f 'run.py --no-acestep' || true"
	end try
	continue quit
end quit
APPLESCRIPT

# -s = stay open, so the Dock icon remains while the server runs
osacompile -s -o "$APP" "$TMP/StemForge.applescript"

# Icon: build an .icns from the project logo
ICON_SRC="$REPO/StemForgeLogo.png"
if [ -f "$ICON_SRC" ] && command -v sips >/dev/null && command -v iconutil >/dev/null; then
	SET="$TMP/icon.iconset"
	mkdir -p "$SET"
	for s in 16 32 128 256 512; do
		sips -z $s $s "$ICON_SRC" --out "$SET/icon_${s}x${s}.png" >/dev/null
		sips -z $((s*2)) $((s*2)) "$ICON_SRC" --out "$SET/icon_${s}x${s}@2x.png" >/dev/null
	done
	iconutil -c icns "$SET" -o "$TMP/applet.icns"
	cp "$TMP/applet.icns" "$APP/Contents/Resources/applet.icns"
	touch "$APP"
fi

echo "Built: $APP"
echo "Drag it from ~/Applications to your Dock. First launch may take up to a minute."
