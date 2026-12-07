#!/bin/sh
# Build the clickable app in dist/. It uses this checkout's .venv and model files.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
APP="$ROOT/dist/ASL Translation.app"
mkdir -p "$APP/Contents/MacOS"
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>ASL Translation</string>
<key>CFBundleDisplayName</key><string>ASL Translation</string>
<key>CFBundleIdentifier</key><string>org.asltranslate.desktop</string>
<key>CFBundleVersion</key><string>1</string>
<key>CFBundleShortVersionString</key><string>1.0</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleExecutable</key><string>ASLTranslation</string>
<key>NSCameraUsageDescription</key><string>Show and record signing for translation.</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
CLANG_MODULE_CACHE_PATH="${TMPDIR:-/tmp}/asl-launcher-module-cache" \
    swiftc -O "$ROOT/scripts/asl_demo_launcher.swift" -o "$APP/Contents/MacOS/ASLTranslation"
printf 'Built %s\n' "$APP"
