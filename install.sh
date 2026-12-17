#!/usr/bin/env bash
# ORION AI — Cross-Platform Installer for macOS & Linux
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/jonathonrutherford72-code/orion-ai/main/install.sh | bash
# Or locally inside a cloned repo:
#   bash install.sh
set -euo pipefail

REPO_URL="https://github.com/jonathonrutherford72-code/orion-ai.git"
OS_NAME="$(uname -s)"

if [ "$OS_NAME" = "Darwin" ]; then
  INSTALL_DIR="${ORION_INSTALL_DIR:-$HOME/Applications/ORION AI}"
else
  INSTALL_DIR="${ORION_INSTALL_DIR:-$HOME/.local/share/orion-ai}"
fi

echo "=== ORION AI Installer ($OS_NAME) ==="
echo "Install directory: $INSTALL_DIR"

# 1. Check Python 3.10+
PYTHON_BIN="$(command -v python3 || true)"
if [ -z "$PYTHON_BIN" ]; then
  echo "ERROR: python3 (3.10+) is required. Install Python 3 and re-run."
  exit 1
fi

if ! command -v ollama >/dev/null 2>&1; then
  echo "NOTE: Ollama not found. Install from https://ollama.com/download for local LLMs."
fi

# 2. Copy local repo files or clone from GitHub into the Program folder
mkdir -p "$INSTALL_DIR"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || true)"
if [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/main.py" ] && [ -f "$SCRIPT_DIR/desktop_app.py" ]; then
  if [ "$SCRIPT_DIR" != "$INSTALL_DIR" ]; then
    echo "Copying ORION AI files to $INSTALL_DIR..."
    mkdir -p "$INSTALL_DIR/static"
    for f in main.py desktop_app.py raven_widget.py ecc_skills.py proactive_chronicle.py router.py image_gen.py pose_extract.py local_tools.py web_tools.py download_models.py yggdrasil.ico orion_lyra.ico requirements.txt README.md; do
      [ -f "$SCRIPT_DIR/$f" ] && cp -f "$SCRIPT_DIR/$f" "$INSTALL_DIR/$f"
    done
    cp -f "$SCRIPT_DIR/static/index.html" "$INSTALL_DIR/static/index.html"
  fi
else
  if ! command -v git >/dev/null 2>&1; then
    echo "ERROR: git is required to download ORION AI from GitHub."
    exit 1
  fi
  if [ -d "$INSTALL_DIR/.git" ]; then
    echo "Updating existing ORION AI installation..."
    git -C "$INSTALL_DIR" pull --ff-only
  else
    echo "Downloading ORION AI from $REPO_URL..."
    git clone --depth 1 "$REPO_URL" "$INSTALL_DIR"
  fi
fi

# 3. Create Python virtual environment & install dependencies
cd "$INSTALL_DIR"
if [ ! -d "venv" ]; then
  echo "Creating Python virtual environment..."
  "$PYTHON_BIN" -m venv venv
fi

echo "Installing PyTorch..."
if [ "$OS_NAME" = "Darwin" ]; then
  ./venv/bin/python -m pip install --disable-pip-version-check torch
else
  ./venv/bin/python -m pip install --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu
fi

echo "Installing ORION AI packages (requirements.txt)..."
./venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt

# 4. Create launcher & uninstall scripts
cat > "$INSTALL_DIR/launch.sh" <<EOF
#!/usr/bin/env bash
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0
cd "$INSTALL_DIR"
exec "$INSTALL_DIR/venv/bin/python" "$INSTALL_DIR/desktop_app.py" "\$@"
EOF
chmod +x "$INSTALL_DIR/launch.sh"

cat > "$INSTALL_DIR/uninstall.sh" <<EOF
#!/usr/bin/env bash
set -e
rm -rf "$HOME/Applications/ORION AI.app" "$HOME/.local/share/applications/orion-ai.desktop" "$INSTALL_DIR"
echo "ORION AI uninstalled."
EOF
chmod +x "$INSTALL_DIR/uninstall.sh"

# 5. Create OS-native application shortcut
if [ "$OS_NAME" = "Darwin" ]; then
  APP_BUNDLE="$HOME/Applications/ORION AI.app"
  mkdir -p "$APP_BUNDLE/Contents/MacOS"
  cat > "$APP_BUNDLE/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>ORION AI</string>
  <key>CFBundleExecutable</key><string>orion-ai</string>
  <key>CFBundleIdentifier</key><string>local.orion.ai</string>
  <key>CFBundleVersion</key><string>2.0</string>
</dict></plist>
PLIST
  cat > "$APP_BUNDLE/Contents/MacOS/orion-ai" <<EXEC
#!/usr/bin/env bash
exec "$INSTALL_DIR/launch.sh"
EXEC
  chmod +x "$APP_BUNDLE/Contents/MacOS/orion-ai"
  echo "Created macOS app launcher: $APP_BUNDLE"
else
  mkdir -p "$HOME/.local/share/applications"
  cat > "$HOME/.local/share/applications/orion-ai.desktop" <<DESKTOP
[Desktop Entry]
Name=ORION AI
Comment=Standalone Local AI Assistant (Orion & Lyra)
Exec=$INSTALL_DIR/launch.sh
Path=$INSTALL_DIR
Terminal=false
Type=Application
Categories=Utility;Development;
DESKTOP
  chmod +x "$HOME/.local/share/applications/orion-ai.desktop"
  echo "Created Linux app launcher: $HOME/.local/share/applications/orion-ai.desktop"
fi

echo ""
echo "ORION AI installed successfully!"
echo "Run it anytime with: \"$INSTALL_DIR/launch.sh\""
