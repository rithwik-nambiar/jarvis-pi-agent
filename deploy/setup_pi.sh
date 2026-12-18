#!/usr/bin/env bash
#
# setup_pi.sh -- idempotent installer for pi-agent on Raspberry Pi OS Lite.
#
# Run ON the Pi, as root, after the repository has been copied to /opt/pi-agent
# and the USB pen drive is mounted at /mnt/pendrive:
#
#   sudo bash /opt/pi-agent/deploy/setup_pi.sh          # service user: pi
#   sudo PI_USER=agent bash .../setup_pi.sh             # different user
#   sudo bash .../setup_pi.sh agent                     # same, as an argument
#
# Safe to re-run: every step is idempotent.

set -Eeuo pipefail

trap 'printf "[setup] ERROR: failed at line %s (exit %s)\n" "$LINENO" "$?" >&2' ERR

log() { printf '[setup] %s\n' "$*"; }
warn() { printf '[setup] WARN: %s\n' "$*" >&2; }
die() { printf '[setup] FATAL: %s\n' "$*" >&2; exit 1; }

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

# Service user: PI_USER env wins, then the first argument, then "pi".
SERVICE_USER="${PI_USER:-${1:-jarvis}}"
REPO_DIR="${REPO_DIR:-/opt/pi-agent}"
PI_AGENT_HOME="${PI_AGENT_HOME:-/mnt/pendrive}"
VENV_DIR="$REPO_DIR/venv"
ENV_FILE="$REPO_DIR/.env"
ENV_EXAMPLE="$REPO_DIR/.env.example"
UNIT_SRC="$REPO_DIR/deploy"
UNIT_DST="/etc/systemd/system"

# Storage layout, kept in sync with config.py ALLOWED_ROOTS.
STORAGE_DIRS=(files inbox reports memory jobs plugins plugins_staging plugins_backup logs state)

# --------------------------------------------------------------------------- #
# Pre-flight checks
# --------------------------------------------------------------------------- #

[[ "${EUID}" -eq 0 ]] || die "must run as root: sudo bash $0 [user]"

if ! id -u "$SERVICE_USER" >/dev/null 2>&1; then
    die "user '$SERVICE_USER' does not exist (create it with adduser, or pass another name)"
fi

[[ -d "$REPO_DIR" ]] || die "$REPO_DIR not found; copy the repository there first (e.g. rsync -a from your PC)"
[[ -d "$UNIT_SRC" ]] || die "$UNIT_SRC not found; run this script from the copied repository"
command -v systemctl >/dev/null 2>&1 || die "systemctl not found; this script targets systemd (Raspberry Pi OS)"
command -v apt-get >/dev/null 2>&1 || die "apt-get not found; this script targets Raspberry Pi OS"

arch="$(uname -m)"
case "$arch" in
    aarch64 | arm64 | armv7l | armv8l | armv6l) : ;;
    *) warn "architecture '$arch' does not look like a Raspberry Pi; continuing anyway" ;;
esac

if [[ ! -f "$REPO_DIR/main.py" ]]; then
    warn "main.py is missing; pi-agent.service will not run until it is deployed"
fi

# --------------------------------------------------------------------------- #
# 1. OS packages (small, required set only)
# --------------------------------------------------------------------------- #

log "installing OS packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y --no-install-recommends \
    python3-venv python3-pip git sqlite3 libsqlite3-dev

# --------------------------------------------------------------------------- #
# 2. Verify the pendrive is mounted
# --------------------------------------------------------------------------- #

if command -v findmnt >/dev/null 2>&1; then
    findmnt -rn -M "$PI_AGENT_HOME" >/dev/null 2>&1
else
    mountpoint -q "$PI_AGENT_HOME"
fi || {
    cat >&2 <<EOF

[setup] FATAL: $PI_AGENT_HOME is not a mounted filesystem.
[setup]
[setup] Persistent state MUST live on the USB pen drive, not the microSD.
[setup] Fix it like this:
[setup]
[setup]   lsblk -f                      # find the pendrive and its UUID
[setup]   sudo mkdir -p $PI_AGENT_HOME
[setup]   # add one line to /etc/fstab (ext4 recommended: FAT/exFAT cannot chown):
[setup]   # UUID=<uuid> $PI_AGENT_HOME ext4 defaults,noatime,nofail 0 2
[setup]   sudo mount -a
[setup]   findmnt -rn -M $PI_AGENT_HOME
[setup]
[setup] ...then re-run this script.
EOF
    exit 1
}

# --------------------------------------------------------------------------- #
# 3. Storage tree
# --------------------------------------------------------------------------- #

log "creating storage tree under $PI_AGENT_HOME"
for dir in "${STORAGE_DIRS[@]}"; do
    mkdir -p "$PI_AGENT_HOME/$dir"
done

if ! chown -R "$SERVICE_USER:$SERVICE_USER" "$PI_AGENT_HOME" 2>/dev/null; then
    warn "chown failed on $PI_AGENT_HOME -- is it FAT/exFAT? Use an ext4 USB drive."
fi

# Directories 750 (owner+group), data files keep their own modes.
if ! find "$PI_AGENT_HOME" -type d -exec chmod 750 {} + 2>/dev/null; then
    warn "chmod failed on $PI_AGENT_HOME -- is it FAT/exFAT? Use an ext4 USB drive."
fi

# --------------------------------------------------------------------------- #
# 4. Secrets file
# --------------------------------------------------------------------------- #

log "checking $ENV_FILE"
if [[ ! -f "$ENV_FILE" ]]; then
    if [[ -f "$ENV_EXAMPLE" ]]; then
        install -m 600 -o "$SERVICE_USER" -g "$SERVICE_USER" "$ENV_EXAMPLE" "$ENV_FILE"
        warn "created $ENV_FILE from .env.example -- fill in the real values"
    else
        # Minimal, secret-free template: names come from config.py.
        cat >"$ENV_FILE" <<'EOF'
# pi-agent configuration. Never commit this file.
# Required (the agent refuses to start without the first two):
TELEGRAM_BOT_TOKEN=
ALLOWED_TELEGRAM_ID=
NVIDIA_API_KEY=
# Optional: search, email, Google, MCP_SERVERS (JSON), MODEL_* overrides, etc.
# See config.py Settings.load() for the full list of variable names.
EOF
        chown "$SERVICE_USER:$SERVICE_USER" "$ENV_FILE" 2>/dev/null || true
        chmod 600 "$ENV_FILE"
        warn "created $ENV_FILE -- edit it and set TELEGRAM_BOT_TOKEN, ALLOWED_TELEGRAM_ID, NVIDIA_API_KEY"
    fi
else
    chmod 600 "$ENV_FILE"
    chown "$SERVICE_USER:$SERVICE_USER" "$ENV_FILE" 2>/dev/null || true
fi

# The checkout is read by the service and reset by the watchdog; let the
# service user own it so manual `git pull` does not need root later.
if ! chown -R "$SERVICE_USER:$SERVICE_USER" "$REPO_DIR" 2>/dev/null; then
    warn "chown failed on $REPO_DIR; git operations may need root"
fi

# --------------------------------------------------------------------------- #
# 5. Virtualenv + dependencies
# --------------------------------------------------------------------------- #

log "refreshing virtualenv at $VENV_DIR"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    python3 -m venv "$VENV_DIR"
fi
"$VENV_DIR/bin/python" -m pip install --upgrade pip --no-cache-dir

if [[ -f "$REPO_DIR/requirements.txt" ]]; then
    "$VENV_DIR/bin/python" -m pip install --no-cache-dir -r "$REPO_DIR/requirements.txt"
else
    warn "$REPO_DIR/requirements.txt not found; skipping dependency install"
fi
chown -R "$SERVICE_USER:$SERVICE_USER" "$VENV_DIR" 2>/dev/null || true

# --------------------------------------------------------------------------- #
# 6. systemd units
# --------------------------------------------------------------------------- #

log "installing systemd units into $UNIT_DST"
for unit in pi-agent.service pi-agent-watchdog.service pi-agent-watchdog.timer; do
    [[ -f "$UNIT_SRC/$unit" ]] || die "missing unit file: $UNIT_SRC/$unit"
    install -m 0644 "$UNIT_SRC/$unit" "$UNIT_DST/$unit"
done

systemctl daemon-reload

log "enabling pi-agent.service"
if ! systemctl enable --now pi-agent.service; then
    warn "pi-agent.service failed to start; check: journalctl -u pi-agent -n 50 --no-pager"
fi
# On re-runs this applies a refreshed unit/.env without disabling the timer.
if systemctl is-active --quiet pi-agent.service; then
    systemctl try-restart pi-agent.service \
        || warn "could not restart pi-agent.service; check the journal"
fi

log "enabling pi-agent-watchdog.timer"
systemctl enable --now pi-agent-watchdog.timer

# --------------------------------------------------------------------------- #
# 7. Summary
# --------------------------------------------------------------------------- #

echo
log "================ setup complete ================"
echo
log "--- systemctl status pi-agent ---"
systemctl status pi-agent --no-pager || true

echo
log "--- journalctl -u pi-agent (last 30 lines) ---"
journalctl -u pi-agent -n 30 --no-pager || true

echo
log "--- storage: $PI_AGENT_HOME ---"
ls -lah "$PI_AGENT_HOME" || true

echo
log "--- free space ---"
df -h "$PI_AGENT_HOME" || true

echo
log "Next: edit $ENV_FILE, then: sudo systemctl restart pi-agent"
log "Watchdog log: tail -f $PI_AGENT_HOME/logs/watchdog.log"