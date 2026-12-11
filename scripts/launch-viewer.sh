#!/usr/bin/env bash
# Launch the Range web viewer on any Linux or macOS machine (e.g. an Azure VM).
#
#   Inside a checkout:   bash scripts/launch-viewer.sh [--update] [--stop]
#   Anywhere (standalone, clones into ~/range):
#     curl -fsSL https://raw.githubusercontent.com/sudeshgm/range/generic-adapters/scripts/launch-viewer.sh | bash
#     bash launch-viewer.sh [--update] [--stop]
#
# Environment (all optional):
#   PORT=5173          port to listen on (all interfaces, 0.0.0.0)
#   BRANCH=generic-adapters   branch to check out (standalone clones / --update)
#   REF=<commit|tag>   check out this commit/tag instead of BRANCH (detached)
#   MODE=prod|dev      prod (default): npm run build, then vite preview; dev: vite dev server
#   RANGE_DIR=~/range  where a standalone run clones the repo
#   REPO_URL           clone URL (default https://github.com/sudeshgm/range.git)
#   GITHUB_TOKEN       only needed if the repo is private (the repo is public today)
#   FORCE_INSTALL=1    run npm ci even if node_modules is already up to date
#   NODE_VERSION       Node to install locally when the system Node is missing / < 22.12 (default: latest v22 LTS)
#   DETACH=0           run the server in the foreground (default: background, logs in .range-viewer/)
#
# The server only serves files; the 3D scene is rendered by WebGL in the browser that opens the page.
# Details: docs/VIEWER.md
set -euo pipefail

DEFAULT_BRANCH="generic-adapters"
REPO_URL="${REPO_URL:-https://github.com/sudeshgm/range.git}"
BRANCH="${BRANCH:-$DEFAULT_BRANCH}"
PORT="${PORT:-5173}"
MODE="${MODE:-prod}"
NODE_MIN_MAJOR=22
NODE_MIN_MINOR=12

log() { printf '\033[1;34m[viewer]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[viewer] error:\033[0m %s\n' "$*" >&2; exit 1; }

UPDATE=0
STOP=0
for a in "$@"; do
  case "$a" in
    --update) UPDATE=1 ;;
    --stop) STOP=1 ;;
    -h|--help) sed -n '2,20p' "$0" 2>/dev/null || true; exit 0 ;;
    *) die "unknown option $a (use --update, --stop or --help)" ;;
  esac
done
case "$MODE" in prod|dev) ;; *) die "MODE must be prod or dev, not $MODE" ;; esac

# ---------------------------------------------------------------- find or make a checkout
is_checkout() { [ -f "$1/package.json" ] && [ -d "$1/src/range" ] && [ -f "$1/vite.config.ts" ]; }

REPO=""
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  is_checkout "$here/.." && REPO="$(cd "$here/.." && pwd)"
fi
[ -z "$REPO" ] && is_checkout "$PWD" && REPO="$PWD"
STANDALONE=0
if [ -z "$REPO" ]; then
  STANDALONE=1
  REPO="${RANGE_DIR:-$HOME/range}"
fi

clone_url="$REPO_URL"
if [ -n "${GITHUB_TOKEN:-}" ] && [[ "$REPO_URL" == https://github.com/* ]]; then
  clone_url="https://x-access-token:${GITHUB_TOKEN}@${REPO_URL#https://}"
fi

if [ "$STANDALONE" = 1 ]; then
  command -v git >/dev/null 2>&1 || die "git is not installed (Ubuntu/Debian: sudo apt-get install -y git)"
  if [ ! -d "$REPO/.git" ]; then
    log "cloning $REPO_URL into $REPO"
    git clone --quiet --branch "$BRANCH" "$clone_url" "$REPO" || die "clone failed (private repo? set GITHUB_TOKEN)"
    git -C "$REPO" remote set-url origin "$REPO_URL"   # never store a token in .git/config
  fi
fi
is_checkout "$REPO" || die "$REPO is not a Range checkout"
cd "$REPO"
STATE="$REPO/.range-viewer"
mkdir -p "$STATE"
PIDFILE="$STATE/server.pid"

stop_server() {
  if [ -f "$PIDFILE" ]; then
    local pid
    pid="$(cat "$PIDFILE" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      log "stopping the previous viewer server (pid $pid)"
      kill "$pid" 2>/dev/null || true
      for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
      kill -9 "$pid" 2>/dev/null || true
      # npx starts vite as a child: stop whatever still listens on the recorded port
      local oport
      oport="$(cat "$STATE/server.port" 2>/dev/null || true)"
      if [ -n "$oport" ] && command -v fuser >/dev/null 2>&1; then fuser -k -TERM "$oport/tcp" >/dev/null 2>&1 || true; fi
    fi
    rm -f "$PIDFILE"
  fi
}
if [ "$STOP" = 1 ]; then stop_server; log "stopped"; exit 0; fi

# ---------------------------------------------------------------- git: branch / ref
if [ -n "${REF:-}" ] || [ "$STANDALONE" = 1 ] || [ "$UPDATE" = 1 ]; then
  [ -d "$REPO/.git" ] || die "not a git checkout: cannot switch branch or update"
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    log "note: the checkout has local changes; keeping them (git pull uses --ff-only)"
  fi
  log "fetching origin"
  git fetch --quiet "$clone_url" "+refs/heads/*:refs/remotes/origin/*" --tags || die "git fetch failed (private repo? set GITHUB_TOKEN)"
  if [ -n "${REF:-}" ]; then
    git checkout --quiet --detach "$REF" || die "cannot check out REF=$REF"
  elif [ "$STANDALONE" = 1 ] || [ "$UPDATE" = 1 ]; then
    git checkout --quiet "$BRANCH" 2>/dev/null || git checkout --quiet -b "$BRANCH" "origin/$BRANCH"
    if [ "$UPDATE" = 1 ] || [ "$STANDALONE" = 1 ]; then
      git merge --ff-only --quiet "origin/$BRANCH" || log "note: cannot fast-forward $BRANCH to origin/$BRANCH (local commits or changes); staying at $(git rev-parse --short HEAD)"
    fi
  fi
fi
log "checkout $REPO at $(git rev-parse --short HEAD 2>/dev/null || echo '?') ($(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?'))"

# ---------------------------------------------------------------- Node >= 22.12 (TanStack Start needs it; Vite 8 needs ^20.19 || >=22.12)
node_ok() {
  command -v node >/dev/null 2>&1 || return 1
  local v major minor
  v="$(node -p 'process.versions.node' 2>/dev/null)" || return 1
  major="${v%%.*}"; minor="${v#*.}"; minor="${minor%%.*}"
  [ "$major" -gt "$NODE_MIN_MAJOR" ] || { [ "$major" -eq "$NODE_MIN_MAJOR" ] && [ "$minor" -ge "$NODE_MIN_MINOR" ]; }
}

install_local_node() {
  command -v curl >/dev/null 2>&1 || die "curl is needed to download Node"
  local os arch ver base dir
  case "$(uname -s)" in
    Linux) os=linux ;;
    Darwin) os=darwin ;;
    *) die "unsupported OS $(uname -s): install Node >= 22.12 yourself" ;;
  esac
  case "$(uname -m)" in
    x86_64|amd64) arch=x64 ;;
    aarch64|arm64) arch=arm64 ;;
    *) die "unsupported CPU $(uname -m): install Node >= 22.12 yourself" ;;
  esac
  ver="${NODE_VERSION:-}"
  if [ -z "$ver" ]; then
    ver="$(curl -fsSL https://nodejs.org/dist/index.json | tr ',' '\n' | grep -o '"v22\.[0-9]*\.[0-9]*"' | head -1 | tr -d '"' || true)"
    ver="${ver:-v22.22.0}"
  fi
  dir="$HOME/.local/share/range-node/node-$ver-$os-$arch"
  if [ ! -x "$dir/bin/node" ]; then
    base="https://nodejs.org/dist/$ver"
    log "installing Node $ver ($os-$arch) into $dir (no sudo)"
    mkdir -p "$dir"
    curl -fsSL "$base/node-$ver-$os-$arch.tar.gz" | tar -xz -C "$dir" --strip-components=1 || die "Node download failed"
  fi
  export PATH="$dir/bin:$PATH"
}

if node_ok; then
  :
else
  if command -v node >/dev/null 2>&1; then
    log "system Node $(node -v) is older than 22.12"
  else
    log "Node is not installed"
  fi
  # an earlier run may have installed a local Node
  for d in "$HOME"/.local/share/range-node/*/bin; do
    [ -x "$d/node" ] && export PATH="$d:$PATH" && node_ok && break
  done
  node_ok || install_local_node
  node_ok || die "could not get Node >= 22.12"
fi
command -v npm >/dev/null 2>&1 || die "npm is missing next to node"
log "Node $(node -v), npm $(npm -v) ($(command -v node))"

# ---------------------------------------------------------------- dependencies (npm ci when the lockfile changed)
LOCK_STAMP="$STATE/package-lock.sha"
lock_sha="$( (command -v sha256sum >/dev/null && sha256sum package-lock.json || shasum -a 256 package-lock.json) | cut -d' ' -f1)"
if [ "${FORCE_INSTALL:-0}" = 1 ] || [ ! -d node_modules ] || [ -L node_modules ] || [ ! -x node_modules/.bin/vite ] \
   || [ "$(cat "$LOCK_STAMP" 2>/dev/null)" != "$lock_sha" ]; then
  log "installing dependencies (npm ci)"
  npm ci --no-audit --no-fund
  echo "$lock_sha" > "$LOCK_STAMP"
else
  log "dependencies up to date (set FORCE_INSTALL=1 to reinstall)"
fi

# ---------------------------------------------------------------- build
stop_server
if [ "$MODE" = prod ]; then
  log "building the production bundle (npm run build)"
  rm -rf .vercel/output
  npm run build > "$STATE/build.log" 2>&1 || { tail -30 "$STATE/build.log"; die "build failed (log: $STATE/build.log)"; }
  [ -f .vercel/output/nitro.json ] || die "build produced no .vercel/output"
  CMD=(npx vite preview --host 0.0.0.0 --port "$PORT" --strictPort)
else
  log "starting the dev server"
  CMD=(npx vite dev --host 0.0.0.0 --port "$PORT" --strictPort)
fi

# ---------------------------------------------------------------- serve
if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "[:.]${PORT}\$"; then
  die "port $PORT is already in use (pick another: PORT=... )"
fi
LOG="$STATE/server.log"
if [ "${DETACH:-1}" = 0 ]; then
  log "serving in the foreground (Ctrl-C stops it)"
  "${CMD[@]}" 2>&1 | tee "$LOG" &
  echo $! > "$PIDFILE"
  echo "$PORT" > "$STATE/server.port"
else
  nohup "${CMD[@]}" > "$LOG" 2>&1 &
  echo $! > "$PIDFILE"
  echo "$PORT" > "$STATE/server.port"
fi
ok=0
for _ in $(seq 1 120); do
  if curl -fsS -o /dev/null "http://127.0.0.1:$PORT/" 2>/dev/null; then ok=1; break; fi
  kill -0 "$(cat "$PIDFILE")" 2>/dev/null || break
  sleep 1
done
if [ "$ok" != 1 ]; then tail -30 "$LOG"; die "the server did not come up on port $PORT (log: $LOG)"; fi

lan_ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
[ -z "$lan_ip" ] && command -v ipconfig >/dev/null 2>&1 && lan_ip="$(ipconfig getifaddr en0 2>/dev/null || true)"
pub_ip="$(curl -fsS --max-time 4 https://api.ipify.org 2>/dev/null || true)"

links() {
  local base="$1"
  printf '    %-34s %s\n' "default (Hellas, Mars look nasa)" "$base/"
  printf '    %-34s %s\n' "Mars look classic" "$base/?marslook=classic"
  printf '    %-34s %s\n' "Mars look nasa_v2" "$base/?marslook=nasa_v2"
  printf '    %-34s %s\n' "woods_v2 (then click Underwood; car suv_v4)" "$base/?woodslook=woods_v2"
  printf '    %-34s %s\n' "woods_v2 + suv_v2" "$base/?woodslook=woods_v2&suvlook=suv_v2"
}
echo
log "viewer is up ($MODE, pid $(cat "$PIDFILE"), log $LOG)"
echo "  Local:   http://localhost:$PORT/"
[ -n "$lan_ip" ] && echo "  LAN:     http://$lan_ip:$PORT/"
[ -n "$pub_ip" ] && echo "  Public:  http://$pub_ip:$PORT/   (only if the Azure NSG / firewall allows inbound TCP $PORT)"
echo "  Links (open in a browser; the page starts on Hellas, click the \"Underwood\" tab for the woods):"
links "http://localhost:$PORT"
[ -n "$pub_ip" ] && { echo "  Same links on the public address:"; links "http://$pub_ip:$PORT"; }
cat <<MSG

  Reaching it from your own computer:
    - Azure: add an inbound NSG rule for TCP $PORT (portal: VM > Networking > Add inbound port rule), or
    - SSH tunnel (no NSG change):  ssh -L $PORT:localhost:$PORT <user>@<vm-address>
      then open http://localhost:$PORT/ on your computer.
  The VM only serves files; the 3D graphics are drawn by WebGL in your browser.
  Update to the latest $BRANCH:  bash scripts/launch-viewer.sh --update      Stop:  bash scripts/launch-viewer.sh --stop
MSG
if [ "${DETACH:-1}" = 0 ]; then wait; fi
