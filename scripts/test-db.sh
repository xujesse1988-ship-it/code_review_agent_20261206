#!/usr/bin/env bash
# PostgreSQL 16 for smash_mate's tests, run from Ubuntu's packages unpacked under the
# home directory: no sudo, no Docker. Stands in for docker-compose's `postgres-test`
# service (port 5433, user smashmate, password smashmate_test, database smashmate_test).
#
#   scripts/test-db.sh init     # download + unpack packages, create the cluster and database
#   scripts/test-db.sh start    # start the server (not started at boot: run this after a reboot)
#   scripts/test-db.sh stop
#   scripts/test-db.sh status
#   scripts/test-db.sh psql     # open psql on smashmate_test
set -euo pipefail

PGHOME="${PGHOME:-$HOME/.local/pg16}"
ROOT="$PGHOME/root"
BIN="$ROOT/usr/lib/postgresql/16/bin"
DATA="$PGHOME/data"
RUN="$PGHOME/run"
LOG="$RUN/postgres.log"
PORT=5433
DB_USER=smashmate
DB_PASSWORD=smashmate_test   # same public test value as smash_mate's package.json scripts
DB_NAME=smashmate_test
PACKAGES=(postgresql-16 postgresql-client-16 libpq5)

export LD_LIBRARY_PATH="$ROOT/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

unpack() {
  [[ -x "$BIN/postgres" ]] && return
  mkdir -p "$PGHOME/debs" "$ROOT"
  (cd "$PGHOME/debs" && apt-get download "${PACKAGES[@]}")
  for deb in "$PGHOME"/debs/*.deb; do dpkg-deb -x "$deb" "$ROOT"; done
}

running() { "$BIN/pg_ctl" -D "$DATA" status >/dev/null 2>&1; }

start() {
  if running; then echo "already running on port $PORT"; return; fi
  mkdir -p "$RUN"
  # setsid: the server must not belong to the calling shell's session, or it dies with it.
  setsid "$BIN/pg_ctl" -D "$DATA" -l "$LOG" -w -t 60 start >/dev/null
  echo "started on port $PORT (log: $LOG)"
}

case "${1:-status}" in
  init)
    unpack
    if [[ -d "$DATA" ]]; then echo "cluster already exists at $DATA"; else
      mkdir -p "$RUN"
      "$BIN/initdb" -D "$DATA" -U "$DB_USER" --pwfile=<(printf '%s\n' "$DB_PASSWORD") \
        --auth-local=trust --auth-host=scram-sha-256 --encoding=UTF8 --locale=C.UTF-8 >/dev/null
      cat >>"$DATA/postgresql.conf" <<EOF

# --- test-db.sh ---
port = $PORT
listen_addresses = 'localhost'
unix_socket_directories = '$RUN'
jit = off                     # the JIT module needs libllvm17, which is not installed
EOF
      echo "cluster created at $DATA"
    fi
    start
    if ! "$BIN/psql" -h "$RUN" -p "$PORT" -U "$DB_USER" -d postgres -tAc \
        "SELECT 1 FROM pg_database WHERE datname = '$DB_NAME'" | grep -q 1; then
      "$BIN/createdb" -h "$RUN" -p "$PORT" -U "$DB_USER" "$DB_NAME"
      echo "database $DB_NAME created"
    fi
    ;;
  start) start ;;
  stop) running && "$BIN/pg_ctl" -D "$DATA" -m fast -w stop || echo "not running" ;;
  status)
    if running; then
      echo "running: postgresql://$DB_USER:$DB_PASSWORD@localhost:$PORT/$DB_NAME?schema=public"
    else
      echo "not running (scripts/test-db.sh start)"; exit 1
    fi
    ;;
  psql) exec "$BIN/psql" -h "$RUN" -p "$PORT" -U "$DB_USER" -d "$DB_NAME" ;;
  *) echo "usage: $0 {init|start|stop|status|psql}" >&2; exit 2 ;;
esac
