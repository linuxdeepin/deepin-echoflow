#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Hualet Wang
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "$0")/../.." && pwd)
tmp=$(mktemp -d)
desktop_pid=
cleanup() {
    if [[ -n "$desktop_pid" ]]; then
        kill "$desktop_pid" 2>/dev/null || true
        wait "$desktop_pid" 2>/dev/null || true
    fi
    rm -rf -- "$tmp"
}
trap cleanup EXIT
export PATH="$tmp:$PATH" TEST_LOG="$tmp/log" ECHOFLOW_DOCK_REGISTRATION_HELPER="$tmp/missing-dock-registration-helper" ECHOFLOW_SESSION_STOP_HELPER="$tmp/deepin-echoflow-session-stop"
unset DPKG_ROOT

cat > "$tmp/systemd-detect-virt" <<'SCRIPT'
#!/bin/sh
[ "${TEST_CHROOT:-0}" = 1 ]
SCRIPT
cat > "$tmp/dpkg-query" <<'SCRIPT'
#!/bin/sh
# Never migrate the host's conffile while testing a live-root invocation.
exit 1
SCRIPT
cat > "$tmp/loginctl" <<'SCRIPT'
#!/bin/sh
if [ "$1" = show-session ] && [ "$3" = -p ] && [ "$4" = State ]; then
    session_marker="$TEST_LOG.session_seen.$2"
    if [ ! -e "$session_marker" ]; then
        : > "$session_marker"
        printf 'active\n'
    else
        [ -z "${TEST_SESSION_WATCH_LEAK_MARKER:-}" ] || : > "$TEST_SESSION_WATCH_LEAK_MARKER"
        printf 'closing\n'
    fi
    exit 0
fi
if [ "$1" = list-sessions ]; then
    if [ "${TEST_HEADLESS:-0}" = 0 ]; then
        printf '%s\n' gone x11 duplicate greeter tty remote inactive root wayland
    fi
    exit 0
fi
[ "$1" = show-session ] || exit 1
uid=1001 class=user type=x11 active=yes remote=no
case "$2" in
    gone) exit 1 ;;
    x11|duplicate) ;;
    greeter) uid=1002 class=greeter ;;
    tty) uid=1003 type=tty ;;
    remote) uid=1004 remote=yes ;;
    inactive) uid=1005 active=no ;;
    root) uid=0 ;;
    wayland) uid=1006 type=wayland ;;
    live|different) uid=$TEST_UID ;;
    live-wayland) uid=$TEST_UID type=wayland ;;
    *) exit 1 ;;
esac
printf 'User=%s\nClass=%s\nType=%s\nActive=%s\nRemote=%s\n' "$uid" "$class" "$type" "$active" "$remote"
printf 'Display=:42\nLeader=%s\n' "${TEST_LEADER:-0}"
SCRIPT
cat > "$tmp/id" <<'SCRIPT'
#!/bin/sh
[ "$1" = -g ] && printf '2000\n'
SCRIPT
cat > "$tmp/getent" <<'SCRIPT'
#!/bin/sh
[ "$1" = passwd ] || exit 1
if [ "$#" -eq 1 ]; then
    printf 'testuser:x:1001:2000:Test User:%s:/bin/sh\n' "$TEST_USER_HOME"
else
    printf '%s:x:1001:2000:Test User:%s:/bin/sh\n' "$2" "$TEST_USER_HOME"
fi
SCRIPT
cat > "$tmp/setpriv" <<'SCRIPT'
#!/bin/sh
printf 'setpriv %s\n' "$*" | sed -E 's/deepin-echoflow-install-[0-9]+\.scope/deepin-echoflow-install-PID.scope/' >> "$TEST_LOG"
[ "$1" != "--reuid=${TEST_FAILED_UID:-}" ] || exit 1
case "$*" in
    */usr/bin/rm\ -f\ --\ *)
        for last do :; done
        /usr/bin/rm -f -- "$last"
        ;;
esac
SCRIPT
cat > "$tmp/systemd-run" <<'SCRIPT'
#!/bin/sh
exit 99
SCRIPT
cat > "$tmp/deb-systemd-invoke" <<'SCRIPT'
#!/bin/sh
printf 'deb-systemd-invoke %s\n' "$*" >> "$TEST_LOG"
SCRIPT
cat > "$tmp/systemctl" <<'SCRIPT'
#!/bin/sh
if [ "$1" = list-units ]; then
    if [ "${TEST_NO_USER_MANAGER:-0}" = 1 ]; then
        printf 'user@0.service loaded active running\n'
    else
        printf 'user@1001.service loaded active running\nuser@0.service loaded active running\n'
    fi
    exit 0
fi
printf 'systemctl %s\n' "$*" >> "$TEST_LOG"
SCRIPT
cat > "$tmp/pgrep" <<'SCRIPT'
#!/bin/sh
[ -n "${TEST_DDE_PID:-}" ] && printf '%s\n' "$TEST_DDE_PID"
SCRIPT
cat > "$tmp/busctl" <<'SCRIPT'
#!/bin/sh
printf 'Fcitx %s\n' "$8" >> "$TEST_LOG"
case "$8" in
    GetConnectionUnixProcessID) [ -n "${TEST_FCITX_PID:-}" ] && printf 'u %s\n' "$TEST_FCITX_PID" ;;
    NameHasOwner) [ "${TEST_BUS_FAILED:-0}" = 0 ] && printf 'b %s\n' "${TEST_HAS_OWNER:-true}" ;;
    CanRestart) [ "${TEST_CAN_RESTART_FAILED:-0}" = 0 ] && printf 'b %s\n' "${TEST_CAN_RESTART:-true}" ;;
    Restart) [ "${TEST_RESTART_FAILED:-0}" = 0 ] ;;
    *) exit 1 ;;
esac
SCRIPT
cat > "$tmp/deepin-echoflow-ui" <<'SCRIPT'
#!/bin/sh
printf 'UI DISPLAY=<%s> XAUTHORITY=<%s> WAYLAND_DISPLAY=<%s>\n' "${DISPLAY:-}" "${XAUTHORITY:-}" "${WAYLAND_DISPLAY:-}" >> "$TEST_LOG"
SCRIPT
cat > "$tmp/deepin-echoflow-session-stop" <<'SCRIPT'
#!/bin/sh
printf 'stop previous UI\n' >> "$TEST_LOG"
SCRIPT
cp "$ROOT/scripts/deepin-echoflow-session-start" "$tmp/"
cp "$ROOT/scripts/deepin-echoflow-clear-qml-cache" "$tmp/"
chmod +x "$tmp"/*
export TEST_USER_HOME="$tmp/user-home"
: > "$TEST_LOG"
mkdir -p "$TEST_USER_HOME/.config/autostart"
printf '[Desktop Entry]\n' > "$TEST_USER_HOME/.config/autostart/deepin-echoflow-autostart.desktop"
printf '[Desktop Entry]\n' > "$TEST_USER_HOME/.config/autostart/deepin-echoflow-ui-autostart.desktop"

expect_log() {
    diff -u <(printf '%s\n' "$@") "$TEST_LOG"
    : > "$TEST_LOG"
}

mkdir -p "$tmp/runtime"
run_isolated() {
    # Resolve the UID after env -i drops fakeroot's preload.
    env -i PATH="$PATH" TEST_LOG="$TEST_LOG" XDG_RUNTIME_DIR="$tmp/runtime" bash -c '
        export TEST_UID="$UID"
        exec env "$@"
    ' bash "$@"
}

preinst="$ROOT/debian/preinst"
postinst="$ROOT/debian/postinst"
prerm="$ROOT/debian/prerm"
launcher="$tmp/deepin-echoflow-session-start"
scope='setsid --fork systemd-cat --identifier=deepin-echoflow-install systemd-run --user --scope --collect --quiet --unit=deepin-echoflow-install-PID.scope --property=PartOf=graphical-session.target /usr/bin/deepin-echoflow-session-start --after-install'
autostart_home="$tmp/autostart-user"
mkdir -p "$autostart_home/.config/deepin/deepin-echoflow"
expected_scope() {
    printf 'setpriv --reuid=%s --regid=2000 --init-groups --reset-env env XDG_RUNTIME_DIR=/run/user/%s DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/%s/bus %s %s' "$1" "$1" "$1" "$scope" "$2"
}

sh "$preinst" upgrade 0.2.20
expect_log 'deb-systemd-invoke --user stop deepin-echoflow-install-*.scope' \
           'setpriv --reuid=1001 --regid=2000 --init-groups --reset-env '$tmp'/deepin-echoflow-session-stop'

sh "$postinst" configure
expect_log "$(expected_scope 1001 x11)" "$(expected_scope 1006 wayland)"

warning=$(TEST_FAILED_UID=1006 sh "$postinst" configure 2>&1)
[[ "$warning" == *'Could not start EchoFlow for desktop user 1006'* ]]
expect_log "$(expected_scope 1001 x11)" "$(expected_scope 1006 wayland)"

TEST_HEADLESS=1 sh "$postinst" configure
TEST_CHROOT=1 sh "$postinst" configure
DPKG_ROOT="$tmp/image" sh "$postinst" configure
sh "$postinst" abort-upgrade
TEST_CHROOT=1 sh "$prerm" remove
DPKG_ROOT="$tmp/image" sh "$prerm" remove
sh "$prerm" upgrade
[[ ! -e "$TEST_USER_HOME/.config/autostart/deepin-echoflow-autostart.desktop" ]] \
    || { echo 'upgrade left a legacy per-user autostart entry' >&2; exit 1; }
[[ ! -e "$TEST_USER_HOME/.config/autostart/deepin-echoflow-ui-autostart.desktop" ]] \
    || { echo 'upgrade kept the obsolete per-user UI autostart entry' >&2; exit 1; }
expect_log 'deb-systemd-invoke --user stop deepin-echoflow-install-*.scope' \
           'deb-systemd-invoke --user disable --now deepin-echoflow-dock-plugin.service' \
           'setpriv --reuid=1001 --regid=2000 --init-groups --reset-env /usr/bin/deepin-echoflow-session-stop' \
           'setpriv --reuid=1001 --regid=2000 --init-groups --reset-env /usr/bin/rm -f -- '$TEST_USER_HOME'/.config/autostart/deepin-echoflow-autostart.desktop' \
           'setpriv --reuid=1001 --regid=2000 --init-groups --reset-env /usr/bin/rm -f -- '$TEST_USER_HOME'/.config/autostart/deepin-echoflow-ui-autostart.desktop'
# Cleanup must not depend on a running user manager (logged-out user).
printf '[Desktop Entry]\n' > "$TEST_USER_HOME/.config/autostart/deepin-echoflow-autostart.desktop"
TEST_NO_USER_MANAGER=1 sh "$prerm" upgrade
[[ ! -e "$TEST_USER_HOME/.config/autostart/deepin-echoflow-autostart.desktop" ]] \
    || { echo 'upgrade left a logged-out user autostart entry' >&2; exit 1; }
expect_log 'deb-systemd-invoke --user stop deepin-echoflow-install-*.scope' \
           'deb-systemd-invoke --user disable --now deepin-echoflow-dock-plugin.service' \
           'setpriv --reuid=1001 --regid=2000 --init-groups --reset-env /usr/bin/rm -f -- '$TEST_USER_HOME'/.config/autostart/deepin-echoflow-autostart.desktop' \
           'setpriv --reuid=1001 --regid=2000 --init-groups --reset-env /usr/bin/rm -f -- '$TEST_USER_HOME'/.config/autostart/deepin-echoflow-ui-autostart.desktop'
printf '[Desktop Entry]\n' > "$TEST_USER_HOME/.config/autostart/deepin-echoflow-autostart.desktop"
printf '[Desktop Entry]\n' > "$TEST_USER_HOME/.config/autostart/deepin-echoflow-ui-autostart.desktop"

sh "$prerm" remove
[[ ! -e "$TEST_USER_HOME/.config/autostart/deepin-echoflow-autostart.desktop" ]] \
    || { echo 'per-user EchoFlow autostart entry was not removed' >&2; exit 1; }
expect_log 'deb-systemd-invoke --user stop deepin-echoflow-install-*.scope' \
           'deb-systemd-invoke --user disable --now deepin-echoflow-dock-plugin.service' \
           'setpriv --reuid=1001 --regid=2000 --init-groups --reset-env /usr/bin/deepin-echoflow-session-stop' \
           'deb-systemd-invoke --user stop deepin-echoflow.socket deepin-echoflow.service' \
           'setpriv --reuid=1001 --regid=2000 --init-groups --reset-env /usr/bin/rm -f -- '$TEST_USER_HOME'/.config/autostart/deepin-echoflow-autostart.desktop' \
           'setpriv --reuid=1001 --regid=2000 --init-groups --reset-env /usr/bin/rm -f -- '$TEST_USER_HOME'/.config/autostart/deepin-echoflow-ui-autostart.desktop'
[[ ! -e "$TEST_USER_HOME/.config/autostart/deepin-echoflow-ui-autostart.desktop" ]] \
    || { echo 'package removal left the Dock-managed UI autostart entry' >&2; exit 1; }

cache_home="$tmp/user-cache"
qml_cache="$cache_home/deepin/deepin-echoflow-ui"
mkdir -p "$qml_cache"
printf stale > "$qml_cache/stale.qmlc"
env -i DISPLAY=:42 XAUTHORITY="$tmp/path with spaces" XDG_SESSION_ID=live \
    XDG_CACHE_HOME="$cache_home" /usr/bin/sleep 60 &
desktop_pid=$!
for ((attempt = 0; attempt < 50; ++attempt)); do
    if [[ $(readlink "/proc/$desktop_pid/exe") == /usr/bin/sleep ]]; then break; fi
    sleep 0.01
done

reload='systemctl --user daemon-reload'
start='systemctl --user start deepin-echoflow.socket'
dock_group_check='systemctl --user is-active --quiet dde-tray-loader@subprojectTrayPlugins.service'
dock_group='systemctl --user restart dde-tray-loader@subprojectTrayPlugins.service'
clear='systemctl --user unset-environment WAYLAND_DISPLAY QT_QPA_PLATFORM'
import='systemctl --user import-environment XDG_RUNTIME_DIR DISPLAY XAUTHORITY XDG_SESSION_ID XDG_SESSION_TYPE XDG_CACHE_HOME'
resume='systemctl --user try-restart deepin-echoflow.service'
prefix=('Fcitx GetConnectionUnixProcessID' "$reload" "$clear" "$import" "$start" "$dock_group_check" "$dock_group" 'stop previous UI' "$resume" 'Fcitx NameHasOwner')
ui="UI DISPLAY=<:42> XAUTHORITY=<$tmp/path with spaces> WAYLAND_DISPLAY=<>"
run_isolated TEST_FCITX_PID="$desktop_pid" "$launcher" --after-install live
expect_log "${prefix[@]}" 'Fcitx CanRestart' 'Fcitx Restart' "$ui"
[[ ! -e "$qml_cache" ]]

warning=$(run_isolated TEST_DDE_PID="$desktop_pid" TEST_CAN_RESTART=false "$launcher" --after-install live 2>&1)
[[ "$warning" == *'does not support self-restart'* && "$warning" != *'-rd'* ]]
expect_log "${prefix[@]}" 'Fcitx CanRestart' "$ui"

warning=$(run_isolated TEST_LEADER="$desktop_pid" TEST_RESTART_FAILED=1 "$launcher" --after-install live 2>&1)
[[ "$warning" == *'Could not request a Fcitx5 restart'* ]]
expect_log "${prefix[@]}" 'Fcitx CanRestart' 'Fcitx Restart' "$ui"

warning=$(run_isolated TEST_LEADER="$desktop_pid" TEST_HAS_OWNER=false DISPLAY=:999 WAYLAND_DISPLAY=stale "$launcher" --after-install live 2>&1)
[[ "$warning" == *'Fcitx5 is not running'* ]]
expect_log "${prefix[@]}" "$ui"

warning=$(run_isolated TEST_LEADER="$desktop_pid" TEST_CAN_RESTART_FAILED=1 "$launcher" --after-install live 2>&1)
[[ "$warning" == *'Could not request a Fcitx5 restart'* && "$warning" != *'does not support self-restart'* ]]
expect_log "${prefix[@]}" 'Fcitx CanRestart' "$ui"

warning=$(run_isolated TEST_LEADER="$desktop_pid" TEST_BUS_FAILED=1 "$launcher" --after-install live 2>&1)
[[ "$warning" == *'Could not check whether Fcitx5 is running'* ]]
expect_log "${prefix[@]}" "$ui"

warning=$(run_isolated TEST_FCITX_PID="$desktop_pid" DISPLAY=:999 "$launcher" --after-install different 2>&1)
[[ "$warning" == *'No graphical environment'* ]]
expect_log 'Fcitx GetConnectionUnixProcessID'

kill "$desktop_pid"
wait "$desktop_pid" || true
wayland_socket="$tmp/wayland-0"
env -i WAYLAND_DISPLAY="$wayland_socket" XDG_SESSION_ID=live-wayland /usr/bin/python3 -c '
import os
import socket
import time

with socket.socket(socket.AF_UNIX) as compositor:
    compositor.bind(os.environ["WAYLAND_DISPLAY"])
    time.sleep(60)
' &
desktop_pid=$!
for ((attempt = 0; attempt < 50; ++attempt)); do
    if [[ -S "$wayland_socket" ]]; then break; fi
    sleep 0.01
done
run_isolated TEST_FCITX_PID="$desktop_pid" "$launcher" --after-install live-wayland
expect_log 'Fcitx GetConnectionUnixProcessID' "$reload" \
           'systemctl --user unset-environment DISPLAY XAUTHORITY QT_QPA_PLATFORM' \
           'systemctl --user import-environment XDG_RUNTIME_DIR WAYLAND_DISPLAY XDG_SESSION_ID XDG_SESSION_TYPE' \
           "$start" "$dock_group_check" "$dock_group" 'stop previous UI' "$resume" 'Fcitx NameHasOwner' 'Fcitx CanRestart' 'Fcitx Restart' \
           "UI DISPLAY=<> XAUTHORITY=<> WAYLAND_DISPLAY=<$wayland_socket>"

cat > "$tmp/deepin-echoflow-ui" <<'SCRIPT'
#!/bin/sh
printf 'UI started\n' >> "$TEST_LOG"
trap 'printf "UI stopped on TERM\\n" >> "$TEST_LOG"; exit 0' TERM
while :; do sleep 0.05; done
SCRIPT
chmod +x "$tmp/deepin-echoflow-ui"
run_isolated XDG_SESSION_ID=closing-session "$launcher"
expect_log 'systemctl --user import-environment XDG_RUNTIME_DIR XDG_SESSION_ID' \
           "$start" 'UI started' 'UI stopped on TERM'

cat > "$tmp/deepin-echoflow-ui" <<'SCRIPT'
#!/bin/sh
printf 'UI DISPLAY=<%s> XAUTHORITY=<%s> WAYLAND_DISPLAY=<%s>\n' "${DISPLAY:-}" "${XAUTHORITY:-}" "${WAYLAND_DISPLAY:-}" >> "$TEST_LOG"
SCRIPT
chmod +x "$tmp/deepin-echoflow-ui"
run_isolated DISPLAY=:0 "$launcher"
expect_log 'systemctl --user import-environment XDG_RUNTIME_DIR DISPLAY' "$start" 'UI DISPLAY=<:0> XAUTHORITY=<> WAYLAND_DISPLAY=<>'

run_isolated TEST_SESSION_WATCH_LEAK_MARKER="$tmp/watcher-leaked" XDG_SESSION_ID=normal-exit "$launcher"
expect_log 'systemctl --user import-environment XDG_RUNTIME_DIR XDG_SESSION_ID' "$start" \
           'UI DISPLAY=<> XAUTHORITY=<> WAYLAND_DISPLAY=<>'
sleep 1.2
[[ ! -e "$tmp/watcher-leaked" ]]

# A second autostart/after-install supervisor must not spawn another UI host.
cat > "$tmp/deepin-echoflow-ui" <<'SCRIPT'
#!/bin/sh
if [ -e "/proc/$$/fd/9" ]; then
    printf 'UI inherited supervisor lock\n' >> "$TEST_LOG"
fi
printf 'UI supervisor started\n' >> "$TEST_LOG"
trap 'printf "UI supervisor stopped\n" >> "$TEST_LOG"; exit 0' TERM
while :; do sleep 0.05; done
SCRIPT
chmod +x "$tmp/deepin-echoflow-ui"
lock_runtime="$tmp/runtime-lock"
mkdir -p "$lock_runtime"
: > "$TEST_LOG"
env -i PATH="$PATH" TEST_LOG="$TEST_LOG" HOME="$autostart_home" \
    XDG_RUNTIME_DIR="$lock_runtime" "$launcher" &
supervisor_pid=$!
for ((attempt = 0; attempt < 100; ++attempt)); do
    grep -qFx 'UI supervisor started' "$TEST_LOG" && break
    sleep 0.02
done
grep -qFx 'UI supervisor started' "$TEST_LOG" || { echo 'first autostart did not launch UI' >&2; exit 1; }
! grep -qFx 'UI inherited supervisor lock' "$TEST_LOG" \
    || { echo 'UI child inherited the supervisor flock descriptor' >&2; exit 1; }
env -i PATH="$PATH" TEST_LOG="$TEST_LOG" HOME="$autostart_home" \
    XDG_RUNTIME_DIR="$lock_runtime" "$launcher"
[[ $(grep -cFx 'UI supervisor started' "$TEST_LOG") -eq 1 ]] \
    || { echo 'duplicate session-start launched a second UI host' >&2; exit 1; }
kill -TERM "$supervisor_pid" 2>/dev/null || true
wait "$supervisor_pid" 2>/dev/null || true
[[ $(grep -cFx 'UI supervisor started' "$TEST_LOG") -eq 1 ]]

mkdir -p "$autostart_home/.config/deepin/deepin-echoflow"
printf '0\n' > "$autostart_home/.config/deepin/deepin-echoflow/feature-enabled"
: > "$TEST_LOG"
env -i PATH="$PATH" TEST_LOG="$TEST_LOG" HOME="$autostart_home" \
    XDG_RUNTIME_DIR="$lock_runtime" "$launcher"
expect_log 'systemctl --user import-environment XDG_RUNTIME_DIR' "$start"

echo 'ok   - session autostart keeps the service socket active while Dock hides the UI'
