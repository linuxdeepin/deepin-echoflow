#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Hualet Wang
# SPDX-License-Identifier: GPL-3.0-or-later
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
pass=0
fail=0

assert_contains() {
  local file="$1"
  local needle="$2"
  local description="$3"
  if grep -qF -- "$needle" "$file"; then
    echo "ok   - $description"
    pass=$((pass + 1))
  else
    echo "FAIL - $description ($file missing: $needle)"
    fail=$((fail + 1))
  fi
}

assert_absent() {
  local file="$1"
  local needle="$2"
  local description="$3"
  if grep -qF -- "$needle" "$file"; then
    echo "FAIL - $description ($file should not contain: $needle)"
    fail=$((fail + 1))
  else
    echo "ok   - $description"
    pass=$((pass + 1))
  fi
}

assert_before() {
  local file="$1"
  local first="$2"
  local second="$3"
  local description="$4"
  local first_line second_line
  first_line="$(grep -nF -m1 -- "$first" "$file" | cut -d: -f1)"
  second_line="$(grep -nF -m1 -- "$second" "$file" | cut -d: -f1)"
  if [[ -n "$first_line" && -n "$second_line" && "$first_line" -lt "$second_line" ]]; then
    echo "ok   - $description"
    pass=$((pass + 1))
  else
    echo "FAIL - $description ($first must appear before $second in $file)"
    fail=$((fail + 1))
  fi
}

assert_count() {
  local file="$1"
  local needle="$2"
  local expected="$3"
  local description="$4"
  local actual
  actual="$(grep -cF -- "$needle" "$file")"
  if [[ "$actual" -eq "$expected" ]]; then
    echo "ok   - $description"
    pass=$((pass + 1))
  else
    echo "FAIL - $description ($file has $actual occurrences of $needle, expected $expected)"
    fail=$((fail + 1))
  fi
}

assert_absent "$ROOT/scripts/install-user.sh" "uv venv" "install-user.sh has no uv venv"
assert_absent "$ROOT/scripts/install-user.sh" "uv pip" "install-user.sh has no uv pip"
assert_absent "$ROOT/scripts/install-user.sh" "llama" "install-user.sh has no llama"
assert_absent "$ROOT/scripts/install-user.sh" "asr_runner" "install-user.sh has no asr_runner key"
assert_absent "$ROOT/scripts/install-user.sh" "asr_project_dir" "install-user.sh has no asr_project_dir key"
assert_contains "$ROOT/scripts/install-user.sh" 'cmake -S "$ROOT_DIR"' "install-user.sh configures root CMake"
assert_contains "$ROOT/scripts/install-user.sh" 'cmake --install "$BUILD_DIR"' "install-user.sh installs root build"
assert_contains "$ROOT/scripts/install-user.sh" '$BUILD_DIR/systemd/user/deepin-echoflow.service' "install-user.sh installs configured service unit"
assert_contains "$ROOT/scripts/install-user.sh" '$BUILD_DIR/systemd/user/deepin-echoflow.socket' "install-user.sh installs activation socket unit"
assert_contains "$ROOT/scripts/install-user.sh" '$PREFIX/share/applications/deepin-echoflow.desktop' "user upgrade removes the obsolete application launcher"
assert_contains "$ROOT/scripts/install-user.sh" '$AUTOSTART_DIR/deepin-echoflow-autostart.desktop' "user upgrade removes an old per-user desktop override"
assert_absent "$ROOT/scripts/install-user.sh" 'install -m 0644 "$BUILD_DIR/deepin-echoflow-autostart.desktop" "$AUTOSTART_DIR/deepin-echoflow-autostart.desktop"' "user install does not create a per-user autostart desktop file"
assert_contains "$ROOT/scripts/install-user.sh" 'systemctl --user disable --now deepin-echoflow.service' "install-user.sh disables the legacy eager service"
assert_contains "$ROOT/scripts/install-user.sh" 'systemctl --user stop deepin-echoflow.socket' "install-user.sh stops activation during upgrade"
assert_before "$ROOT/scripts/install-user.sh" 'scripts/deepin-echoflow-session-stop' 'cmake --install' "install stops the autostart UI before replacing binaries"
assert_before "$ROOT/scripts/install-user.sh" 'scripts/deepin-echoflow-clear-qml-cache' 'cmake --install' "user install clears the app QML cache before replacement"
assert_before "$ROOT/scripts/uninstall-user.sh" 'scripts/deepin-echoflow-session-stop' 'rm -f "$PREFIX/bin/deepin-echoflow-ui"' "uninstall stops the autostart UI before removing binaries"
assert_contains "$ROOT/scripts/install-user.sh" 'deepin-echoflow-session-start' "started install uses the session launcher"
assert_contains "$ROOT/scripts/install-user.sh" '-DECHOFLOW_INSTALL_DOCK_PLUGIN=OFF' "user-prefix install does not claim the system tray-loader group"
assert_absent "$ROOT/scripts/install-user.sh" 'systemctl --user enable --now' "install-user.sh does not leave running services on old binaries"
assert_before "$ROOT/scripts/install-user.sh" 'if [[ "$START_SERVICES" == "1" ]]' 'deepin-echoflow-session-start' "service startup is guarded by START_SERVICES"
assert_absent "$ROOT/src/systemd/user/deepin-echoflow.service.in" 'WantedBy=default.target' "service is not started before the desktop session launcher"

assert_absent "$ROOT/CMakeLists.txt" "qwen-asr-runtime" "top-level no longer builds qwen-asr-runtime"
assert_contains "$ROOT/CMakeLists.txt" 'set(ECHOFLOW_CPU_TARGET "native" CACHE STRING' "CMake exposes the CPU target"
assert_contains "$ROOT/CMakeLists.txt" 'x86-64-v3 requires an amd64 build host' "CMake rejects x86-64-v3 on non-amd64"
assert_contains "$ROOT/CMakeLists.txt" 'GGML_CPU_ALL_VARIANTS ON CACHE BOOL "" FORCE' "runtime CPU target builds CPU variants"
assert_contains "$ROOT/CMakeLists.txt" 'GGML_CPU_X86_BASELINE_AVX ON CACHE BOOL "" FORCE' "runtime CPU target enables the SSE4.2+AVX intermediate backend"
assert_contains "$ROOT/third_party/crispasr/ggml/src/CMakeLists.txt" 'ggml_add_cpu_backend_variant(sandybridge SSE42 AVX)' "runtime CPU target builds a runtime-dispatched SSE4.2+AVX backend"
assert_contains "$ROOT/CMakeLists.txt" 'GGML_CPU_X86_BASELINE_V3 OFF CACHE BOOL "" FORCE' "runtime CPU target builds the v3 backend alongside AVX"
assert_absent "$ROOT/CMakeLists.txt" 'elseif(ECHOFLOW_CPU_TARGET STREQUAL "native")' "native CPU target keeps ggml defaults unchanged"
assert_contains "$ROOT/third_party/crispasr/ggml/src/CMakeLists.txt" 'ggml_add_cpu_backend_variant(x86-64-v3' "runtime CPU target builds an x86-64-v3 backend"
assert_contains "$ROOT/third_party/crispasr/ggml/src/ggml-cpu/arch/x86/cpu-feats.cpp" 'is.BMI1()' "x86-64-v3 backend checks its complete feature set"
assert_contains "$ROOT/CMakeLists.txt" 'GGML_BACKEND_DL ON CACHE BOOL "" FORCE' "runtime CPU target enables backend loading"
assert_contains "$ROOT/CMakeLists.txt" 'install(TARGETS ggml ggml-base' "runtime CPU target installs shared ggml core"
assert_contains "$ROOT/CMakeLists.txt" 'install(TARGETS "${_backend}"' "runtime CPU target installs selected CPU backend modules"
assert_contains "$ROOT/third_party/crispasr/CMakeLists.txt" 'set(BUILD_SHARED_LIBS ON)' "runtime backend modules use shared ggml libraries"
assert_contains "$ROOT/third_party/crispasr/CMakeLists.txt" 'set(BUILD_SHARED_LIBS "${_crispasr_saved_build_shared_libs}")' "CrispASR restores static linkage after ggml configuration"
assert_contains "$ROOT/CMakeLists.txt" 'set(GGML_NATIVE OFF CACHE BOOL "" FORCE)' "portable target disables GGML native tuning"
assert_contains "$ROOT/CMakeLists.txt" 'set(GGML_AVX2 ON CACHE BOOL "" FORCE)' "portable target enables AVX2"
assert_contains "$ROOT/CMakeLists.txt" 'set(GGML_FMA ON CACHE BOOL "" FORCE)' "portable target enables FMA"
assert_contains "$ROOT/CMakeLists.txt" 'set(GGML_F16C ON CACHE BOOL "" FORCE)' "portable target enables F16C"
assert_contains "$ROOT/CMakeLists.txt" 'check_c_source_compiles(' "CMake probes the toolchain before enabling RISC-V vector kernels"
assert_contains "$ROOT/CMakeLists.txt" 'set(GGML_RVV OFF CACHE BOOL "" FORCE)' "CMake disables RISC-V vector kernels the toolchain cannot compile"
assert_contains "$ROOT/CMakeLists.txt" 'set(CRISPASR_OPUS OFF CACHE BOOL "" FORCE)' "deepin-echoflow disables unused CrispASR Opus decoding"
assert_contains "$ROOT/CMakeLists.txt" 'list(FILTER _crispasr_sources INCLUDE REGEX "(^|/)(crispasr|crispasr_c_api)\\.cpp$")' "deepin-echoflow only compiles the required CrispASR session sources"
assert_contains "$ROOT/CMakeLists.txt" 'list(FILTER _crispasr_links INCLUDE REGEX "${_crispasr_link_allowlist}")' "deepin-echoflow links only allowlisted CrispASR dependencies"
assert_contains "$ROOT/CMakeLists.txt" 'list(FILTER _crispasr_interface_links INCLUDE REGEX "${_crispasr_link_allowlist}")' "deepin-echoflow filters transitive CrispASR link dependencies"
assert_contains "$ROOT/CMakeLists.txt" 'set(CRISPASR_NO_C2PA_NATIVE ON CACHE BOOL "" FORCE)' "deepin-echoflow skips the unused CrispASR C2PA signer"
assert_absent "$ROOT/CMakeLists.txt" 'file(WRITE "${_crispasr_cmakelists}"' "CMake configure does not rewrite CrispASR sources"
assert_absent "$ROOT/src/service/CMakeLists.txt" "qwen_asr" "service no longer links qwen_asr"
assert_contains "$ROOT/CMakeLists.txt" "add_subdirectory(src/fcitx-addon)" "top-level builds fcitx-addon"
assert_contains "$ROOT/CMakeLists.txt" "add_subdirectory(src/ui-host)" "top-level builds ui-host"
assert_contains "$ROOT/CMakeLists.txt" 'DESTINATION "lib/systemd/user"' "top-level installs systemd user units in systemd search path"
assert_contains "$ROOT/src/systemd/user/deepin-echoflow.service.in" "@CMAKE_INSTALL_FULL_BINDIR@/deepin-echoflow-service" "service unit uses configured service path"
assert_contains "$ROOT/src/systemd/user/deepin-echoflow.socket.in" 'ListenDatagram=%t/deepin-echoflow-wakeup.sock' "activation socket listens on the user runtime directory"
assert_absent "$ROOT/CMakeLists.txt" 'deepin-echoflow-autostart.desktop' "Dock lifecycle replaces desktop autostart"
assert_contains "$ROOT/src/ui-host/org.deepin.EchoFlow.UI.service.in" 'Name=org.deepin.EchoFlow.UI' "UI is registered as an activatable session D-Bus service"
assert_contains "$ROOT/src/ui-host/main.cpp" 'sessionBus.registerService(QStringLiteral("org.deepin.EchoFlow.UI"))' "UI owns the session D-Bus name"
assert_contains "$ROOT/src/dock-plugin/echoflowdockplugin.cpp" 'callUiMethod(QStringLiteral("Quit"), false)' "hiding the Dock plugin requests UI shutdown without activating it"
assert_contains "$ROOT/CMakeLists.txt" 'dbus-1/services' "CMake installs the session-bus activation service"
assert_contains "$ROOT/scripts/deepin-echoflow-session-start" 'systemctl --user import-environment' "session launcher imports desktop environment into systemd"
assert_contains "$ROOT/scripts/deepin-echoflow-session-start" 'flock -n 9' "session launcher prevents duplicate UI supervisors"
assert_contains "$ROOT/scripts/deepin-echoflow-session-start" '"$ui" 9>&- &' "UI child does not retain the supervisor lock"
assert_contains "$ROOT/scripts/deepin-echoflow-session-start" 'watch_session "$$" 9>&- &' "session watcher does not retain the supervisor lock"
assert_absent "$ROOT/scripts/deepin-echoflow-session-start" 'onboarding_is_complete' "session launcher always starts UI regardless of onboarding"
assert_contains "$ROOT/scripts/deepin-echoflow-session-start" 'systemctl --user start deepin-echoflow.socket' "session launcher starts the activation socket"
assert_contains "$ROOT/scripts/deepin-echoflow-session-start" 'systemctl --user restart dde-tray-loader@subprojectTrayPlugins.service' "package install reloads the dde-shell-owned plugin group"
assert_contains "$ROOT/src/dock-plugin/dock-registration-main.cpp" 'subprojectTrayPlugins' "package registration updates the standard DDE loader group"
assert_contains "$ROOT/debian/postinst" '--register' "package install registers the plugin for local users"
assert_contains "$ROOT/debian/prerm" '--unregister' "package removal unregisters the plugin before unloading it"
assert_contains "$ROOT/debian/prerm" '/usr/bin/deepin-echoflow-session-stop' "package upgrade stops old UI supervisors before replacing the UI binary"
assert_contains "$ROOT/debian/preinst" '/usr/bin/deepin-echoflow-session-stop' "first upgrade stops old UI before unpack replaces its executable"
assert_contains "$ROOT/debian/prerm" 'dde-tray-loader@subprojectTrayPlugins.service' "package removal reloads dde-shell's standard plugin group"
assert_contains "$ROOT/debian/prerm" 'systemctl --user is-active --quiet' "package removal does not start an inactive dde-shell plugin group"
assert_contains "$ROOT/src/dock-plugin/CMakeLists.txt" 'lib/dde-dock/plugins' "Dock plugin installs into the dde-shell-scanned directory"
assert_contains "$ROOT/scripts/deepin-echoflow-session-start" 'is-active --quiet deepin-echoflow.service' "settings restart is guarded by service activity"
assert_contains "$ROOT/scripts/deepin-echoflow-session-start" 'while :' "session launcher restarts the UI after a crash"
assert_before "$ROOT/scripts/deepin-echoflow-session-start" 'deepin-echoflow-session-stop' 'deepin-echoflow-clear-qml-cache' "package upgrade stops UI before clearing its QML cache"
assert_contains "$ROOT/src/ui-host/OnboardingSetupController.cpp" 'Dock plugin owns UI startup and D-Bus activation' "onboarding relies on Dock-controlled UI activation"
assert_contains "$ROOT/src/qml/Onboarding.qml" 'objectName: "shortcutSelectorCard"' "onboarding shortcut selector has a styled card surface"
assert_contains "$ROOT/src/qml/Onboarding.qml" 'objectName: "shortcutSelectorBottomShadow"' "onboarding shortcut selector has the model-page bottom shadow"
assert_contains "$ROOT/src/qml/Onboarding.qml" 'Qt.rgba(0, 0, 0, 0.05)' "onboarding shortcut selector uses the fixed light bottom shadow"
assert_contains "$ROOT/src/qml/Onboarding.qml" 'color: Qt.rgba(1, 1, 1, 0.84)' "onboarding shortcut selector matches the model-page card surface"
assert_absent "$ROOT/src/qml/Onboarding.qml" 'root.dark' "onboarding keeps its fixed light theme for now"
assert_absent "$ROOT/src/qml/Onboarding.qml" 'D.ApplicationHelper.DarkType' "onboarding does not subscribe to system dark theme"
assert_contains "$ROOT/scripts/run.sh" 'systemd-socket-activate --datagram' "run.sh uses socket activation for the service"
assert_contains "$ROOT/scripts/run.sh" 'while :; do' "run.sh recreates the activation listener after service exit"
assert_contains "$ROOT/scripts/run.sh" 'systemctl --user is-active --quiet deepin-echoflow.socket' "run.sh avoids conflicting with the installed socket"
assert_before "$ROOT/src/fcitx-addon/deepin-echoflow.cpp" 'std::string runUserDir' 'if (const char *runtime' "addon follows the systemd runtime directory first"
assert_before "$ROOT/src/ui-host/main.cpp" 'std::string runUserDir' 'if (const char *runtime' "UI follows the systemd runtime directory first"
assert_before "$ROOT/src/service/Config.cpp" 'fs::path userRuntime' 'const char* xdg' "service follows the systemd runtime directory first"

assert_contains "$ROOT/src/service/CrispAsrEngine.h" 'IAsrEngine' "CrispAsrEngine implements IAsrEngine"
assert_absent "$ROOT/src/service/Server.cpp" 'qwen_asr' "Server does not touch qwen-asr"
assert_absent "$ROOT/src/service/VoiceSession.cpp" 'qwen_asr' "VoiceSession does not touch qwen-asr"
for verb in FOCUS CARET BLUR CTRL_DOWN TYPED CANCEL STATUS START STOP; do
  assert_contains "$ROOT/src/service/VoiceSession.cpp" "$verb" "verb $verb handled"
done
assert_contains "$ROOT/src/service/Server.cpp" '"STATUS"' "Server allows STATUS command"
for verb in CARET START STOP START_KEY_HOLD START_HANDS_FREE STOP_KEY START_MOUSE STOP_MOUSE CANCEL_MOUSE; do
  assert_contains "$ROOT/src/service/Server.cpp" "\"$verb\"" "Server allows $verb command"
done
assert_contains "$ROOT/src/fcitx-addon/deepin-echoflow.cpp" 'sendControlCommand(command + std::to_string(request), true)' "keyboard start uses the activation socket"
assert_contains "$ROOT/src/fcitx-addon/deepin-echoflow.cpp" 'sendControlCommand("STOP_KEY " + std::to_string(holdRequest_), true)' "hold release follows start on the activation socket"

assert_script_absent() {
  if [[ ! -e "$ROOT/scripts/setup-qwen-asr-0.6b.sh" ]]; then
    echo "ok   - setup script removed"
    pass=$((pass + 1))
  else
    echo "FAIL - setup script should be removed ($ROOT/scripts/setup-qwen-asr-0.6b.sh still exists)"
    fail=$((fail + 1))
  fi
}
assert_script_absent

assert_contains "$ROOT/src/ui-host/settings-schema.json" "modeldownload" "settings schema has modeldownload widget type"
assert_contains "$ROOT/src/ui-host/settings-schema.json" "download_0.6b" "settings schema has 0.6B download row key"
assert_contains "$ROOT/src/ui-host/settings-schema.json" "download_1.7b" "settings schema has 1.7B download row key"
assert_contains "$ROOT/src/ui-host/settings-schema.json" "Qwen3-ASR-0.6B" "settings schema lists 0.6B model row"
assert_contains "$ROOT/src/ui-host/settings-schema.json" "Qwen3-ASR-1.7B" "settings schema lists 1.7B model row"
assert_contains "$ROOT/src/ui-host/settings-schema.json" "hf-mirror" "settings schema has hf-mirror download source"
assert_absent "$ROOT/src/ui-host/settings-schema.json" "model_dir" "settings schema has no model_dir option"
assert_absent "$ROOT/scripts/install-user.sh" "model_dir" "install-user.sh writes no model_dir"
assert_contains "$ROOT/src/ui-host/SettingsViewModel.cpp" "modelAction" "Settings view model exposes model download actions"
assert_contains "$ROOT/src/service/ModelCatalog.h" "cstr/qwen3-asr-1.7b-GGUF" "ModelCatalog knows the 1.7B GGUF repo"

assert_absent "$ROOT/src/ui-host/settings-schema.json" "asr_runner" "settings schema drops asr_runner"
assert_absent "$ROOT/src/ui-host/settings-schema.json" "asr_project_dir" "settings schema drops asr_project_dir"
assert_absent "$ROOT/src/ui-host/settings-schema.json" "Qwen3-ASR-GGUF" "settings schema has no GGUF default"
assert_absent "$ROOT/src/ui-host/settings-schema.json" '"prompt"' "settings schema hides prompt option"
assert_contains "$ROOT/src/ui-host/settings-schema.json" "punctuation_mode" "settings schema exposes punctuation mode"
assert_contains "$ROOT/src/ui-host/settings-schema.json" "english_number_spacing" "settings schema exposes English and number spacing"
assert_absent "$ROOT/src/ui-host/settings-schema.json" '"key": "fcitx"' "settings schema hides the Fcitx group"
assert_absent "$ROOT/src/ui-host/settings-schema.json" '"key": "fcitx_commit"' "settings schema hides the Fcitx commit toggle"
assert_absent "$ROOT/src/service/Config.cpp" 'advanced.fcitx.fcitx_commit' "service ignores the removed toggle in legacy configurations"
assert_absent "$ROOT/scripts/install-user.sh" 'advanced.fcitx.fcitx_commit' "new installs omit the removed toggle"
assert_contains "$ROOT/src/ui-host/settings-schema.json" "qwen3-asr-0.6b" "settings schema points at safetensors dir"
assert_contains "$ROOT/src/ui-host/settings-schema.json" "stream_transcription" "settings schema has stream transcription switch"
assert_contains "$ROOT/src/ui-host/settings-schema.json" "save_live_debug_audio" "settings schema has live debug audio switch"
assert_absent "$ROOT/src/ui-host/EchoFlowSettings.cpp" "asr_runner" "EchoFlowSettings writes no asr_runner default"
assert_absent "$ROOT/src/ui-host/EchoFlowSettings.cpp" "basic.recognition.prompt" "EchoFlowSettings writes no prompt default"
assert_contains "$ROOT/src/ui-host/EchoFlowSettings.cpp" "other.output.punctuation_mode" "EchoFlowSettings persists punctuation mode default"
assert_contains "$ROOT/src/ui-host/EchoFlowSettings.cpp" "other.output.english_number_spacing" "EchoFlowSettings persists spacing default"
assert_contains "$ROOT/src/ui-host/EchoFlowSettings.cpp" "basic.recognition.stream_transcription" "EchoFlowSettings writes stream transcription default"
assert_contains "$ROOT/src/ui-host/EchoFlowSettings.cpp" "CardsWithoutUnavailable" "audio source choices use DDE Audio DBus"
assert_contains "$ROOT/src/ui-host/EchoFlowSettings.cpp" "NameHasOwner" "UI checks DDE Audio DBus service before querying"
assert_absent "$ROOT/src/service/Recorder.cpp" "pactl list sources" "service input-device checks use DDE Audio DBus"
assert_contains "$ROOT/src/service/Recorder.cpp" "NameHasOwner" "service checks DDE Audio DBus before querying"
assert_absent "$ROOT/src/ui-host/EchoFlowSettings.cpp" 'QStringLiteral("pactl")' "audio source choices do not shell out to pactl"
assert_contains "$ROOT/src/service/main.cpp" "PipeWireRecorder" "service keeps non-stream recorder path"
assert_contains "$ROOT/src/service/main.cpp" '\"vad_backend\"' "default config reports selected VAD backend"
assert_contains "$ROOT/src/service/main.cpp" '\"energy_min_speech_rms\"' "default config reports energy VAD floor"
assert_contains "$ROOT/src/service/CrispLiveVoicePipeline.h" "readerError_" "live pipeline retains capture thread failures"
assert_contains "$ROOT/src/service/CrispLiveVoicePipeline.cpp" "rethrow_exception(readerError_)" "live pipeline rejects partial text after capture failure"
assert_contains "$ROOT/src/service/CrispLiveVoicePipeline.h" "cleanupAfterFinish" "live pipeline declares exception-safe finish cleanup"
assert_contains "$ROOT/src/service/CrispLiveVoicePipeline.cpp" "cleanupAfterFinish();" "live pipeline releases resources after finish failures"
# The capsule renders explicit controller phases and keeps the idle action
# available without bringing back focus-tracking fade timers.
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'property string phase: "idle"' "capsule defaults to the idle phase"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'palette.foreground: statusTint' "error status icons use the red design tint"
assert_absent "$ROOT/src/qml/EchoFlowTooltip.qml" 'root.phase === "microphone_busy" || root.phase === "no_speech"' "status text is not red-tinted for error states"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" "function onCapsuleChanged(visibility, newPhase, msg, hasPosition, moveX, moveY)" "capsule consumes explicit controller phases"
assert_contains "$ROOT/src/ui-host/main.cpp" "configureCapsuleWindow(capsuleWindow, controller)" "capsule gets a platform-specific window policy"
assert_contains "$ROOT/src/ui-host/CapsuleWindowPolicy.cpp" 'platformName().startsWith(QStringLiteral("wayland"))' "capsule policy leaves X11 window flags unchanged"
assert_contains "$ROOT/src/ui-host/CapsuleWindowPolicy.cpp" "set_accept_keyboard_focus(0)" "Treeland capsule explicitly refuses keyboard focus"
assert_contains "$ROOT/src/ui-host/CapsuleWindowPolicy.cpp" "role_always_on_top" "Treeland capsule requests the always-on-top role"
assert_contains "$ROOT/src/ui-host/CapsuleWindowPolicy.cpp" "shellSurface_->set_role(role)" "Treeland placement uses its role request"
assert_contains "$ROOT/src/ui-host/protocols/treeland-dde-shell-unstable-v2.xml" 'entry name="always_on_top" value="2" since="2"' "Treeland protocol defines its always-on-top role"
assert_contains "$ROOT/src/ui-host/protocols/treeland-dde-shell-unstable-v2.xml" 'request name="set_accept_keyboard_focus"' "Treeland protocol defines keyboard focus separately"
assert_contains "$ROOT/src/ui-host/CapsuleWindowPolicy.cpp" "set_position_hint(output, topLeft.x(), topLeft.y())" "Treeland capsule requests its screen-relative position"
assert_contains "$ROOT/src/ui-host/CapsuleWindowPolicy.cpp" "get_layer_surface(wlSurfaceForWindow(window), output," "layer shell binds the capsule to the selected output"
assert_contains "$ROOT/src/ui-host/CapsuleWindowPolicy.cpp" "set_keyboard_interactivity(keyboard_interactivity_none)" "layer surface explicitly refuses keyboard focus"
assert_contains "$ROOT/src/ui-host/CapsuleWindowPolicy.cpp" "set_anchor(anchor_bottom)" "layer surface anchors to the output bottom"
assert_contains "$ROOT/src/ui-host/CapsuleController.cpp" "QGuiApplication::screenAt(caret_.center())" "capsule selects the focused input's screen"
assert_contains "$ROOT/src/ui-host/CapsuleWindowPolicy.cpp" "QNativeInterface::QWaylandScreen" "Treeland position hint targets the matching output"
assert_contains "$ROOT/src/ui-host/CMakeLists.txt" "protocols/treeland-dde-shell-unstable-v2.xml" "Treeland protocol definition is pinned in the source tree"
assert_contains "$ROOT/src/qml/EchoFlowHint.qml" "function onHintChanged(show, text, moveX, moveY)" "hint pill follows the controller's hint signal"
assert_contains "$ROOT/src/ui-host/main.cpp" "Qt::WindowTransparentForInput" "focus hint lets clicks reach the text field"
assert_contains "$ROOT/src/fcitx-addon/deepin-echoflow.cpp" '"REFOCUS"' "addon gates the hint to one FOCUS per program"
assert_contains "$ROOT/src/fcitx-addon/deepin-echoflow.cpp" 'focusedInputContext_ = ic;' "addon tracks focused contexts while disabled"
assert_contains "$ROOT/src/fcitx-addon/deepin-echoflow.cpp" 'focusedInputContext_ == ic' "addon clears destroyed focused contexts"
assert_contains "$ROOT/src/dock-plugin/echoflowdockplugin.cpp" 'cannot persist feature state' "Dock reports feature-state persistence failures"
assert_contains "$ROOT/src/ui-host/org.deepin.EchoFlow.UI.service.in" 'Exec="@CMAKE_INSTALL_FULL_BINDIR@/deepin-echoflow-ui"' "D-Bus UI activation quotes executable paths"
assert_contains "$ROOT/src/ui-host/settings-schema.json" '"key": "long_press_to_talk"' "settings schema has long-press option"
assert_contains "$ROOT/src/ui-host/settings-schema.json" '"key": "focus_hint"' "settings schema has focus hint option"
assert_contains "$ROOT/src/ui-host/settings-schema.json" '"default": false' "focus hint defaults to disabled"
assert_contains "$ROOT/src/ui-host/settings-schema.json" '"default": ""' "recognition language defaults to unset system matching"
assert_contains "$ROOT/src/ui-host/EchoFlowSettings.cpp" 'QStringList{QString(), QStringLiteral("Chinese")' "system-default language uses an empty stored value"
assert_contains "$ROOT/src/ui-host/EchoFlowSettings.cpp" 'QStringLiteral("Follow system language")' "recognition language follows the system language"
assert_contains "$ROOT/src/service/CrispAsrEngine.cpp" 'LC_MESSAGES' "ASR language detects system locale"
assert_contains "$ROOT/scripts/deepin-echoflow-session-start" 'LANG LC_ALL LC_MESSAGES' "session launcher imports locale for service"
assert_contains "$ROOT/scripts/deepin-echoflow-clear-qml-cache" 'deepin-echoflow-ui' "cache cleaner targets the standard Deepin UI cache directory"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" "id: microphoneButton" "capsule contains the voice input icon"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'width: 16
                height: 16
                sourceSize: Qt.size(width, height)
                theme: D.DTK.themeType
                name: "voice_input"' "microphone DCI icon uses its asset name"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" "kFrameWidth: 149" "capsule frame matches the Sketch width"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" "kPillWidth: 141" "visible pill matches the Sketch width"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" "height: 36" "visible pill matches the Sketch height"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" "dotMode: root.idle" "idle state renders the dotted waveform"
assert_contains "$ROOT/src/ui-host/CapsuleController.h" 'QString microphoneState() const' "capsule controller exposes microphone sound state"
assert_contains "$ROOT/src/ui-host/CapsuleController.h" 'kLoudAudioThreshold = 0.85' "loud mic state requires a high input level"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'tooltipController.microphoneState === "speaking"' "microphone uses the speaking Sketch variant"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'objectName: "microphoneSpeakingMark"' "speaking-state mic mark is positioned independently"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'tooltipController.microphoneState === "loud"' "microphone uses the loud Sketch variant"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'objectName: "microphoneLoudFill"' "loud-state fill is separately positioned inside the mic glyph"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'opacity: 0.8' "speaking-state mic color block matches Sketch translucency"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'x: 10' "loud-state fill aligns with the Sketch microphone cavity"
assert_contains "$ROOT/src/ui-host/CapsuleController.cpp" 'if (tenths > 600) return QStringLiteral("60s +");' "duration switches to 60s + only after 60 seconds"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'palette.foreground: "#0058DE"' "microphone DCI uses the requested blue foreground color"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" "name: root.statusIcon" "notice state selects its DCI icon"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" "horizontalAlignment: root.statusIcon.length > 0 ? Text.AlignLeft : Text.AlignHCenter" "iconless recognition status text is centered in the capsule"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" "import QtQuick.Shapes 1.15" "polish capsule uses a vector highlight"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'visible: root.isProgressState' "rotating gradient is visible throughout processing states"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'fillGradient: ConicalGradient' "polish effect uses a conical border gradient"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'running: root.isProgressState' "gradient rotates through transcription and polishing"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'fillRule: ShapePath.OddEvenFill' "gradient is confined to the capsule border ring"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'interval: 120' "capsule visibility has a short phase-handoff grace period"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'capsuleHideGraceTimer.stop()' "a new visible phase cancels pending capsule hiding"
assert_absent "$ROOT/src/qml/EchoFlowTooltip.qml" "G.DropShadow" "pill avoids a nested shadow capsule"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" "Qt.rgba(0.961, 0.961, 0.961, 0.94)" "pill uses the opaque local frosted light surface"
assert_before "$ROOT/src/qml/EchoFlowTooltip.qml" "id: microphoneButton" "onClicked: tooltipController.requestToggle()" "microphone action toggles recording"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" "visible: root.idle || root.recording" "waveform is visible only for idle and recording"
assert_contains "$ROOT/src/qml/AudioWaveform.qml" 'readonly property int barCount: 10' "waveform matches the Sketch ten-bar count in every state"
assert_contains "$ROOT/src/service/AudioLevelFrame.h" 'kAudioWaveformBarCount = 10' "capture produces ten independent waveform bands"
assert_contains "$ROOT/src/qml/AudioWaveform.qml" 'readonly property int barWidth: 2' "waveform columns match the Sketch 2px width"
assert_contains "$ROOT/src/qml/AudioWaveform.qml" 'readonly property real barSpacing: 4' "ten waveform bars retain the Sketch spacing"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'tooltipController.audioLevel' "waveform uses the captured microphone level"
assert_absent "$ROOT/src/qml/EchoFlowTooltip.qml" 'Math.random()' "silent microphone has no synthetic waveform animation"
assert_absent "$ROOT/src/qml/EchoFlowTooltip.qml" "id: liveTextViewport" "capsule does not duplicate input preedit"
assert_absent "$ROOT/src/qml/EchoFlowTooltip.qml" "hasLiveText" "capsule width does not depend on transcript text"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" "color: root.accent" "waveform follows the accent color"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'name: "voice_input"' "capsule microphone uses the v25 DCI asset"
assert_absent "$ROOT/src/qml/EchoFlowTooltip.qml" "按右 Ctrl 语音输入" "capsule has no idle focus hint"
assert_absent "$ROOT/src/qml/EchoFlowTooltip.qml" "fadeStage1" "capsule has no staged fade timer"
assert_absent "$ROOT/src/qml/EchoFlowTooltip.qml" "appearFade" "capsule has no appear-fade timer"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" "import org.deepin.dtk 1.0 as D" "tooltip imports DTK QML controls"
assert_absent "$ROOT/src/qml/EchoFlowTooltip.qml" "D.DWindow.enableBlurWindow" "capsule has no window-sized blur backdrop"
assert_absent "$ROOT/src/qml/EchoFlowTooltip.qml" "D.DWindow.enabled" "capsule has no DTK window background layer"
assert_absent "$ROOT/src/qml/EchoFlowTooltip.qml" "org.deepin.ds.notification" "capsule avoids shell-private notification dependency"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" "width: capsule.width" "tooltip window width matches capsule"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" "width: capsule.width + 16" "window reserves the Sketch shadow margin"

assert_contains "$ROOT/src/ui-host/CMakeLists.txt" "ModelDownloadCoordinator.cpp" "ui-host builds ModelDownloadCoordinator"
for source in UiActivationServer.cpp UiActivationHost.cpp OnboardingState.cpp SetupCommandRunner.cpp ModelSetupAdapter.cpp OnboardingSetupController.cpp OnboardingDialog.cpp; do
  assert_contains "$ROOT/src/ui-host/CMakeLists.txt" "$source" "ui-host builds $source"
done
assert_contains "$ROOT/src/ui-host/CMakeLists.txt" '${CMAKE_CURRENT_LIST_DIR}/../service' "standalone ui-host resolves service includes from its own directory"
assert_contains "$ROOT/src/ui-host/CMakeLists.txt" "icons.qrc" "ui-host embeds app icon resources"
assert_contains "$ROOT/src/ui-host/icons.qrc" '<qresource prefix="/">' "DCI resources use the standard root prefix"
assert_count "$ROOT/src/ui-host/icons.qrc" '<file>dsg/icons/' 6 "all supplied voice input DCI assets follow the dsg/icons convention"
for icon in voice_input recording_timeout no_speech_detected microphone_disabled input_field_trigger sidebar_smart_polish; do
  assert_contains "$ROOT/src/ui-host/icons.qrc" "dsg/icons/$icon.dci" "DCI icon uses the purpose-based $icon name"
done
assert_contains "$ROOT/src/ui-host/CMakeLists.txt" "onboarding.qrc" "ui-host embeds onboarding illustration resources"
assert_contains "$ROOT/src/ui-host/qml.qrc" 'SmartPolishPrompt.qml' "ui-host embeds the smart-polish prompt"
assert_contains "$ROOT/src/ui-host/CMakeLists.txt" "SmartPolishPromptController.cpp" "ui-host builds smart-polish prompt state handling"
assert_contains "$ROOT/src/ui-host/main.cpp" "recognitionProcessingFinished" "prompt trigger follows completed recognition processing"
assert_contains "$ROOT/src/ui-host/main.cpp" "promptPlacement->setScreen(screen)" "polish prompt follows the voice capsule screen"
assert_contains "$ROOT/src/ui-host/CapsuleWindowPolicy.cpp" "screen->availableGeometry()" "polish prompt is centered within the selected screen work area"
assert_absent "$ROOT/src/ui-host/SmartPolishPrompt.qml" "x: screen.virtualX" "polish prompt position is selected by the host screen placement"
assert_contains "$ROOT/src/ui-host/CapsuleWindowPolicy.cpp" "set_position_hint(output, localTopLeft.x(), localTopLeft.y())" "Treeland polish prompt uses compositor shell positioning"
assert_absent "$ROOT/src/ui-host/main.cpp" "maybeShowSmartPolishPrompt();" "prompt is not shown on application startup"
assert_contains "$ROOT/src/ui-host/SmartPolishPromptController.cpp" 'smart-polish-prompt/dont-remind' "prompt dismissal persists across launches"
assert_contains "$ROOT/src/ui-host/SmartPolishPromptController.cpp" 'return enabled && !enabled->value().toBool();' "prompt is independent of polish model availability"
assert_contains "$ROOT/src/ui-host/SmartPolishPrompt.qml" 'qsTr("Enable Smart Polish")' "prompt title is translated"
assert_absent "$ROOT/src/ui-host/SmartPolishPrompt.qml" "Download a polish model in Settings" "prompt always uses the concise polish description"
assert_contains "$ROOT/src/ui-host/SmartPolishPrompt.qml" "Don't remind me" "prompt offers a persistent dismissal action"
assert_absent "$ROOT/src/ui-host/CMakeLists.txt" '"${CMAKE_INSTALL_DATADIR}/applications"' "ui-host installs no application launcher"
assert_contains "$ROOT/src/ui-host/CMakeLists.txt" "set(ECHOFLOW_ICON_SIZES 16 24 32 48 64 96 128 256 512)" "ui-host defines all application icon sizes"
assert_contains "$ROOT/src/ui-host/CMakeLists.txt" '"${CMAKE_INSTALL_DATADIR}/icons/hicolor/${icon_size}x${icon_size}/apps"' "ui-host installs size-specific app icons"
assert_contains "$ROOT/src/ui-host/main.cpp" 'app.setApplicationDisplayName(QStringLiteral("EchoFlow"))' "application display name keeps EchoFlow branding"
assert_contains "$ROOT/src/ui-host/main.cpp" ':/icons/%1x%1/deepin-echoflow.svg' "window icon uses size-specific logo resources"
assert_absent "$ROOT/src/ui-host/main.cpp" "SP_ComputerIcon" "tray icon no longer uses generic computer icon"
assert_contains "$ROOT/src/ui-host/main.cpp" 'QStringLiteral("activate")' "ui-host accepts explicit activation option"
assert_contains "$ROOT/src/ui-host/main.cpp" 'app.setOrganizationName(QStringLiteral("deepin"))' "UI cache organization follows Deepin app convention"
assert_absent "$ROOT/src/ui-host/main.cpp" 'QML_DISK_CACHE_PATH' "UI uses Qt's standard QML cache location"
assert_absent "$ROOT/src/ui-host/main.cpp" 'clearLegacyQmlDiskCache' "normal UI launches preserve reusable QML bytecode"
assert_contains "$ROOT/scripts/deepin-echoflow-session-start" 'deepin-echoflow-clear-qml-cache' "upgrades clear stale QML cache before restarting UI"
assert_contains "$ROOT/scripts/deepin-echoflow-session-start" 'ui-qml-cache-signature' "session launcher clears stale QML cache once per UI binary update"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'PathArc { x: 123; y: 36; radiusX: 18; radiusY: 18; direction: PathArc.Clockwise }' "capsule glow rounds the outer lower-right corner"
assert_contains "$ROOT/src/qml/EchoFlowTooltip.qml" 'PathArc { x: 123; y: 34; radiusX: 16; radiusY: 16; direction: PathArc.Clockwise }' "capsule glow rounds the inner lower-right corner"
assert_contains "$ROOT/src/ui-host/main.cpp" 'UiActivationHost activationHost(defaultUiLockPath())' "ui-host uses threaded activation host"
assert_contains "$ROOT/src/ui-host/main.cpp" 'UiActivationServer::Result::ActivatedExisting' "secondary activation exits through existing instance"
assert_contains "$ROOT/src/ui-host/main.cpp" 'UiActivationServer::Result::Failed' "instance acquisition failure is handled"
assert_absent "$ROOT/src/ui-host/main.cpp" 'acquireUiInstanceServer' "legacy inline instance acquisition is removed"
assert_contains "$ROOT/src/ui-host/main.cpp" 'bool pendingActivation' "early activation is queued until UI readiness"
assert_contains "$ROOT/src/ui-host/main.cpp" '&& !pendingActivation && !pendingGuide' "hidden Dock blocks resident startup but allows explicit desktop activation"
assert_before "$ROOT/src/ui-host/main.cpp" 'echoflow::showDockItem(&dockError)' 'activationHost.acquire(activationRequest' "desktop activation reveals Dock item before opening UI"
assert_contains "$ROOT/src/ui-host/deepin-echoflow.desktop.in" 'Exec="@CMAKE_INSTALL_FULL_BINDIR@/deepin-echoflow-ui" --activate' "desktop launcher requests explicit UI activation"
assert_contains "$ROOT/src/ui-host/main.cpp" 'activationHost.acquire(activationRequest' "startup activation is routed through the threaded host"
assert_contains "$ROOT/src/ui-host/main.cpp" 'if (pendingActivation)' "only explicit activation opens a window at startup"
assert_contains "$ROOT/src/ui-host/main.cpp" 'controller.setVoiceUiEnabled(onboardingState.isComplete())' "voice capsule is gated by onboarding while the tray UI starts"
assert_contains "$ROOT/src/ui-host/main.cpp" '&UiSocketServer::modelRequired' "a recording blocked by a missing model opens the setup UI"
assert_contains "$ROOT/src/ui-host/settings-schema.json" '"usage_guide"' "settings provide the usage guide"
assert_contains "$ROOT/src/ui-host/main.cpp" 'OnboardingState onboardingState' "onboarding state has process lifetime"
assert_contains "$ROOT/src/ui-host/main.cpp" 'QProcessSetupCommandRunner setupCommandRunner' "setup command runner has process lifetime"
assert_contains "$ROOT/src/ui-host/main.cpp" 'ModelSetupAdapter modelSetupAdapter' "model adapter has process lifetime"
assert_contains "$ROOT/src/ui-host/main.cpp" 'OnboardingSetupController onboardingController' "setup controller has process lifetime"
assert_contains "$ROOT/src/ui-host/main.cpp" 'ModelDownloadCoordinator::instance()' "onboarding observes process-lifetime download coordinator"
assert_contains "$ROOT/src/ui-host/main.cpp" 'auto showOnboarding = ' "ui-host shares lazy onboarding entry point"
assert_contains "$ROOT/src/ui-host/main.cpp" 'usageGuideRequested' "settings Usage guide opens onboarding"
assert_contains "$ROOT/src/ui-host/main.cpp" 'finishedAndSettingsRequested' "onboarding completion opens settings"
assert_contains "$ROOT/src/ui-host/main.cpp" '#include "CapsuleController.h"' "ui-host uses the shared capsule controller"
assert_absent "$ROOT/src/ui-host/main.cpp" 'QObject::tr("Show recording capsule")' "tray does not expose a persistent capsule action"
assert_contains "$ROOT/src/ui-host/UiSocketServer.cpp" 'controller_->applyServiceMessage(message)' "UI socket routes service state through capsule controller"
assert_absent "$ROOT/src/ui-host/main.cpp" 'QSystemTrayIcon' "UI host does not create a duplicate system tray icon"
assert_contains "$ROOT/src/dock-plugin/echoflowdockplugin.cpp" 'QStringLiteral("DockMenu")' "Dock retrieves its localized menu over the existing UI D-Bus service"
assert_contains "$ROOT/src/dock-plugin/echoflowdockplugin.cpp" 'callUiMethod(QStringLiteral("EnsureRunning"), true)' "Dock display starts the UI without opening a window"
assert_contains "$ROOT/src/dock-plugin/echoflowdockplugin.cpp" 'deepin-echoflow.socket' "Dock display starts backend socket activation"
assert_absent "$ROOT/src/dock-plugin/echoflowdockplugin.cpp" 'QProcess ui' "Dock does not spawn a cold UI process when opening its context menu"
assert_absent "$ROOT/src/dock-plugin/echoflowdockplugin.cpp" 'tr("Settings")' "Dock does not own settings menu translations"
assert_absent "$ROOT/src/dock-plugin/echoflowdockplugin.cpp" 'tr("Usage Guide")' "Dock does not own guide menu translations"
assert_contains "$ROOT/src/ui-host/UiDbusAdaptor.cpp" 'QString UiDbusAdaptor::DockMenu() const' "running UI exposes its localized Dock menu over D-Bus"
assert_contains "$ROOT/src/ui-host/main.cpp" 'print-dock-menu' "UI host keeps a standalone localized Dock menu interface for diagnostics"
assert_contains "$ROOT/src/ui-host/main.cpp" 'guideOption' "UI host accepts a guide activation request"
assert_contains "$ROOT/src/ui-host/main.cpp" 'showOnboarding(true)' "usage guide can replay onboarding"
assert_contains "$ROOT/src/ui-host/main.cpp" 'bool shuttingDown = false' "ui-host tracks application shutdown"
assert_contains "$ROOT/src/ui-host/main.cpp" '&QCoreApplication::aboutToQuit' "ui-host cleans dialogs before app.exec returns"
assert_contains "$ROOT/src/ui-host/main.cpp" 'shuttingDown = true' "shutdown guard is set before dialog cleanup"
assert_contains "$ROOT/src/ui-host/main.cpp" 'delete settingsDialog.data()' "settings dialog is deleted synchronously during shutdown"
assert_contains "$ROOT/src/ui-host/main.cpp" 'sendControlCommand(controlPath, "RELOAD_SETTINGS")' "settings reload uses the non-activating control socket"
assert_contains "$ROOT/src/ui-host/main.cpp" 'APPLY_RUNTIME_SETTINGS' "runtime-safe settings apply without restarting the service"
assert_contains "$ROOT/src/ui-host/main.cpp" 'runtimeSettingKeys' "settings classify runtime-safe changes separately"
assert_contains "$ROOT/src/ui-host/main.cpp" 'if (!shuttingDown && requiresReload)' "settings reload requires an actual persisted change"
assert_contains "$ROOT/src/ui-host/main.cpp" 'settingsNeedingReload' "unchanged settings do not trigger a service reload"
assert_before "$ROOT/src/ui-host/main.cpp" 'shuttingDown = true' 'delete settingsDialog.data()' "shutdown guard precedes settings dialog deletion"
assert_before "$ROOT/src/ui-host/main.cpp" '&QCoreApplication::aboutToQuit' 'return app.exec()' "dialog cleanup is connected while captured stack state is alive"
assert_contains "$ROOT/src/ui-host/ModelRowWidget.cpp" "ModelDownloadCoordinator" "ModelRowWidget talks to the coordinator"
assert_contains "$ROOT/src/ui-host/ModelRowWidget.cpp" "onCoordinatorStateChanged" "ModelRowWidget handles coordinator state changes"
assert_contains "$ROOT/src/ui-host/ModelRowWidget.cpp" "snapshot(modelId())" "ModelRowWidget reads the coordinator snapshot"
assert_absent "$ROOT/src/ui-host/ModelRowWidget.cpp" "new ModelDownloader" "ModelRowWidget no longer owns a downloader"

if grep -rEq "PySide|PyQt" "$ROOT"/service "$ROOT"/fcitx-addon "$ROOT"/ui-host 2>/dev/null; then
  echo "FAIL - no PySide/PyQt in native sources"
  fail=$((fail + 1))
else
  echo "ok   - no PySide/PyQt in native sources"
  pass=$((pass + 1))
fi

assert_contains "$ROOT/debian/control" "Package: deepin-echoflow" "debian control defines echoflow package"
assert_contains "$ROOT/debian/control" "debhelper-compat (= 13)" "debian control uses debhelper compat 13"
assert_contains "$ROOT/debian/control" "desktop-file-utils" "debian build dependencies provide desktop-file-validate"
assert_contains "$ROOT/debian/postinst" '#DEBHELPER#' "Debian retains debhelper-generated user-service handling"
assert_absent "$ROOT/debian/postinst" 'systemctl' "Debian migration does not duplicate debhelper user-service handling"
assert_contains "$ROOT/debian/control" "libdtk6widget-dev (>= 6.7)" "debian control keeps DTK widget dependency at minor version"
assert_absent "$ROOT/debian/control" "libdtk6widget-dev (>= 6.7." "debian control does not pin DTK widget dependency to patch/build"
assert_contains "$ROOT/debian/shlibs.local" "libdtk6widget 6 libdtk6widget (>= 6.7)" "debian shlibs keeps DTK widget runtime dependency at minor version"
assert_absent "$ROOT/debian/shlibs.local" ">= 6.7." "debian shlibs does not pin DTK runtime dependency to patch/build"
assert_contains "$ROOT/debian/control" "fcitx5" "debian package depends on fcitx5"
assert_contains "$ROOT/debian/control" "dde-tray-loader-dev | dde-dock-dev" "debian package builds against DDE Dock plugin API"
assert_contains "$ROOT/src/dock-plugin/CMakeLists.txt" 'dde-dock/icons/dcc-setting' "Dock plugin installs its Control Center icon"
assert_contains "$ROOT/debian/control" "dde-tray-loader," "debian package depends on the dde-shell-owned Dock plugin loader"
assert_contains "$ROOT/debian/control" "dbus-bin" "Dock item command can activate the UI over the session bus"
assert_contains "$ROOT/.github/workflows/build.yml" "dde-tray-loader-dev" "build workflow installs DDE Dock plugin headers"
assert_contains "$ROOT/.github/workflows/deb.yml" "dde-tray-loader-dev" "Debian workflow installs DDE Dock plugin headers"
assert_contains "$ROOT/src/fcitx-addon/deepin-echoflow.conf.in" "Library=libdeepin-echoflow" "Fcitx addon loads the packaged module filename"
assert_contains "$ROOT/scripts/install-user.sh" "command -v fcitx5" "user install detects Fcitx before reloading"
assert_contains "$ROOT/scripts/uninstall-user.sh" "command -v fcitx5" "user uninstall detects Fcitx before reloading"
assert_contains "$ROOT/scripts/uninstall-user.sh" '$PREFIX/share/applications/deepin-echoflow.desktop' "user uninstall removes desktop entry"
assert_contains "$ROOT/scripts/uninstall-user.sh" 'AUTOSTART_DIR="${AUTOSTART_DIR:-$CONFIG_ROOT/autostart}"' "user uninstall honors XDG_CONFIG_HOME for autostart cleanup"
assert_contains "$ROOT/scripts/uninstall-user.sh" '"$PREFIX/share/icons/hicolor/${icon_size}x${icon_size}/apps/deepin-echoflow.svg"' "user uninstall removes size-specific app icons"
assert_contains "$ROOT/debian/control" "pipewire-bin" "debian package depends on PipeWire tools"
assert_contains "$ROOT/debian/rules" "dh $@" "debian rules delegates to debhelper"
assert_contains "$ROOT/debian/rules" 'override_dh_clean:' "Debian clean has an explicit build-tree cleanup"
assert_contains "$ROOT/debian/rules" 'rm -rf obj-*' "Debian clean removes stale CMake AUTORCC output"
assert_contains "$ROOT/CMakeLists.txt" '"${CMAKE_BINARY_DIR}/systemd/user/deepin-echoflow.service"' "CMake installs the service user unit for debhelper"
assert_contains "$ROOT/CMakeLists.txt" '"${CMAKE_BINARY_DIR}/systemd/user/deepin-echoflow.socket"' "CMake installs the activation socket user unit"
assert_absent "$ROOT/CMakeLists.txt" 'deepin-echoflow-autostart.desktop' "CMake installs no desktop autostart entry"
assert_absent "$ROOT/CMakeLists.txt" 'deepin-echoflow-ui-autostart.desktop' "Dock lifecycle replaces separate UI autostart"
assert_absent "$ROOT/CMakeLists.txt" '/xdg/autostart' "Dock lifecycle does not install an XDG autostart entry"
assert_contains "$ROOT/debian/prerm" 'getent passwd |' "legacy per-user autostart cleanup enumerates logged-out accounts"
assert_absent "$ROOT/scripts/install-user.sh" 'install -m 0644 "$BUILD_DIR/deepin-echoflow-autostart.desktop" "$AUTOSTART_DIR/deepin-echoflow-autostart.desktop"' "user installer does not create a per-user autostart entry"
assert_contains "$ROOT/debian/control" "debhelper-compat (= 13)" "debhelper compat 13 provides the standard systemd user unit sequence"
assert_contains "$ROOT/CMakeLists.txt" "DESTINATION \"lib/systemd/user\"" "CMake installs user units where debhelper discovers them"
assert_contains "$ROOT/debian/rules" 'override_dh_auto_configure:' "Debian overrides CMake configuration"
assert_absent "$ROOT/debian/rules" 'override_dh_installdeb:' "Debian has no autostart conffile override"
assert_absent "$ROOT/debian/rules" '/etc/xdg/autostart/deepin-echoflow-autostart\.desktop' "Debian package installs no desktop autostart entry"
assert_contains "$ROOT/debian/rules" '-- -DECHOFLOW_CPU_TARGET=runtime' "Debian selects runtime CPU dispatch on amd64"
assert_contains "$ROOT/debian/rules" '-- -DECHOFLOW_CPU_TARGET=native' "Debian selects native target on non-amd64"
assert_contains "$ROOT/debian/source/format" "3.0 (native)" "debian source format is native"
# Debian source archives may omit GitHub Actions metadata.
if [[ -e "$ROOT/.git" || -d "$ROOT/.github/workflows" ]]; then
  assert_contains "$ROOT/.github/workflows/build.yml" "cmake --build build" "build workflow builds CMake tree"
  assert_contains "$ROOT/.github/workflows/build.yml" "ctest --test-dir build --output-on-failure" "build workflow runs tests"
  assert_contains "$ROOT/.github/workflows/build.yml" "desktop-file-utils" "build workflow installs desktop-file-validate"
  assert_contains "$ROOT/.github/workflows/build.yml" "qt6-tools-dev" "build workflow installs Qt LinguistTools"
  assert_contains "$ROOT/.github/workflows/build.yml" "qml6-module-qtquick-window" "build workflow installs the QtQuick.Window QML module"
  assert_contains "$ROOT/.github/workflows/build.yml" "qml6-module-qtquick-templates" "build workflow installs the QtQuick.Templates QML module"
  assert_contains "$ROOT/.github/workflows/deb.yml" "dpkg-buildpackage -us -uc -b" "deb workflow builds binary package"
  assert_contains "$ROOT/.github/workflows/deb.yml" "desktop-file-utils" "deb workflow installs desktop-file-validate"
  assert_contains "$ROOT/.github/workflows/deb.yml" "qt6-tools-dev" "deb workflow installs Qt LinguistTools"
  assert_contains "$ROOT/.github/workflows/deb.yml" "qml6-module-qtquick-window" "deb workflow provides the QtQuick.Window QML module for build checks"
  assert_contains "$ROOT/.github/workflows/deb.yml" "qml6-module-qtquick-templates" "deb workflow installs the QtQuick.Templates QML module"
  assert_contains "$ROOT/.github/workflows/deb.yml" "softprops/action-gh-release" "deb workflow publishes release assets"
else
  echo "skip - GitHub workflow checks (workflow directory absent from source archive)"
fi
assert_contains "$ROOT/debian/control" "qt6-tools-dev" "Debian package declares Qt LinguistTools build dependency"
assert_contains "$ROOT/debian/control" "qml6-module-qtquick-window" "Debian package depends on the imported QtQuick.Window QML module"
assert_contains "$ROOT/debian/control" "qml6-module-qtquick-templates" "Debian package depends on the QtQuick.Templates QML module used by Controls"
assert_contains "$ROOT/AGENTS.md" "scripts/check-release-performance.py" "version bump instructions require a benchmark"
assert_contains "$ROOT/AGENTS.md" "release-only commit" "version bump instructions require isolated release metadata"

if bash "$ROOT/tests/spec/test_user_install.sh"; then
  pass=$((pass + 1))
else
  echo "FAIL - executable install and uninstall behavior"
  fail=$((fail + 1))
fi

if python3 "$ROOT/tests/spec/test_deb_upgrade.py"; then
  pass=$((pass + 1))
else
  echo "FAIL - Debian legacy autostart migration"
  fail=$((fail + 1))
fi

if bash "$ROOT/tests/spec/test_deb_session_start.sh"; then
  pass=$((pass + 1))
else
  echo "FAIL - Debian post-install desktop startup"
  fail=$((fail + 1))
fi

if bash "$ROOT/tests/spec/test_ui_host_install.sh"; then
  pass=$((pass + 1))
else
  echo "FAIL - standalone UI configure, build, and DESTDIR install"
  fail=$((fail + 1))
fi

echo "---"
echo "spec: $pass passed, $fail failed"
[[ $fail -eq 0 ]]
