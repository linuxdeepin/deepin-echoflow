# Repository Guidelines

## Project Structure & Module Organization

deepin-echoflow is an offline voice input method for deepin/Fcitx5. The top-level
`CMakeLists.txt` builds native components. `src/service/` contains the daemon,
recording lifecycle, ASR integration, sockets, commit client, UI notifications,
and self-test logic. `src/fcitx-addon/` captures right `Ctrl`, tracks input-context
events, and talks to the daemon. `src/ui-host/` contains the Qt6/DTK settings
and voice UI; `src/dock-plugin/` provides the DDE Dock icon and registration helper. The
plugin is listed in dde-shell's standard `subprojectTrayPlugins` loader group
and follows the `dde-tray-loader` user service lifecycle; no EchoFlow-owned
loader unit is installed. `src/qml/` holds tooltip QML.
`qwen-asr-runtime/` wraps `third_party/qwen-asr/`. Tests live in `tests/`, with
shell spec checks in `tests/spec/` and performance benchmarks in
`tests/benchmarks/`.

## Build, Test, and Development Commands

Configure, build, and run the full test suite:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build
ctest --test-dir build --output-on-failure
```

Sanity checks:

```bash
./build/src/service/deepin-echoflow-service --print-default-config
./build/src/service/deepin-echoflow-service --self-test
bash -n scripts/install-user.sh scripts/uninstall-user.sh tests/spec/*.sh
sh -n scripts/run.sh
```

Run from the build tree with `./scripts/run.sh`; install locally with
`./scripts/install-user.sh` or `./scripts/install-user.sh --no-start`.

## UI Translations

The ui-host UI is English-source and localized via Qt Linguist. DSettings
renders schema names and combobox values through `QObject::tr` (empty
translate context), and `src/ui-host/SettingsTranslation.cpp` mirrors those
strings for lupdate — keep it in sync with `settings-schema.json` and the
combobox values set in `EchoFlowSettings.cpp`. Never hardcode translated
display strings in C++ or JSON; add or update the source string and run:

```bash
cmake --build build --target update_translations
```

then fill the new `<translation>` entries in
`src/ui-host/translations/deepin-echoflow_<lang>.ts` (zh_CN, es, fr, it, pt). The
`.qm` files are rebuilt automatically and embedded at `:/i18n` via
`qt_add_translations`; `main.cpp` loads them from there by locale.

## Coding Style & Naming Conventions

Use C++17 and existing local interfaces. Classes are `PascalCase`, methods are
`camelCase`, members use trailing underscores, and constants use `kCamelCase`.
Every source file must include SPDX copyright and GPL license headers. Keep
qwen-asr C API usage isolated to `src/service/AsrEngine.*`; do not
include `qwen_asr.h` elsewhere. Likewise keep `crispasr_chat.h` (the optional
transcript polish model) isolated to `src/service/LocalLlmPolisher.*`. Prefer
concise comments only for non-obvious behavior.

## Testing Guidelines

Logic tests are QTest binaries in `tests/*.cpp` and link
`libechoflow_service.a`. Tests must not require model weights, PipeWire capture,
or a running Fcitx daemon. Add focused tests for service logic through
`IRecorder`, `IAsrEngine`, `ICommitter`, and `IUiNotifier` boundaries. Run
`ctest --test-dir build --output-on-failure` before submitting changes.

## Commit & Pull Request Guidelines

Use Conventional Commits for each subject, for example
`fix(service): handle ASR setup failure`. Each commit must include a body that
explains why the change is needed and what changed, wrapped near 72 columns.
Before committing, run `git status --short` and stage only intended source,
test, and documentation files. If the work generated spec or plan documents
under `docs/superpowers/specs/` or `docs/superpowers/plans/`, include those in
the same commit. Do not stage model weights, recordings, build directories, or
installed artifacts. Pull requests should describe behavior changes,
verification commands, and manual runtime steps such as `fcitx5 -rd` after
addon changes.

## Version Bumping

deepin-echoflow ships as a **native** Debian package
(`debian/source/format` is `3.0 (native)`), so `debian/changelog` is the
single source of truth and the version carries no Debian revision suffix
(e.g. `0.1.0`, not `0.1.0-1`). When bumping the version
(e.g. `0.1.0` → `0.1.1`):

1. Commit all source changes for the release candidate. The candidate commit
   must not contain the version bump.
2. Run `scripts/check-release-performance.py` against the previous release.
   Reuse historical data only when its CPU and benchmark identity match;
   otherwise let the script build both revisions on the current machine. The
   aggregate median latency may regress by at most 10%, no sample by more than
   20%, and aggregate CER must not increase.
3. **`debian/changelog`** — prepend a new entry. Keep the version to at
   most three numeric segments (`major.minor.patch`), matching the
   existing header format (package name, `(version)`, `unstable;
   urgency=medium`, maintainer line). Add the generated
   `docs/performance/releases/<version>.json` in the same release-only commit;
   no source file may change in that commit. Follow the changelog rules below.
4. Run `python3 scripts/verify-release-performance-evidence.py --commit HEAD`
   to verify the candidate parent, baseline identity, thresholds, and allowed
   release files.
5. **Tag the release** — `git tag v<new-version>` (e.g. `v0.1.1`); the
   `.github/workflows/deb.yml` workflow fires on `v*` tags and releases
   to build and publish the `.deb`.
6. Rebuild and verify:
   `cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo && cmake --build build && ctest --test-dir build --output-on-failure`

There is currently no `linglong.yaml` and the CMake `project()` carries
no `VERSION`, so no other files need syncing. If either is added later,
update them alongside `debian/changelog` on every bump and keep the
Debian version to three numeric segments while Linglong uses the
four-segment form (e.g. `0.1.1.0`).

### Changelog Rules

- Use `git log <previous-tag>..HEAD --oneline` to collect all changes.
- Group changes by significance: features first, then improvements, then fixes.
- Lead with the most impactful user-visible changes, not the most recent commits.
- Each bullet is one concise sentence describing the *what* and *why*, not the commit hash.
- Do not list every commit — merge related changes into single bullets.
- Avoid implementation details (file names, function names) — describe the user-visible result.

## Configuration & Runtime Notes

Runtime sockets live under `/run/user/$UID/`: `deepin-echoflow-control.sock`,
`deepin-echoflow-fcitx.sock`, and `deepin-echoflow-ui.sock`. Config lives at
`~/.config/deepin/deepin-echoflow/deepin-echoflow.conf` by default, with fallback
for existing configs under `deepin-echoflow/` and `echoflow/` in the config root.
`Config::modelDir` is derived from the selected model and config directory. `src/service/ModelCatalog.h` is the single
source of truth for model IDs, display names, Hugging Face repos, and file
lists, for both ASR models and the separate polish models
(`polishModelCatalog()`). Check polish output from the build tree with
`./build/src/service/deepin-echoflow-service --polish-text "..."` (or `-` for one
transcript per stdin line). The service must not perform HTTP downloads; model download belongs in
`ui-host`.
