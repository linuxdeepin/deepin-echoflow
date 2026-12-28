// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include <QtTest/QtTest>

#include "Config.h"
#include "ProjectPaths.h"
#include "VoiceShortcuts.h"
#include "ShortcutCaptureRequest.h"

#include <stdexcept>
#include <limits>
#include <vector>

using namespace echoflow;

class TestConfig : public QObject {
    Q_OBJECT

private slots:
    void projectNamePathsReuseLegacyModels();
    void shortcutConfigFollowsLiveUiOverride();
    void shortcutCombinationsRoundTrip();
    void emptyConfigDefaultsToRightAlt();
    void existingConfigPreservesCustomShortcuts();
    void shortcutCaptureRequestParsing();
    void defaultConfigHasExpectedFields();
    void crispThreadsFollowPhysicalCores();
    void expandPathResolvesHome();
    void normalizeModelNameMapsVariants();
    void loadDtkConfDerivesModelDirFromName();
    void loadDtkConfNormalizesLegacyModelName();
    void loadDtkConfIgnoresModelDirKey();
    void loadDtkConfReadsLiveDebugAudioFlag();
    void loadDtkConfReadsStreamTranscriptionFlag();
    void loadDtkConfReadsNoiseSuppressionFlag();
    void loadDtkConfReadsStreamStep();
    void loadDtkConfRejectsInvalidStreamStep();
    void loadDtkConfReadsVadSettings();
    void loadDtkConfReadsPolishSettings();
    void loadDtkConfDropsUnknownPolishModel();
    void loadDtkConfReadsLogTranscriptsFlag();
    void loadDtkConfRejectsInvalidVadSettings();
    void loadDtkConfIgnoresUnknownSections();
    void stripPunctuationTrimsWholeCodePoints();
    void formatTranscriptAppliesPunctuationModes();
    void formatTranscriptAddsEnglishAndNumberSpacing();
    void formatTranscriptPreservesDecimalPoints();
    void formatTranscriptHandlesLanguageSpecificSentencePunctuation();
    void loadDtkConfReadsTextFormattingAndMigratesLegacySetting();
    void configSnapshotCanLoadLatestRuntimeValues();
};

void TestConfig::shortcutConfigFollowsLiveUiOverride()
{
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    const auto runtime = directory.path().toStdString();
    const auto path = directory.filePath(QStringLiteral("custom config.ini"));
    QFile config(path);
    QVERIFY(config.open(QIODevice::WriteOnly));
    QVERIFY(config.write("[basic.interaction.keyboard_hold]\nvalue=right_alt\n"
                         "[basic.interaction.keyboard_hands_free]\nvalue=right_ctrl\n"
                         "[basic.interaction.global_wakeup]\nvalue=false\n") > 0);
    config.close();
    QFile marker(QString::fromStdString(voiceShortcutOverridePath(runtime).string()));
    QVERIFY(marker.open(QIODevice::WriteOnly));
    const auto record = QByteArray::number(getpid()) + '\n' + QFile::encodeName(path);
    QCOMPARE(marker.write(record), record.size());
    marker.close();
    const auto active = readSessionVoiceShortcuts(runtime);
    QCOMPARE(active.hold, VoiceShortcut::RightAlt);
    QCOMPARE(active.handsFree, VoiceShortcut::RightCtrl);
    QVERIFY(!active.globalWakeup);
    QVERIFY(usesRightAlt(active));
    QVERIFY(!usesRightAlt(VoiceShortcuts{VoiceShortcut::RightCtrl, VoiceShortcut::None}));
    QVERIFY(usesRightAlt(VoiceShortcuts{VoiceShortcut::None, VoiceShortcut::Both}));

    QVERIFY(marker.open(QIODevice::WriteOnly));
    QVERIFY(marker.write("0\n" + QFile::encodeName(path)) > 0);
    marker.close();
    const auto fallback = readSessionVoiceShortcuts(runtime);
    const auto defaults = readVoiceShortcuts(defaultProjectConfigPath());
    QCOMPARE(fallback.hold, defaults.hold);
    QCOMPARE(fallback.handsFree, defaults.handsFree);
    QCOMPARE(fallback.globalWakeup, defaults.globalWakeup);
}

void TestConfig::emptyConfigDefaultsToRightAlt()
{
    // An empty config file must yield the runtime default of RightAlt for hold
    // and None for hands-free — not the old RightCtrl fallback.
    QTemporaryFile empty;
    QVERIFY(empty.open());
    QCOMPARE(empty.write(""), qint64(0));
    empty.close();
    const auto shortcuts = readVoiceShortcuts(std::filesystem::path(empty.fileName().toStdString()));
    QCOMPARE(shortcuts.hold, VoiceShortcut::RightAlt);
    QCOMPARE(shortcuts.handsFree, VoiceShortcut::None);

    // A completely missing file must also fall back to RightAlt.
    const auto missing = std::filesystem::path("/dev/null");
    const auto missingShortcuts = readVoiceShortcuts(missing);
    QCOMPARE(missingShortcuts.hold, VoiceShortcut::RightAlt);
    QCOMPARE(missingShortcuts.handsFree, VoiceShortcut::None);

    // The session/addon path with no valid override file must also fall back
    // to readVoiceShortcuts(defaultProjectConfigPath()), whose hold default is
    // RightAlt.
    QTemporaryDir runtime;
    QVERIFY(runtime.isValid());
    const auto sessionShortcuts = readSessionVoiceShortcuts(
        std::filesystem::path(runtime.path().toStdString()));
    const auto defaults = readVoiceShortcuts(defaultProjectConfigPath());
    QCOMPARE(sessionShortcuts.hold, defaults.hold);
    QCOMPARE(sessionShortcuts.handsFree, defaults.handsFree);
}

void TestConfig::existingConfigPreservesCustomShortcuts()
{
    // A config file with user-specified shortcut values must preserve those
    // values, not overwrite them with defaults.
    QTemporaryFile config;
    QVERIFY(config.open());
    config.write("[basic.interaction.keyboard_hold]\nvalue=left_ctrl\n"
                 "[basic.interaction.keyboard_hands_free]\nvalue=right_ctrl\n");
    config.close();
    const auto shortcuts = readVoiceShortcuts(
        std::filesystem::path(config.fileName().toStdString()));
    QCOMPARE(shortcuts.hold, VoiceShortcut::LeftCtrl);
    QCOMPARE(shortcuts.handsFree, VoiceShortcut::RightCtrl);
}


void TestConfig::shortcutCombinationsRoundTrip()
{
    const auto combination = makeVoiceShortcut(static_cast<unsigned>(VoiceShortcut::LeftCtrl)
                                                | static_cast<unsigned>(VoiceShortcut::RightAlt), 't');
    const auto id = voiceShortcutId(combination);
    QCOMPARE(voiceShortcutFromId(id, VoiceShortcut::None), combination);
    QCOMPARE(shortcutModifiers(combination), 6u);
    QCOMPARE(shortcutKey(combination), static_cast<unsigned>('t'));
    QVERIFY(voiceShortcutsConflict(combination, VoiceShortcut::LeftCtrl));
    QVERIFY(!voiceShortcutsConflict(combination, VoiceShortcut::RightCtrl));
    QVERIFY(!voiceShortcutsConflict(combination, makeVoiceShortcut(6, 'x')));
    QCOMPARE(voiceShortcutFromId("combo_256_116", VoiceShortcut::RightCtrl), VoiceShortcut::RightCtrl);
    QCOMPARE(voiceShortcutFromId("combo_6_999", VoiceShortcut::RightCtrl), VoiceShortcut::RightCtrl);
    QCOMPARE(voiceShortcutFromId("right_ctrl_alt", VoiceShortcut::None), VoiceShortcut::Both);
    for (const auto mod : {VoiceShortcut::LeftShift, VoiceShortcut::RightShift,
                           VoiceShortcut::LeftSuper, VoiceShortcut::RightSuper}) {
        const auto chord = makeVoiceShortcut(static_cast<unsigned>(mod), kFirstFunctionKey + 4);
        QCOMPARE(voiceShortcutFromId(voiceShortcutId(chord), VoiceShortcut::None), chord);
        QCOMPARE(voiceShortcutFromId(voiceShortcutId(mod), VoiceShortcut::None), mod);
        QVERIFY(voiceShortcutsConflict(chord, mod));
    }
    for (unsigned key = kFirstFunctionKey; key <= kLastFunctionKey; ++key) {
        const auto functionKey = makeVoiceShortcut(0, key);
        QCOMPARE(voiceShortcutFromId(voiceShortcutId(functionKey), VoiceShortcut::None), functionKey);
    }
    const auto distinctSides = makeVoiceShortcut(static_cast<unsigned>(VoiceShortcut::LeftShift)
        | static_cast<unsigned>(VoiceShortcut::RightSuper), kLastFunctionKey);
    QCOMPARE(voiceShortcutFromId(voiceShortcutId(distinctSides), VoiceShortcut::None), distinctSides);
    QCOMPARE(voiceShortcutFromId("combo_0_116", VoiceShortcut::RightCtrl), VoiceShortcut::RightCtrl);
    QCOMPARE(voiceShortcutFromId("combo_0_65505", VoiceShortcut::RightCtrl), VoiceShortcut::RightCtrl);
}

void TestConfig::shortcutCaptureRequestParsing()
{
    ShortcutCaptureRequest request;
    const std::string valid = std::to_string(getpid()) + " 0123456789abcdef0123456789abcdef basic.interaction.keyboard_hold";
    QVERIFY(parseShortcutCaptureRequest(valid, &request));
    QCOMPARE(request.owner, getpid());
    QCOMPARE(request.token, std::string("0123456789abcdef0123456789abcdef"));
    QCOMPARE(request.target, std::string(kKeyboardHoldKey));
    QVERIFY(!parseShortcutCaptureRequest("basic.interaction.keyboard_hold", &request));
    QVERIFY(!parseShortcutCaptureRequest("0 0123456789abcdef0123456789abcdef basic.interaction.keyboard_hold", &request));
    QVERIFY(!parseShortcutCaptureRequest("1 invalid basic.interaction.keyboard_hold", &request));
    QVERIFY(!parseShortcutCaptureRequest("1 0123456789abcdef0123456789abcdef unexpected", &request));
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    const auto path = directory.filePath(QStringLiteral("capture")).toStdString();
    const auto writeRequest = [&](const std::string &text) {
        std::ofstream output(path);
        output << text;
        return output.good();
    };
    QVERIFY(writeRequest(valid));
    QVERIFY(readShortcutCaptureRequest(path, &request));
    QVERIFY(!readShortcutCaptureRequest(path, &request, true, "ffffffffffffffffffffffffffffffff"));
    QVERIFY(std::filesystem::exists(path));
    QVERIFY(readShortcutCaptureRequest(path, &request, true, "0123456789abcdef0123456789abcdef"));
    QVERIFY(!std::filesystem::exists(path));
    const auto dead = std::to_string(std::numeric_limits<pid_t>::max())
        + " 0123456789abcdef0123456789abcdef basic.interaction.keyboard_hold";
    QVERIFY(writeRequest(dead));
    QVERIFY(!readShortcutCaptureRequest(path, &request));
    QVERIFY(!std::filesystem::exists(path));
}

void TestConfig::projectNamePathsReuseLegacyModels()
{
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    const std::filesystem::path root = directory.path().toStdString();
    const auto current = root / "deepin" / "deepin-echoflow" / "deepin-echoflow.conf";
    const auto previous = root / "deepin-echoflow" / "deepin-echoflow.conf";
    const auto legacy = root / "echoflow" / "echoflow.conf";
    QCOMPARE(projectConfigPath(root), current);
    std::filesystem::create_directories(legacy.parent_path() / "qwen3-asr-0.6b");
    QFile config(QString::fromStdString(legacy.string()));
    QVERIFY(config.open(QIODevice::WriteOnly));
    config.write("[basic.model.model_name]\nvalue=qwen3-asr-0.6b\n");
    config.close();
    QCOMPARE(projectConfigPath(root), legacy);
    const auto loaded = loadDtkConf(projectConfigPath(root));
    QCOMPARE(loaded.modelDir, (legacy.parent_path() / "qwen3-asr-0.6b").string());
    std::filesystem::create_directories(previous.parent_path());
    QFile previousConfig(QString::fromStdString(previous.string()));
    QVERIFY(previousConfig.open(QIODevice::WriteOnly));
    previousConfig.close();
    QCOMPARE(projectConfigPath(root), previous);

    std::filesystem::create_directories(current.parent_path());
    QFile preferred(QString::fromStdString(current.string()));
    QVERIFY(preferred.open(QIODevice::WriteOnly));
    preferred.close();
    QCOMPARE(projectConfigPath(root), current);
    QVERIFY(std::filesystem::exists(legacy));
    QVERIFY(std::filesystem::exists(legacy.parent_path() / "qwen3-asr-0.6b"));
}

void TestConfig::defaultConfigHasExpectedFields() {
    Config c = Config::defaultConfig();
    QCOMPARE(QString::fromStdString(c.modelName), QStringLiteral("qwen3-asr-0.6b"));
    QCOMPARE(c.pwRecord.rate, 16000);
    QCOMPARE(QString::fromStdString(c.pwRecord.format), QStringLiteral("s16"));
    QVERIFY(c.pwRecord.source.empty());
    QVERIFY(!c.language.has_value());
    QVERIFY(c.modelDir.empty());
    QVERIFY(!c.skipSilence);
    QCOMPARE(c.punctuationMode, PunctuationMode::KeepAll);
    QVERIFY(!c.englishNumberSpacing);
    QVERIFY(c.streamTranscription);
    QCOMPARE(c.streamStepMs, 500);
    QVERIFY(!c.saveLiveDebugAudio);
    QCOMPARE(c.openBlasThreads, 4);
    QCOMPARE(c.crispThreads, defaultCrispThreads());
    QVERIFY(c.crispThreads >= 1 && c.crispThreads <= 8);
    QCOMPARE(c.crispMaxNewTokens, 0);
    QCOMPARE(QString::fromStdString(c.vadBackend), QStringLiteral("energy"));
    QVERIFY(c.vadModelPath.empty());
    QCOMPARE(c.vadThreshold, 0.15f);
    QCOMPARE(c.vadEndThreshold, 0.10f);
    QCOMPARE(c.vadMinSpeechMs, 100);
    QCOMPARE(c.vadMinSilenceMs, 500);
    QVERIFY(!c.polishEnabled);
    QCOMPARE(QString::fromStdString(c.polishModelName), QStringLiteral("qwen3-0.6b"));
}

void TestConfig::loadDtkConfReadsPolishSettings() {
    QTemporaryFile f;
    QVERIFY(f.open());
    f.write("[basic.polish.enabled]\nvalue=true\n"
            "[basic.polish.model_name]\nvalue=qwen3-1.7b\n");
    f.close();

    Config c = loadDtkConf(f.fileName().toStdString());
    QVERIFY(c.polishEnabled);
    QCOMPARE(QString::fromStdString(c.polishModelName), QStringLiteral("qwen3-1.7b"));
    QCOMPARE(QString::fromStdString(c.polishModelPath),
             QString::fromStdString((std::filesystem::path(f.fileName().toStdString()).parent_path()
                                     / "qwen3-1.7b"
                                     / "Qwen3-1.7B-Q4_K_M.gguf").string()));
}

void TestConfig::loadDtkConfReadsLogTranscriptsFlag() {
    QVERIFY(!Config::defaultConfig().logTranscripts);
    QTemporaryFile f;
    QVERIFY(f.open());
    f.write("[advanced.storage.log_transcripts]\nvalue=true\n");
    f.close();

    QVERIFY(loadDtkConf(f.fileName().toStdString()).logTranscripts);
}

void TestConfig::loadDtkConfDropsUnknownPolishModel() {
    QTemporaryFile f;
    QVERIFY(f.open());
    f.write("[basic.polish.model_name]\nvalue=../../etc/passwd\n");
    f.close();

    Config c = loadDtkConf(f.fileName().toStdString());
    QVERIFY(c.polishModelPath.empty());
}

void TestConfig::crispThreadsFollowPhysicalCores() {
    QCOMPARE(crispThreadsForPhysicalCores(0), 4);
    QCOMPARE(crispThreadsForPhysicalCores(-1), 4);
    QCOMPARE(crispThreadsForPhysicalCores(1), 1);
    QCOMPARE(crispThreadsForPhysicalCores(4), 4);
    QCOMPARE(crispThreadsForPhysicalCores(8), 8);
    QCOMPARE(crispThreadsForPhysicalCores(16), 8);
}

void TestConfig::loadDtkConfReadsVadSettings() {
    QTemporaryFile f;
    QVERIFY(f.open());
    f.write("[advanced.vad.backend]\nvalue=silero\n"
            "[advanced.vad.model]\nvalue=vad/ggml-silero-v6.2.0.bin\n"
            "[advanced.vad.threshold]\nvalue=0.25\n"
            "[advanced.vad.end_threshold]\nvalue=0.18\n"
            "[advanced.vad.min_speech_ms]\nvalue=120\n"
            "[advanced.vad.min_silence_ms]\nvalue=450\n");
    f.close();

    Config c = loadDtkConf(f.fileName().toStdString());
    QCOMPARE(QString::fromStdString(c.vadBackend), QStringLiteral("silero"));
    QCOMPARE(QString::fromStdString(c.vadModelPath),
             QString::fromStdString((std::filesystem::path(f.fileName().toStdString()).parent_path()
                                     / "vad/ggml-silero-v6.2.0.bin").string()));
    QCOMPARE(c.vadThreshold, 0.25f);
    QCOMPARE(c.vadEndThreshold, 0.18f);
    QCOMPARE(c.vadMinSpeechMs, 120);
    QCOMPARE(c.vadMinSilenceMs, 450);
}

void TestConfig::loadDtkConfRejectsInvalidVadSettings() {
    const std::vector<QByteArray> invalid = {
        "[advanced.vad.backend]\nvalue=unknown\n",
        "[advanced.vad.threshold]\nvalue=0\n",
        "[advanced.vad.threshold]\nvalue=1.1\n",
        "[advanced.vad.end_threshold]\nvalue=0\n",
        "[advanced.vad.end_threshold]\nvalue=1.1\n",
        // end_threshold must not exceed the start threshold.
        "[advanced.vad.threshold]\nvalue=0.2\n"
        "[advanced.vad.end_threshold]\nvalue=0.3\n",
        "[advanced.vad.min_speech_ms]\nvalue=0\n",
        "[advanced.vad.min_silence_ms]\nvalue=-1\n",
    };
    for (const QByteArray& contents : invalid) {
        QTemporaryFile file;
        QVERIFY(file.open());
        file.write(contents);
        file.close();
        QVERIFY_EXCEPTION_THROWN(loadDtkConf(file.fileName().toStdString()),
                                 std::invalid_argument);
    }
}

void TestConfig::loadDtkConfReadsNoiseSuppressionFlag()
{
    QVERIFY(!Config::defaultConfig().noiseSuppression);
    QTemporaryFile file;
    QVERIFY(file.open());
    file.write("[basic.recognition.noise_suppression]\nvalue=true\n");
    file.close();
    QVERIFY(loadDtkConf(file.fileName().toStdString()).noiseSuppression);
}

void TestConfig::expandPathResolvesHome() {
    setenv("HOME", "/tmp/fakehome", 1);
    std::filesystem::path base("/home/u/.config/deepin-echoflow");
    QCOMPARE(QString::fromStdString(expandPath("$HOME/.local/share/deepin-echoflow/recordings", base)),
             QStringLiteral("/tmp/fakehome/.local/share/deepin-echoflow/recordings"));
    QCOMPARE(QString::fromStdString(expandPath("recordings", base)),
             QStringLiteral("/home/u/.config/deepin-echoflow/recordings"));
}

void TestConfig::normalizeModelNameMapsVariants() {
    QCOMPARE(QString::fromStdString(normalizeModelName("qwen-asr-0.6b")), QStringLiteral("qwen3-asr-0.6b"));
    QCOMPARE(QString::fromStdString(normalizeModelName("0.6b")), QStringLiteral("qwen3-asr-0.6b"));
    QCOMPARE(QString::fromStdString(normalizeModelName("0.6B")), QStringLiteral("qwen3-asr-0.6b"));
    QCOMPARE(QString::fromStdString(normalizeModelName("1.7B")), QStringLiteral("qwen3-asr-1.7b"));
    // Unknown / empty are returned unchanged (no invented default).
    QCOMPARE(QString::fromStdString(normalizeModelName("something-else")), QStringLiteral("something-else"));
    QCOMPARE(QString::fromStdString(normalizeModelName("")), QStringLiteral(""));
}

void TestConfig::loadDtkConfDerivesModelDirFromName() {
    QTemporaryFile f;
    QVERIFY(f.open());
    f.write("[basic.model.model_name]\nvalue=qwen3-asr-1.7b\n"
            "[basic.recognition.language]\nvalue=English\n"
            "[basic.recognition.prompt]\nvalue=Preserve spelling: CUDA\n"
            u8"[basic.recognition.hotwords]\n# User vocabulary\nvalue=Deepin\uFF0CC++\uFF0CC#\n"
            "[basic.recording.rate]\nvalue=22050\n"
            "[basic.recording.source]\nvalue=alsa_input.pci-test.Mic__source\n"
            "[basic.recording.min_record_seconds]\nvalue=0.5\n"
            "[basic.recognition.strip_trailing_punctuation]\nvalue=true\n"
            "[advanced.runtime.openblas_threads]\nvalue=2\n"
            "[advanced.crisp.max_new_tokens]\nvalue=128\n"
            "[advanced.fcitx.fcitx_commit]\nvalue=false\n");
    f.close();

    Config c = loadDtkConf(f.fileName().toStdString());
    QCOMPARE(QString::fromStdString(c.modelName), QStringLiteral("qwen3-asr-1.7b"));
    QCOMPARE(QString::fromStdString(*c.language), QStringLiteral("English"));
    QCOMPARE(QString::fromStdString(c.prompt), QStringLiteral("Preserve spelling: CUDA"));
    QCOMPARE(QString::fromStdString(c.hotwords), QStringLiteral("Deepin\uFF0CC++\uFF0CC#"));
    QCOMPARE(c.pwRecord.rate, 22050);
    QCOMPARE(QString::fromStdString(c.pwRecord.source),
             QStringLiteral("alsa_input.pci-test.Mic__source"));
    QCOMPARE(c.minRecordSeconds, 0.5);
    QCOMPARE(c.punctuationMode, PunctuationMode::NoTrailingPeriod);
    QVERIFY(!c.saveLiveDebugAudio);
    QCOMPARE(c.openBlasThreads, 2);
    QCOMPARE(c.crispMaxNewTokens, 128);
    QCOMPARE(QString::fromStdString(c.modelDir),
             QString::fromStdString((std::filesystem::path(f.fileName().toStdString()).parent_path()
                                     / "qwen3-asr-1.7b").string()));
}

void TestConfig::loadDtkConfReadsLiveDebugAudioFlag() {
    QTemporaryFile f;
    QVERIFY(f.open());
    f.write("[advanced.storage.save_live_debug_audio]\nvalue=true\n");
    f.close();

    Config c = loadDtkConf(f.fileName().toStdString());
    QCOMPARE(c.saveLiveDebugAudio, true);
}

void TestConfig::loadDtkConfReadsStreamTranscriptionFlag() {
    QTemporaryFile f;
    QVERIFY(f.open());
    f.write("[basic.recognition.stream_transcription]\nvalue=false\n");
    f.close();

    Config c = loadDtkConf(f.fileName().toStdString());
    QCOMPARE(c.streamTranscription, false);
}

void TestConfig::loadDtkConfReadsStreamStep() {
    for (int interval : {100, 160, 500, 1000, 2000, 4000}) {
        QTemporaryFile f;
        QVERIFY(f.open());
        f.write("[basic.recognition.stream_step_ms]\nvalue="
                + QByteArray::number(interval) + "\n");
        f.close();
        const Config c = loadDtkConf(f.fileName().toStdString());
        QCOMPARE(c.streamStepMs, interval);
    }
}

void TestConfig::loadDtkConfRejectsInvalidStreamStep() {
    for (const QByteArray value : {"0", "-1", "99", "4001", "500ms", "1.5", "abc", ""}) {
        QTemporaryFile f;
        QVERIFY(f.open());
        f.write("[basic.recognition.stream_step_ms]\nvalue=" + value + "\n");
        f.close();
        QVERIFY_EXCEPTION_THROWN(loadDtkConf(f.fileName().toStdString()), std::invalid_argument);
    }
}

void TestConfig::loadDtkConfNormalizesLegacyModelName() {
    QTemporaryFile f;
    QVERIFY(f.open());
    f.write("[basic.model.model_name]\nvalue=qwen-asr-0.6b\n");
    f.close();

    Config c = loadDtkConf(f.fileName().toStdString());
    QCOMPARE(QString::fromStdString(c.modelDir),
             QString::fromStdString((std::filesystem::path(f.fileName().toStdString()).parent_path()
                                     / "qwen3-asr-0.6b").string()));
}

void TestConfig::loadDtkConfIgnoresModelDirKey() {
    QTemporaryFile f;
    QVERIFY(f.open());
    f.write("[basic.model.model_name]\nvalue=qwen3-asr-0.6b\n"
            "[advanced.runtime.model_dir]\nvalue=$HOME/.local/share/deepin-echoflow/should-be-ignored\n");
    f.close();

    Config c = loadDtkConf(f.fileName().toStdString());
    // modelDir is derived purely from model_name + config dir, never from the key.
    QCOMPARE(QString::fromStdString(c.modelDir),
             QString::fromStdString((std::filesystem::path(f.fileName().toStdString()).parent_path()
                                     / "qwen3-asr-0.6b").string()));
    QVERIFY(c.modelDir.find("should-be-ignored") == std::string::npos);
}

void TestConfig::loadDtkConfIgnoresUnknownSections() {
    QTemporaryFile f;
    QVERIFY(f.open());
    f.write("[some.unknown.thing]\nvalue=ignored\n"
            "[basic.model.model_name]\nvalue=qwen-asr-0.6b\n");
    f.close();

    Config c = loadDtkConf(f.fileName().toStdString());
    QCOMPARE(QString::fromStdString(c.modelName), QStringLiteral("qwen3-asr-0.6b"));
}

void TestConfig::formatTranscriptAppliesPunctuationModes()
{
    QCOMPARE(QString::fromStdString(formatTranscript("你好，世界。", PunctuationMode::KeepAll, false)),
             QStringLiteral("你好，世界。"));
    QCOMPARE(QString::fromStdString(formatTranscript("你好，世界", PunctuationMode::KeepAll,
                                                     false, true, "Chinese")),
             QStringLiteral("你好，世界。"));
    QCOMPARE(QString::fromStdString(formatTranscript("Hello world", PunctuationMode::KeepAll,
                                                     false, true, "English")),
             QStringLiteral("Hello world."));
    QCOMPARE(QString::fromStdString(formatTranscript("你好，世界,", PunctuationMode::KeepAll,
                                                     false, true, "English")),
             QStringLiteral("你好，世界."));
    QCOMPARE(QString::fromStdString(formatTranscript("Hello world!", PunctuationMode::KeepAll,
                                                     false, true, "English")),
             QStringLiteral("Hello world!"));
    QCOMPARE(QString::fromStdString(formatTranscript("Hello world.,", PunctuationMode::KeepAll,
                                                     false, true, "English")),
             QStringLiteral("Hello world."));
    QCOMPARE(QString::fromStdString(formatTranscript("他说“你好。”", PunctuationMode::KeepAll,
                                                     false, true, "Chinese")),
             QStringLiteral("他说“你好。”"));
    QCOMPARE(QString::fromStdString(formatTranscript("He said \"hello.\"", PunctuationMode::KeepAll,
                                                     false, true, "English")),
             QStringLiteral("He said \"hello.\""));
    QCOMPARE(QString::fromStdString(formatTranscript("他说“你好。”", PunctuationMode::NoTrailingPeriod,
                                                     false, true, "Chinese")),
             QStringLiteral("他说“你好”"));
    QCOMPARE(QString::fromStdString(formatTranscript("He said \"hello.\"", PunctuationMode::NoTrailingPeriod,
                                                     false, true, "English")),
             QStringLiteral("He said \"hello\""));
    QCOMPARE(QString::fromStdString(formatTranscript("你好，世界。", PunctuationMode::ReplaceWithSpace, false, true)),
             QStringLiteral("你好 世界"));
    QCOMPARE(QString::fromStdString(formatTranscript("你好，世界。", PunctuationMode::NoTrailingPeriod, false, true)),
             QStringLiteral("你好，世界"));
    QCOMPARE(QString::fromStdString(formatTranscript("你好！", PunctuationMode::NoTrailingPeriod, false, true)),
             QStringLiteral("你好！"));
}

void TestConfig::formatTranscriptAddsEnglishAndNumberSpacing()
{
    QCOMPARE(QString::fromStdString(formatTranscript("我喜欢deepin25桌面", PunctuationMode::KeepAll, true)),
             QStringLiteral("我喜欢 deepin25 桌面"));
    QCOMPARE(QString::fromStdString(formatTranscript("版本3.14很好", PunctuationMode::KeepAll, true)),
             QStringLiteral("版本 3.14 很好"));
    QCOMPARE(QString::fromStdString(formatTranscript("hello world", PunctuationMode::KeepAll, true)),
             QStringLiteral("hello world"));
    QCOMPARE(QString::fromStdString(formatTranscript("hello   world", PunctuationMode::KeepAll, false)),
             QStringLiteral("hello   world"));
}

void TestConfig::formatTranscriptPreservesDecimalPoints()
{
    QCOMPARE(QString::fromStdString(formatTranscript("版本3.14很好。", PunctuationMode::ReplaceWithSpace, true, true)),
             QStringLiteral("版本 3.14 很好"));
    QCOMPARE(QString::fromStdString(formatTranscript("1,234.56 元", PunctuationMode::ReplaceWithSpace, false)),
             QStringLiteral("1 234.56 元"));
    QCOMPARE(QString::fromStdString(formatTranscript("邮件foo@example.com，网址https://example.com/a?b=1。",
                                                    PunctuationMode::ReplaceWithSpace, false)),
             QStringLiteral("邮件foo@example.com 网址https://example.com/a?b=1"));
}

void TestConfig::formatTranscriptHandlesLanguageSpecificSentencePunctuation()
{
    QCOMPARE(QString::fromStdString(formatTranscript("¿Qué tal?", PunctuationMode::ReplaceWithSpace,
                                                     false, true, "Spanish")),
             QStringLiteral("Qué tal"));
    QCOMPARE(QString::fromStdString(formatTranscript("¿Qué tal", PunctuationMode::KeepAll,
                                                     false, true, "Spanish")),
             QStringLiteral("¿Qué tal."));
}

void TestConfig::loadDtkConfReadsTextFormattingAndMigratesLegacySetting()
{
    QTemporaryFile f;
    QVERIFY(f.open());
    f.write("[other.output.punctuation_mode]\nvalue=replace_with_space\n"
            "[other.output.english_number_spacing]\nvalue=with_spaces\n"
            "[basic.recognition.strip_trailing_punctuation]\nvalue=true\n");
    f.close();
    Config c = loadDtkConf(f.fileName().toStdString());
    QCOMPARE(c.punctuationMode, PunctuationMode::ReplaceWithSpace);
    QVERIFY(c.englishNumberSpacing);

    QTemporaryFile legacy;
    QVERIFY(legacy.open());
    legacy.write("[basic.recognition.strip_trailing_punctuation]\nvalue=true\n");
    legacy.close();
    QCOMPARE(loadDtkConf(legacy.fileName().toStdString()).punctuationMode,
             PunctuationMode::NoTrailingPeriod);
}

void TestConfig::stripPunctuationTrimsWholeCodePoints() {
    // Regression: 送 (e9 80 81) and 耀 (e8 80 80) share continuation bytes with
    // 、/。; the old byte-wise trim cut into them and produced invalid UTF-8
    // that crashed fcitx5 on commit. Whole code points must survive intact.
    QCOMPARE(QString::fromStdString(stripPunctuation("台式版本号。提交，然后打tag推送。")),
             QStringLiteral("台式版本号。提交，然后打tag推送"));
    QCOMPARE(QString::fromStdString(stripPunctuation("推送。")), QStringLiteral("推送"));
    QCOMPARE(QString::fromStdString(stripPunctuation("耀。")), QStringLiteral("耀"));
    QCOMPARE(QString::fromStdString(stripPunctuation("了。")), QStringLiteral("了"));
    QCOMPARE(QString::fromStdString(stripPunctuation("好。。 ?")), QStringLiteral("好"));
    QCOMPARE(QString::fromStdString(stripPunctuation("hello. ")), QStringLiteral("hello"));
    QCOMPARE(QString::fromStdString(stripPunctuation("推送")), QStringLiteral("推送"));
    QCOMPARE(QString::fromStdString(stripPunctuation("。！？ \t")), QStringLiteral(""));
    QCOMPARE(QString::fromStdString(stripPunctuation("")), QStringLiteral(""));
}

void TestConfig::configSnapshotCanLoadLatestRuntimeValues()
{
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    const QString path = directory.filePath(QStringLiteral("runtime.conf"));
    QFile file(path);
    QVERIFY(file.open(QIODevice::WriteOnly));
    const QByteArray initialContents = "[basic.recording.source]\nvalue=mic.one\n"
                               "[basic.recognition.noise_suppression]\nvalue=false\n";
    QCOMPARE(file.write(initialContents), qint64(initialContents.size()));
    file.close();

    ConfigFileSnapshot snapshot(path.toStdString());
    QVERIFY(!snapshot.changed());
    Config initial = snapshot.load();
    QCOMPARE(QString::fromStdString(initial.pwRecord.source), QStringLiteral("mic.one"));

    QVERIFY(file.open(QIODevice::WriteOnly | QIODevice::Truncate));
    const QByteArray updated = "[basic.recording.source]\nvalue=mic.two\n"
                              "[basic.recognition.noise_suppression]\nvalue=true\n";
    QCOMPARE(file.write(updated), qint64(updated.size()));
    file.close();
    QVERIFY(snapshot.changed());

    const Config current = snapshot.loadCurrent();
    QCOMPARE(QString::fromStdString(current.pwRecord.source), QStringLiteral("mic.two"));
    QVERIFY(current.noiseSuppression);
    // load() deliberately remains pinned to the startup snapshot.
    QCOMPARE(QString::fromStdString(snapshot.load().pwRecord.source), QStringLiteral("mic.one"));
}


QTEST_GUILESS_MAIN(TestConfig)
#include "test_config.moc"
