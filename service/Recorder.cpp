// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "Recorder.h"

#include "AudioLevelMeter.h"
#include "log.h"

#include <algorithm>
#include <QDBusConnection>
#include <QDBusMessage>
#include <QDBusArgument>
#include <QElapsedTimer>
#include <QDBusObjectPath>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QVariant>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <ctime>
#include <exception>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char** environ;

namespace echoflow {
namespace fs = std::filesystem;

namespace {

bool hasDdeAudioService(const QDBusConnection& bus, int timeoutMs)
{
    if (timeoutMs <= 0) return false;
    auto message = QDBusMessage::createMethodCall(
        QStringLiteral("org.freedesktop.DBus"), QStringLiteral("/org/freedesktop/DBus"),
        QStringLiteral("org.freedesktop.DBus"), QStringLiteral("NameHasOwner"));
    message << QStringLiteral("org.deepin.dde.Audio1");
    const auto reply = bus.call(message, QDBus::Block, timeoutMs);
    return reply.type() == QDBusMessage::ReplyMessage
        && !reply.arguments().isEmpty() && reply.arguments().front().toBool();
}

QVariantMap getDdeProperties(const QDBusConnection& bus, const QString& path,
                             const QString& interfaceName, int timeoutMs, bool* ok)
{
    *ok = false;
    if (timeoutMs <= 0) return {};
    auto message = QDBusMessage::createMethodCall(
        QStringLiteral("org.deepin.dde.Audio1"), path,
        QStringLiteral("org.freedesktop.DBus.Properties"), QStringLiteral("GetAll"));
    message << interfaceName;
    const auto reply = bus.call(message, QDBus::Block, timeoutMs);
    *ok = reply.type() == QDBusMessage::ReplyMessage && !reply.arguments().isEmpty();
    if (!*ok) return {};
    QVariantMap properties;
    const auto argument = reply.arguments().front().value<QDBusArgument>();
    argument >> properties;
    return properties;
}

InputSourceStatus queryInputSourceStatusImpl(const std::string& configuredSource)
{
    // A path is used by the live-capture tests to feed a fake pw-record. It is
    // not a PipeWire source name, so leave those test/replay configurations
    // outside the desktop device check.
    std::error_code ec;
    if (!configuredSource.empty() && std::filesystem::exists(configuredSource, ec)) {
        return InputSourceStatus::Unknown;
    }

    constexpr int kDbusTimeoutMs = 1000;
    QElapsedTimer deadline;
    deadline.start();
    const auto remainingMs = [&deadline] {
        return std::max(0, kDbusTimeoutMs - static_cast<int>(deadline.elapsed()));
    };
    const auto bus = QDBusConnection::sessionBus();
    if (!bus.isConnected() || remainingMs() == 0 || !hasDdeAudioService(bus, remainingMs())) {
        return InputSourceStatus::Unknown;
    }

    const QString rootPath = QStringLiteral("/org/deepin/dde/Audio1");
    bool rootPropertiesOk = false;
    const auto audio = getDdeProperties(bus, rootPath, QStringLiteral("org.deepin.dde.Audio1"),
                                        remainingMs(), &rootPropertiesOk);
    const QString cardsJson = audio.value(QStringLiteral("CardsWithoutUnavailable")).toString();
    const QVariant sourcesValue = audio.value(QStringLiteral("Sources"));
    if (!rootPropertiesOk || remainingMs() == 0 || cardsJson.isEmpty() || !sourcesValue.isValid()) {
        return InputSourceStatus::Unknown;
    }
    const auto cardsDocument = QJsonDocument::fromJson(cardsJson.toUtf8());
    if (!cardsDocument.isArray()) return InputSourceStatus::Unknown;

    std::vector<uint> inputCardIds;
    for (const auto& cardValue : cardsDocument.array()) {
        const auto card = cardValue.toObject();
        bool hasEnabledInput = false;
        for (const auto& portValue : card.value(QStringLiteral("Ports")).toArray()) {
            const auto port = portValue.toObject();
            if (port.value(QStringLiteral("Direction")).toInt() == 2
                && port.value(QStringLiteral("Enabled")).toBool()) {
                hasEnabledInput = true;
                break;
            }
        }
        if (hasEnabledInput) {
            inputCardIds.push_back(card.value(QStringLiteral("Id")).toVariant().toUInt());
        }
    }

    QList<QDBusObjectPath> sourcePaths;
    if (sourcesValue.canConvert<QList<QDBusObjectPath>>()) {
        sourcePaths = sourcesValue.value<QList<QDBusObjectPath>>();
    } else if (sourcesValue.canConvert<QDBusArgument>()) {
        const auto argument = sourcesValue.value<QDBusArgument>();
        argument >> sourcePaths;
    } else {
        for (const auto& value : sourcesValue.toList()) {
            if (value.canConvert<QDBusObjectPath>()) {
                sourcePaths.push_back(value.value<QDBusObjectPath>());
            }
        }
    }

    bool configuredSourceAvailable = false;
    bool anyInputAvailable = false;
    for (const auto& sourcePath : sourcePaths) {
        if (remainingMs() == 0) return InputSourceStatus::Unknown;
        bool sourcePropertiesOk = false;
        const auto source = getDdeProperties(bus, sourcePath.path(),
            QStringLiteral("org.deepin.dde.Audio1.Source"), remainingMs(), &sourcePropertiesOk);
        if (!sourcePropertiesOk) return InputSourceStatus::Unknown;
        if (source.isEmpty()) continue;
        const uint cardId = source.value(QStringLiteral("Card")).toUInt();
        if (std::find(inputCardIds.begin(), inputCardIds.end(), cardId) == inputCardIds.end()) {
            continue;  // excludes virtual and monitor sources with no input card
        }
        anyInputAvailable = true;
        if (!configuredSource.empty()
            && source.value(QStringLiteral("Name")).toString().toStdString() == configuredSource) {
            configuredSourceAvailable = true;
        }
    }

    if (!configuredSource.empty() && configuredSourceAvailable) {
        return InputSourceStatus::Available;
    }
    return anyInputAvailable ? InputSourceStatus::Available : InputSourceStatus::Unavailable;
}

std::string timestamp()
{
    std::time_t now = std::time(nullptr);
    char buffer[32];
    std::tm localTime {};
    localtime_r(&now, &localTime);
    std::strftime(buffer, sizeof(buffer), "%Y%m%d-%H%M%S", &localTime);
    return buffer;
}

}  // namespace

InputSourceStatus queryInputSourceStatus(const std::string& configuredSource)
{
    return queryInputSourceStatusImpl(configuredSource);
}

std::vector<std::string> buildPipeWireRecordArgs(const PipeWireRecordConfig& cfg,
                                                 const std::string& outputPath)
{
    std::vector<std::string> args = {
        "pw-record",
        "--rate", std::to_string(cfg.rate),
        "--channels", std::to_string(cfg.channels),
        "--format", cfg.format,
    };
    if (!cfg.source.empty()) {
        args.push_back("--target");
        args.push_back(cfg.source);
    }
    args.push_back(outputPath);
    return args;
}

std::vector<std::string> buildPipeWireLiveRecordArgs(const Config& cfg)
{
    PipeWireRecordConfig recordCfg = cfg.pwRecord;
    recordCfg.rate = 16000;
    recordCfg.channels = 1;
    recordCfg.format = "s16";

    std::vector<std::string> args = buildPipeWireRecordArgs(recordCfg, "-");
    args.insert(args.end() - 1, "--raw");
    return args;
}

PipeWireRecorder::PipeWireRecorder(Config cfg)
    : cfg_(std::move(cfg))
{
}

PipeWireRecorder::~PipeWireRecorder()
{
    stop();
}

void PipeWireRecorder::setInputSource(const std::string& source)
{
    std::lock_guard<std::mutex> lock(levelMutex_);
    cfg_.pwRecord.source = source;
}

void PipeWireRecorder::applyRuntimeSettings(const Config& config)
{
    std::lock_guard<std::mutex> lock(levelMutex_);
    cfg_.pwRecord = config.pwRecord;
    cfg_.recordingsDir = config.recordingsDir;
    cfg_.minRecordSeconds = config.minRecordSeconds;
}

void PipeWireRecorder::setAudioLevelCallback(std::function<void(const AudioLevelFrame&)> callback)
{
    std::lock_guard<std::mutex> lock(levelMutex_);
    audioLevelCallback_ = std::move(callback);
}

void PipeWireRecorder::stopLevelMonitor()
{
    {
        std::lock_guard<std::mutex> lock(levelMutex_);
        levelStopped_ = true;
    }
    levelCondition_.notify_all();
    if (levelThread_.joinable()) levelThread_.join();
}

void PipeWireRecorder::monitorLevels(std::filesystem::path path)
{
    WavAudioLevelReader reader(std::move(path), true);
    while (true) {
        {
            std::lock_guard<std::mutex> lock(levelMutex_);
            if (levelStopped_) return;
        }
        try {
            const auto level = reader.poll();
            std::function<void(const AudioLevelFrame&)> callback;
            {
                std::lock_guard<std::mutex> lock(levelMutex_);
                callback = audioLevelCallback_;
            }
            if (level && callback) callback(*level);
        } catch (const std::exception& error) {
            log(std::string("recording audio level failed: ") + error.what());
        }
        std::unique_lock<std::mutex> lock(levelMutex_);
        if (levelCondition_.wait_for(lock, std::chrono::milliseconds(50),
                                    [this] { return levelStopped_; })) return;
    }
}

void PipeWireRecorder::start()
{
    if (queryInputSourceStatus(cfg_.pwRecord.source) == InputSourceStatus::Unavailable) {
        throw std::runtime_error("no audio input detected");
    }
    if (child_ != -1) {
        return;
    }

    fs::create_directories(cfg_.recordingsDir);
    const auto stamp = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    path_ = fs::path(cfg_.recordingsDir)
        / ("voice-" + timestamp() + "-" + std::to_string(stamp) + ".wav");

    std::vector<std::string> args = buildPipeWireRecordArgs(cfg_.pwRecord, path_.string());

    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (auto& arg : args) {
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);

    pid_t pid = -1;
    const int spawnError = posix_spawnp(&pid, "pw-record", nullptr, nullptr, argv.data(), environ);
    if (spawnError != 0) {
        log("posix_spawnp pw-record failed: " + std::string(std::strerror(spawnError)));
        child_ = -1;
        path_.clear();
        throw std::runtime_error("pw-record unavailable: " + std::string(std::strerror(spawnError)));
    }

    for (int attempt = 0; attempt < 3; ++attempt) {
        int status = 0;
        const pid_t result = waitpid(pid, &status, WNOHANG);
        if (result == pid) {
            path_.clear();
            throw std::runtime_error("pw-record exited during startup");
        }
        if (result < 0 && errno != EINTR) {
            path_.clear();
            throw std::runtime_error("pw-record startup check failed: " + std::string(std::strerror(errno)));
        }
        usleep(10000);
    }

    child_ = pid;
    startedAt_ = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(levelMutex_);
        levelStopped_ = false;
    }
    try {
        levelThread_ = std::thread(&PipeWireRecorder::monitorLevels, this, path_);
    } catch (const std::exception& error) {
        log(std::string("recording audio level monitor unavailable: ") + error.what());
    }
    log("recording started: " + path_.string() +
        ", source=" + (cfg_.pwRecord.source.empty() ? std::string("default") : cfg_.pwRecord.source));
}

fs::path PipeWireRecorder::stop()
{
    stopLevelMonitor();
    if (child_ == -1) {
        return {};
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - startedAt_).count();
    pid_t pid = child_;
    fs::path path = path_;
    child_ = -1;
    path_.clear();

    kill(pid, SIGINT);
    int status = 0;
    bool exited = false;
    for (int i = 0; i < 50; ++i) {
        pid_t result = waitpid(pid, &status, WNOHANG);
        if (result == pid) {
            exited = true;
            break;
        }
        if (result < 0) {
            exited = true;
            break;
        }
        usleep(100000);
    }
    if (!exited) {
        kill(pid, SIGTERM);
        waitpid(pid, &status, 0);
    }

    if (elapsed < cfg_.minRecordSeconds) {
        log("recording too short");
        return {};
    }

    std::error_code ec;
    auto size = fs::file_size(path, ec);
    if (ec || size < 1024) {
        log("recording missing or too small");
        return {};
    }

    return path;
}

}  // namespace echoflow
