// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include <QFile>
#include <QTemporaryDir>
#include <QtTest/QtTest>

#include "VoiceSession.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace echoflow;
using namespace std::chrono_literals;

struct ScopeExit {
    std::function<void()> callback;
    ~ScopeExit()
    {
        if (callback) {
            callback();
        }
    }
};

struct FakeRecorder : IRecorder {
    mutable std::mutex mutex;
    std::function<void(const AudioLevelFrame&)> audioLevelCallback;
    void setAudioLevelCallback(std::function<void(const AudioLevelFrame&)> callback) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        audioLevelCallback = std::move(callback);
    }
    std::function<void(const AudioLevelFrame&)> levelCallback() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return audioLevelCallback;
    }

    int starts_ = 0;
    int stops_ = 0;
    Config runtimeConfig;
    int runtimeConfigUpdates = 0;
    std::filesystem::path path = "/tmp/deepin-echoflow-test.wav";

    void applyRuntimeSettings(const Config& config) override
    {
        runtimeConfig = config;
        ++runtimeConfigUpdates;
    }

    void start() override
    {
        std::lock_guard<std::mutex> lock(mutex);
        ++starts_;
    }
    std::filesystem::path stop() override
    {
        std::lock_guard<std::mutex> lock(mutex);
        ++stops_;
        return path;
    }

    int starts() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return starts_;
    }

    int stops() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return stops_;
    }
};

struct FakeAsr : IAsrEngine {
    explicit FakeAsr(std::string r = "hello")
        : result(std::move(r))
    {
    }

    mutable std::mutex mutex;
    std::string result;
    bool throwOnTranscribe = false;
    std::vector<std::filesystem::path> audioPaths_;

    std::string transcribe(const std::filesystem::path& audio) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        audioPaths_.push_back(audio);
        if (throwOnTranscribe) {
            throw std::runtime_error("asr unavailable");
        }
        return result;
    }

    std::vector<std::filesystem::path> audioPaths() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return audioPaths_;
    }
};

struct FakeLivePipeline : ILiveVoicePipeline {
    mutable std::mutex mutex;
    std::function<void(const AudioLevelFrame&)> audioLevelCallback;
    void setAudioLevelCallback(std::function<void(const AudioLevelFrame&)> callback) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        audioLevelCallback = std::move(callback);
    }
    std::function<void(const AudioLevelFrame&)> levelCallback() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return audioLevelCallback;
    }

    int starts_ = 0;
    int finishes_ = 0;
    std::atomic<bool> finalizationStarted{false};
    int cancels_ = 0;
    std::string result = "hello";
    bool throwOnStart = false;
    bool throwOnFinish = false;
    bool throwOnCancel = false;
    std::function<void(const std::string&)> partialTextCallback;
    std::function<void(const std::string&)> confirmedTextCallback;
    std::function<void(bool)> recognitionBusyCallback;
    void setRecognitionBusyCallback(std::function<void(bool)> callback) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        recognitionBusyCallback = std::move(callback);
    }
    void busy(bool value)
    {
        std::function<void(bool)> callback;
        {
            std::lock_guard<std::mutex> lock(mutex);
            callback = recognitionBusyCallback;
        }
        if (callback) callback(value);
    }

    void setConfirmedTextCallback(std::function<void(const std::string&)> callback) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        confirmedTextCallback = std::move(callback);
    }

    void confirm(const std::string& text)
    {
        std::function<void(const std::string&)> callback;
        {
            std::lock_guard<std::mutex> lock(mutex);
            callback = confirmedTextCallback;
        }
        if (callback) callback(text);
    }

    void start() override
    {
        std::lock_guard<std::mutex> lock(mutex);
        ++starts_;
        if (throwOnStart) {
            throw std::runtime_error("live start unavailable");
        }
    }

    void beginFinalization() noexcept override
    {
        finalizationStarted = true;
    }

    std::string finish() override
    {
        std::lock_guard<std::mutex> lock(mutex);
        ++finishes_;
        if (throwOnFinish) {
            throw std::runtime_error("live finish unavailable");
        }
        return result;
    }

    void cancel() override
    {
        std::lock_guard<std::mutex> lock(mutex);
        ++cancels_;
        if (throwOnCancel) {
            throw std::runtime_error("live cancel unavailable");
        }
    }

    void setPartialTextCallback(std::function<void(const std::string&)> callback) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        partialTextCallback = std::move(callback);
    }

    int starts() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return starts_;
    }

    int finishes() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return finishes_;
    }

    int cancels() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return cancels_;
    }

    std::function<void(const std::string&)> callback() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return partialTextCallback;
    }
};

struct BlockingLivePipeline : FakeLivePipeline {
    std::condition_variable condition;
    bool finishEntered_ = false;
    bool finishReleased_ = false;
    bool finishExited_ = false;

    std::string finish() override
    {
        std::unique_lock<std::mutex> lock(mutex);
        ++finishes_;
        finishEntered_ = true;
        condition.notify_all();
        condition.wait(lock, [this] { return finishReleased_; });
        finishExited_ = true;
        condition.notify_all();
        if (throwOnFinish) {
            throw std::runtime_error("live finish unavailable");
        }
        return result;
    }

    bool waitForFinishEntered(std::chrono::milliseconds timeout = 1000ms)
    {
        std::unique_lock<std::mutex> lock(mutex);
        return condition.wait_for(lock, timeout, [this] { return finishEntered_; });
    }

    void releaseFinish()
    {
        std::lock_guard<std::mutex> lock(mutex);
        finishReleased_ = true;
        condition.notify_all();
    }

    bool waitForFinishExited(std::chrono::milliseconds timeout = 1000ms)
    {
        std::unique_lock<std::mutex> lock(mutex);
        return condition.wait_for(lock, timeout, [this] { return finishExited_; });
    }
};

struct BlockingCallbackTeardownPipeline : BlockingLivePipeline {
    std::mutex teardownMutex;
    std::condition_variable teardownCondition;
    bool teardownEntered_ = false;
    bool teardownReleased_ = false;

    void setPartialTextCallback(std::function<void(const std::string&)> callback) override
    {
        if (!callback) {
            std::unique_lock<std::mutex> lock(teardownMutex);
            teardownEntered_ = true;
            teardownCondition.notify_all();
            teardownCondition.wait(lock, [this] { return teardownReleased_; });
        }
        FakeLivePipeline::setPartialTextCallback(std::move(callback));
    }

    bool waitForTeardownEntered(std::chrono::milliseconds timeout = 1000ms)
    {
        std::unique_lock<std::mutex> lock(teardownMutex);
        return teardownCondition.wait_for(lock, timeout, [this] { return teardownEntered_; });
    }

    void releaseTeardown()
    {
        std::lock_guard<std::mutex> lock(teardownMutex);
        teardownReleased_ = true;
        teardownCondition.notify_all();
    }
};

struct FakeCommitter : ICommitter {
    mutable std::mutex mutex;
    std::condition_variable condition;
    std::vector<std::string> texts_;
    std::vector<std::string> preedits_;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> preeditVersions_;
    int clearPreeditCount_ = 0;
    std::pair<bool, std::string> ret = { true, "OK" };

    std::pair<bool, std::string> setPreedit(const std::string& text) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        preedits_.push_back(text);
        return ret;
    }

    std::pair<bool, std::string> setPreedit(const std::string& text,
        std::uint64_t generation, std::uint64_t revision) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        preedits_.push_back(text);
        preeditVersions_.push_back({generation, revision});
        return ret;
    }

    std::vector<std::pair<std::uint64_t, std::uint64_t>> preeditVersions() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return preeditVersions_;
    }

    std::pair<bool, std::string> clearPreedit() override
    {
        std::lock_guard<std::mutex> lock(mutex);
        ++clearPreeditCount_;
        return ret;
    }

    std::vector<std::string> preedits() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return preedits_;
    }

    int clearPreeditCount() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return clearPreeditCount_;
    }

    std::pair<bool, std::string> commitText(const std::string& text) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        texts_.push_back(text);
        condition.notify_all();
        return ret;
    }

    std::vector<std::string> texts() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return texts_;
    }
};

struct ScriptedPreeditCommitter : FakeCommitter {
    std::vector<std::pair<bool, std::string>> replies;

    std::pair<bool, std::string> setPreedit(const std::string& text,
        std::uint64_t generation, std::uint64_t revision) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        const auto index = preedits_.size();
        preedits_.push_back(text);
        preeditVersions_.push_back({generation, revision});
        condition.notify_all();
        const auto result = index < replies.size() ? replies[index] : ret;
        if (result.second == "throw") throw std::runtime_error("temporary delivery failure");
        return result;
    }

    bool waitForAttempt()
    {
        std::unique_lock<std::mutex> lock(mutex);
        return condition.wait_for(lock, 1000ms, [this] { return !preedits_.empty(); });
    }
};

struct BlockingCommitter : FakeCommitter {
    std::condition_variable blockingCondition;
    bool commitEntered_ = false;
    bool commitReleased_ = false;

    std::pair<bool, std::string> commitText(const std::string& text) override
    {
        std::unique_lock<std::mutex> lock(mutex);
        texts_.push_back(text);
        commitEntered_ = true;
        blockingCondition.notify_all();
        blockingCondition.wait(lock, [this] { return commitReleased_; });
        return ret;
    }

    bool waitForCommitEntered(std::chrono::milliseconds timeout = 1000ms)
    {
        std::unique_lock<std::mutex> lock(mutex);
        return blockingCondition.wait_for(lock, timeout, [this] { return commitEntered_; });
    }

    void releaseCommit()
    {
        std::lock_guard<std::mutex> lock(mutex);
        commitReleased_ = true;
        blockingCondition.notify_all();
    }
};

struct FakePolisher : ITextPolisher {
    mutable std::mutex mutex;
    std::condition_variable condition;
    std::vector<std::string> inputs_;
    bool throwOnPolish = false;
    bool blockUntilAbort = false;
    bool entered_ = false;
    bool sawAbort_ = false;

    std::string polish(const std::string& text,
        const std::function<bool()>& shouldAbort) override
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            inputs_.push_back(text);
            entered_ = true;
            condition.notify_all();
        }
        if (throwOnPolish) {
            throw std::runtime_error("model unavailable");
        }
        if (blockUntilAbort) {
            const auto deadline = std::chrono::steady_clock::now() + 2s;
            while (!shouldAbort()) {
                if (std::chrono::steady_clock::now() > deadline) {
                    throw std::runtime_error("never aborted");
                }
                std::this_thread::sleep_for(5ms);
            }
            std::lock_guard<std::mutex> lock(mutex);
            sawAbort_ = true;
            throw std::runtime_error("aborted");
        }
        return "polished:" + text;
    }

    std::vector<std::string> inputs() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return inputs_;
    }

    bool waitForEntered(std::chrono::milliseconds timeout = 1000ms)
    {
        std::unique_lock<std::mutex> lock(mutex);
        return condition.wait_for(lock, timeout, [this] { return entered_; });
    }

    bool sawAbort() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return sawAbort_;
    }
};

struct GatedPolisher : FakePolisher {
    bool released = false;
    std::string polish(const std::string& text, const std::function<bool()>&) override
    {
        std::unique_lock<std::mutex> lock(mutex);
        inputs_.push_back(text);
        entered_ = true;
        condition.notify_all();
        condition.wait(lock, [this] { return released; });
        return "polished:" + text;
    }
    void release()
    {
        std::lock_guard<std::mutex> lock(mutex);
        released = true;
        condition.notify_all();
    }
};

struct FakeUi : IUiNotifier {
    mutable std::mutex mutex;
    std::condition_variable condition;
    std::vector<std::string> messages_;

    void send(const std::string& message) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        messages_.push_back(message);
        condition.notify_all();
    }

    std::vector<std::string> messages() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return messages_;
    }

    void clear()
    {
        std::lock_guard<std::mutex> lock(mutex);
        messages_.clear();
    }

    bool waitForMessage(const std::string& message, std::chrono::milliseconds timeout = 1000ms)
    {
        std::unique_lock<std::mutex> lock(mutex);
        return condition.wait_for(lock, timeout, [this, &message] {
            return std::find(messages_.begin(), messages_.end(), message) != messages_.end();
        });
    }
};

struct BlockingStatusUi : FakeUi {
    std::mutex statusMutex;
    std::condition_variable statusCondition;
    std::string blockedMessage;
    bool statusArmed_ = false;
    bool statusEntered_ = false;
    bool statusReleased_ = false;

    void send(const std::string& message) override
    {
        {
            std::unique_lock<std::mutex> lock(statusMutex);
            if (statusArmed_ && message == blockedMessage) {
                statusArmed_ = false;
                statusEntered_ = true;
                statusCondition.notify_all();
                statusCondition.wait(lock, [this] { return statusReleased_; });
            }
        }
        FakeUi::send(message);
    }

    void blockNext(const std::string& message)
    {
        std::lock_guard<std::mutex> lock(statusMutex);
        blockedMessage = message;
        statusArmed_ = true;
        statusEntered_ = false;
        statusReleased_ = false;
    }

    bool waitForStatusEntered(std::chrono::milliseconds timeout = 1000ms)
    {
        std::unique_lock<std::mutex> lock(statusMutex);
        return statusCondition.wait_for(lock, timeout, [this] { return statusEntered_; });
    }

    void releaseStatus()
    {
        std::lock_guard<std::mutex> lock(statusMutex);
        statusReleased_ = true;
        statusCondition.notify_all();
    }
};

struct BlockingCancellationUi : IUiNotifier {
    mutable std::mutex messagesMutex;
    std::condition_variable messagesCondition;
    std::vector<std::string> messages_;
    std::mutex cancellationMutex;
    std::condition_variable cancellationCondition;
    bool cancellationEntered_ = false;
    bool cancellationReleased_ = false;

    void send(const std::string& message) override
    {
        if (message == "CANCELLING") {
            std::unique_lock<std::mutex> lock(cancellationMutex);
            cancellationEntered_ = true;
            cancellationCondition.notify_all();
            cancellationCondition.wait(lock, [this] { return cancellationReleased_; });
        }

        std::lock_guard<std::mutex> lock(messagesMutex);
        messages_.push_back(message);
        messagesCondition.notify_all();
    }

    bool waitForCancellationEntered(std::chrono::milliseconds timeout = 1000ms)
    {
        std::unique_lock<std::mutex> lock(cancellationMutex);
        return cancellationCondition.wait_for(
            lock, timeout, [this] { return cancellationEntered_; });
    }

    void releaseCancellation()
    {
        std::lock_guard<std::mutex> lock(cancellationMutex);
        cancellationReleased_ = true;
        cancellationCondition.notify_all();
    }

    bool waitForMessage(const std::string& message, std::chrono::milliseconds timeout = 1000ms)
    {
        std::unique_lock<std::mutex> lock(messagesMutex);
        return messagesCondition.wait_for(lock, timeout, [this, &message] {
            return std::find(messages_.begin(), messages_.end(), message) != messages_.end();
        });
    }

    std::vector<std::string> messages() const
    {
        std::lock_guard<std::mutex> lock(messagesMutex);
        return messages_;
    }
};

struct ReentrantUi : IUiNotifier {
    VoiceSession* session = nullptr;
    std::atomic<bool> reentryBlocked = false;
    std::atomic<int> reentriesInFlight = 0;
    std::mutex completionMutex;
    std::condition_variable completionCondition;

    void send(const std::string&) override
    {
        if (!session) {
            return;
        }

        auto result = std::make_shared<std::promise<SessionState>>();
        auto future = result->get_future();
        ++reentriesInFlight;
        std::thread reentry([this, result] {
            result->set_value(session->state());
            {
                std::lock_guard<std::mutex> lock(completionMutex);
                --reentriesInFlight;
            }
            completionCondition.notify_all();
        });
        if (future.wait_for(200ms) == std::future_status::ready) {
            reentry.join();
        } else {
            reentryBlocked = true;
            reentry.detach();
        }
    }

    bool waitForReentries(std::chrono::milliseconds timeout = 1000ms)
    {
        std::unique_lock<std::mutex> lock(completionMutex);
        return completionCondition.wait_for(
            lock, timeout, [this] { return reentriesInFlight.load() == 0; });
    }
};

struct CrossThreadCommandUi : IUiNotifier {
    VoiceSession* session = nullptr;
    std::atomic<bool> reentryBlocked = false;
    std::atomic<int> reentriesInFlight = 0;
    std::atomic<bool> armed = false;
    std::mutex completionMutex;
    std::condition_variable completionCondition;

    void send(const std::string&) override
    {
        if (!session || !armed.exchange(false)) {
            return;
        }

        auto result = std::make_shared<std::promise<std::string>>();
        auto future = result->get_future();
        ++reentriesInFlight;
        std::thread reentry([this, result] {
            result->set_value(session->handleCommand("STATUS"));
            {
                std::lock_guard<std::mutex> lock(completionMutex);
                --reentriesInFlight;
            }
            completionCondition.notify_all();
        });
        if (future.wait_for(200ms) == std::future_status::ready) {
            reentry.join();
        } else {
            reentryBlocked = true;
            reentry.detach();
        }
    }

    bool waitForReentries(std::chrono::milliseconds timeout = 1000ms)
    {
        std::unique_lock<std::mutex> lock(completionMutex);
        return completionCondition.wait_for(
            lock, timeout, [this] { return reentriesInFlight.load() == 0; });
    }
};

struct SameThreadCommandUi : IUiNotifier {
    VoiceSession* session = nullptr;
    bool armed = false;
    std::string response;

    void send(const std::string&) override
    {
        if (!session || !armed) {
            return;
        }
        armed = false;
        response = session->handleCommand("STATUS");
    }
};

struct BlockingPartialUi : IUiNotifier {
    mutable std::mutex messagesMutex;
    std::condition_variable messagesCondition;
    std::vector<std::string> messages_;
    std::mutex partialMutex;
    std::condition_variable partialCondition;
    bool partialEntered_ = false;
    bool partialReleased_ = false;

    void send(const std::string& message) override
    {
        if (message.rfind("STREAM_TEXT ", 0) == 0) {
            std::unique_lock<std::mutex> lock(partialMutex);
            partialEntered_ = true;
            partialCondition.notify_all();
            partialCondition.wait(lock, [this] { return partialReleased_; });
        }

        std::lock_guard<std::mutex> lock(messagesMutex);
        messages_.push_back(message);
        messagesCondition.notify_all();
    }

    bool waitForPartialEntered(std::chrono::milliseconds timeout = 1000ms)
    {
        std::unique_lock<std::mutex> lock(partialMutex);
        return partialCondition.wait_for(lock, timeout, [this] { return partialEntered_; });
    }

    void releasePartial()
    {
        std::lock_guard<std::mutex> lock(partialMutex);
        partialReleased_ = true;
        partialCondition.notify_all();
    }

    bool waitForMessage(const std::string& message, std::chrono::milliseconds timeout = 1000ms)
    {
        std::unique_lock<std::mutex> lock(messagesMutex);
        return messagesCondition.wait_for(lock, timeout, [this, &message] {
            return std::find(messages_.begin(), messages_.end(), message) != messages_.end();
        });
    }

    std::vector<std::string> messages() const
    {
        std::lock_guard<std::mutex> lock(messagesMutex);
        return messages_;
    }
};

class TestVoiceSession : public QObject {
    Q_OBJECT

private slots:
    void ctrlStartsRecording();
    void missingModelPromptsOnlyWhenRecordingIsRequested();
    void runtimeSettingsApplyWithoutRestartAndQueueWhileBusy();
    void focusIsRelayedToUi();
    void typedIsRelayedWithoutDisturbingRecording();
    void blurIsRelayedBeforeCancellation();
    void directlyNotifiedBlurCancelsWithoutRelayingFocus();
    void startOnlyStartsFromIdle();
    void stopOnlyFinalizesRecording();
    void recordingDurationLimitFinalizesAndReportsTimeout();
    void keyboardStopOnlyFinalizesMatchingRecording();
    void mouseHoldStopFinalizesAndNotifiesPlugin();
    void mouseHoldStopKeepsSessionAliveForCommit();
    void keyboardHoldRejectedDuringManualRecording();
    void mouseHoldStopStaysResponsiveDuringTranscription();
    void handsFreeConfirmationFailureCancelsRecording();
    void keyboardHoldConfirmationFailureCancelsRecording();
    void keyboardHoldRapidReleaseRepressDoesNotLeakConfirmation();
    void mouseHoldSendsRecordingConfirmation();
    void mouseHoldConfirmationFailureCancelsRecording();
    void handsFreeStopCanRetryAfterFinalizationLaunchFailure();
    void secondCtrlStopsTranscribesAndCommits();
    void transcribeExceptionReturnsToIdle();
    void polisherRewritesTextBeforeCommit();
    void polisherFailureCommitsRawText();
    void livePolishWaitsForFinalTranscript();
    void finalPolishPreservesLatestActiveTail();
    void latePolishDoesNotCrossRecordingSessions();
    void futureConfirmationsDoNotStartPolishDuringRecording();
    void livePolishTimeoutCommitsRawWithoutWaitingForModel();
    void polishTimeoutIsNotReportedWhenCommitFails();
    void recordingAndPolishTimeoutsAreBothReported();
    void cancelDuringPolishAbortsAndDiscards();
    void tooShortAudioIsCancelled();
    void cancelDiscardsRecording();
    void blurWhileRecordingCancelsAndDiscards();
    void liveCtrlStartsPipeline();
    void livePipelineStartFailureRollsBack();
    void beginFailureCancelsAcceptedGeneration_data();
    void beginFailureCancelsAcceptedGeneration();
    void preeditRetriesTransientFailures_data();
    void preeditRetriesTransientFailures();
    void preeditRetryLimitAllowsLaterUpdates();
    void failedPreeditDoesNotSuppressReturningToEarlierText();
    void preeditDoesNotRetryRejectedSession_data();
    void preeditDoesNotRetryRejectedSession();
    void emptyPreeditIsRetried();
    void cancellationStopsPreeditRetries();
    void emptyPartialRetractsPreedit();
    void liveSecondCtrlFinishesAndCommits();
    void previewRemainsUntilCommitWithoutClearRoundTrip();
    void cancelledFinalizationDoesNotCommit();
    void liveEmptyResultDoesNotCommit();
    void liveFinishExceptionReturnsToIdle();
    void liveFinishFailurePreservesRecognizedPreview();
    void liveFinishFailureAfterRetractionDoesNotCommit();
    void cancelledFailedFinalizationDoesNotCommit();
    void liveCancelDiscardsRecording();
    void liveCancelExceptionStillReturnsToIdleAndHidesTooltip();
    void liveBlurCancelsAndDiscards();
    void liveAudioLevelsOnlyFlowDuringRecording();
    void fileRecorderAudioLevelsFlowDuringRecording();
    void copiedAudioLevelCallbackIsSafeAfterDestruction();
    void audioLevelsDoNotWaitForPreedit();
    void livePartialTextUpdatesTooltip();
    void livePreviewDoesNotAffectCommittedText();
    void livePreviewAndCommitUseConfiguredTextFormatting();
    void liveStartExceptionReturnsToIdle();
    void stopReturnsWhileLiveFinishIsBlocked();
    void cancelDuringTranscribingDiscardsFinishedText();
    void ctrlDuringCancellingDoesNotRestartPipeline();
    void cancellingNotificationPrecedesFinalIdle();
    void cancelAfterCommitClaimRemainsResponsive();
    void notifierCanReenterSessionWithoutDeadlock();
    void notifierCanDispatchCommandOnSameThreadWithoutDeadlock();
    void notifierCanDispatchCommandAcrossThreadWithoutDeadlock();
    void partialCompletesBeforeTranscribingNotification();
    void partialCompletesBeforeRecordingCancelIdle();
    void destructorWaitsForBlockedPartialNotification();
    void copiedPartialCallbackIsSafeAfterDestruction();
    void destructorClosesCommitGateBeforeCallbackTeardown();
    void stopBeginsFinalizationBeforePhaseNotification();
    void threadLaunchFailureRestoresRecording();
    void statusReportsEveryPhaseWithoutMutation();
    void staleStatusCannotOvertakeFinalIdle();
    void queuedCancellationStillPrecedesFinalIdle();
    void blurDuringTranscribingDiscardsFinishedText();
    void destructorWaitsForFinalization();
    void partialAfterStopDoesNotRepublishDuringDrain();
    void unknownCommandReturnsError();
};

static Config makeTestConfig()
{
    Config config = Config::defaultConfig();
    // Existing session tests focus on lifecycle behavior, not the default
    // sentence-ending punctuation policy.
    config.punctuationMode = PunctuationMode::NoTrailingPeriod;
    return config;
}

static VoiceSession makeSession(
    FakeRecorder& recorder, FakeAsr& asr, FakeCommitter& committer, FakeUi& ui)
{
    return VoiceSession(makeTestConfig(), recorder, asr, committer, ui);
}

static VoiceSession makeLiveSession(
    FakeLivePipeline& pipeline, FakeCommitter& committer, FakeUi& ui,
    std::chrono::milliseconds polishWait = std::chrono::minutes(5))
{
    return VoiceSession(makeTestConfig(), pipeline, committer, ui, {},
                        std::chrono::minutes(5), polishWait);
}

void TestVoiceSession::missingModelPromptsOnlyWhenRecordingIsRequested()
{
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    const auto modelPath = directory.filePath(QStringLiteral("model.gguf"));
    auto cfg = makeTestConfig();
    cfg.crispModelPath = modelPath.toStdString();
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    VoiceSession session(cfg, pipeline, committer, ui);

    QVERIFY(ui.messages().empty());
    session.handleCommand("FOCUS 100 200 2 18");
    session.handleCommand("STATUS");
    session.handleCommand("STOP");
    QCOMPARE(ui.messages(), (std::vector<std::string>{"FOCUS 100 200 2 18", "IDLE"}));
    ui.clear();

    QCOMPARE(session.handleCommand("START"), std::string("ERR model-not-installed"));
    QCOMPARE(session.state(), SessionState::Idle);
    QCOMPARE(pipeline.starts(), 0);
    QCOMPARE(ui.messages(), (std::vector<std::string>{"MODEL_REQUIRED"}));

    QFile downloaded(modelPath);
    QVERIFY(downloaded.open(QIODevice::WriteOnly));
    downloaded.close();
    ui.clear();
    QCOMPARE(session.handleCommand("START"), std::string("RECORDING"));
    QCOMPARE(pipeline.starts(), 1);
    QCOMPARE(ui.messages(), (std::vector<std::string>{"RECORDING"}));
    session.handleCommand("CANCEL");
}

void TestVoiceSession::runtimeSettingsApplyWithoutRestartAndQueueWhileBusy()
{
    Config config = Config::defaultConfig();
    FakeRecorder recorder;
    FakeAsr asr;
    FakeCommitter committer;
    FakeUi notifier;
    VoiceSession session(config, recorder, asr, committer, notifier);

    Config updated = config;
    updated.pwRecord.source = "test.microphone";
    updated.noiseSuppression = true;
    updated.streamStepMs = 750;
    updated.punctuationMode = PunctuationMode::NoTrailingPeriod;
    QCOMPARE(session.applyRuntimeSettings(updated), std::string("OK"));
    QCOMPARE(recorder.runtimeConfigUpdates, 1);
    QCOMPARE(recorder.runtimeConfig.pwRecord.source, std::string("test.microphone"));
    QCOMPARE(recorder.runtimeConfig.streamStepMs, 750);
    QCOMPARE(recorder.starts(), 0);

    QCOMPARE(session.handleCommand("START"), std::string("RECORDING"));
    Config duringRecording = updated;
    duringRecording.pwRecord.source = "test.next-microphone";
    QCOMPARE(session.applyRuntimeSettings(duringRecording), std::string("BUSY"));
    QCOMPARE(recorder.runtimeConfig.pwRecord.source, std::string("test.microphone"));
    session.handleCommand("CANCEL");
}

void TestVoiceSession::ctrlStartsRecording()
{
    FakeRecorder recorder;
    FakeAsr asr;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    QCOMPARE(
        QString::fromStdString(session.handleCommand("CTRL_DOWN")), QStringLiteral("RECORDING"));
    QCOMPARE(recorder.starts(), 1);
    QCOMPARE(session.state(), SessionState::Recording);
    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("RECORDING"));
}

void TestVoiceSession::focusIsRelayedToUi()
{
    // Focus and caret reports only feed the UI host; they never touch the
    // session. Malformed geometry is relayed as focus without a caret.
    FakeRecorder recorder;
    FakeAsr asr;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    QCOMPARE(QString::fromStdString(session.handleCommand("FOCUS 120 240 2 18")),
        QStringLiteral("OK"));
    QCOMPARE(QString::fromStdString(session.handleCommand("CARET -5 30 0 20")),
        QStringLiteral("OK"));
    session.handleCommand("FOCUS");
    session.handleCommand("CARET 1 2 three 4");
    session.handleCommand("CARET 1 2 3 0");
    QCOMPARE(ui.messages(),
        (std::vector<std::string> { "FOCUS 120 240 2 18", "CARET -5 30 0 20", "FOCUS",
            "CARET", "CARET" }));
    QCOMPARE(session.state(), SessionState::Idle);
    QCOMPARE(recorder.starts(), 0);

    QCOMPARE(
        QString::fromStdString(session.handleCommand("CTRL_DOWN")), QStringLiteral("RECORDING"));
}

void TestVoiceSession::typedIsRelayedWithoutDisturbingRecording()
{
    FakeRecorder recorder;
    FakeAsr asr;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    QCOMPARE(QString::fromStdString(session.handleCommand("TYPED")), QStringLiteral("OK"));
    QCOMPARE(ui.messages(), std::vector<std::string> { "TYPED" });

    session.handleCommand("CTRL_DOWN");
    ui.clear();
    session.handleCommand("TYPED");
    QCOMPARE(ui.messages(), std::vector<std::string> { "TYPED" });
    QCOMPARE(session.state(), SessionState::Recording);
}

void TestVoiceSession::blurIsRelayedBeforeCancellation()
{
    FakeRecorder recorder;
    FakeAsr asr;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    session.handleCommand("CTRL_DOWN");
    ui.clear();
    session.handleCommand("BLUR");
    QCOMPARE(ui.messages(), (std::vector<std::string> { "BLUR", "IDLE" }));
}

void TestVoiceSession::directlyNotifiedBlurCancelsWithoutRelayingFocus()
{
    FakeRecorder recorder;
    FakeAsr asr;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    session.handleCommand("START");
    ui.clear();
    QCOMPARE(QString::fromStdString(session.handleCommand("BLUR ui-notified")),
        QStringLiteral("TOOLTIP hide"));
    QCOMPARE(recorder.stops(), 1);
    QCOMPARE(session.state(), SessionState::Idle);
    QVERIFY(committer.texts().empty());
    QCOMPARE(ui.messages(), (std::vector<std::string> { "IDLE" }));
}

void TestVoiceSession::startOnlyStartsFromIdle()
{
    FakeRecorder recorder;
    FakeAsr asr;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    QCOMPARE(QString::fromStdString(session.handleCommand("START")), QStringLiteral("RECORDING"));
    QCOMPARE(recorder.starts(), 1);

    // A second START never toggles the running recording off.
    QCOMPARE(QString::fromStdString(session.handleCommand("START")), QStringLiteral("RECORDING"));
    QCOMPARE(recorder.starts(), 1);
    QCOMPARE(recorder.stops(), 0);
    QCOMPARE(session.state(), SessionState::Recording);
}

void TestVoiceSession::stopOnlyFinalizesRecording()
{
    FakeRecorder recorder;
    FakeAsr asr("按住说话");
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    // STOP while idle must not start a session.
    QCOMPARE(QString::fromStdString(session.handleCommand("STOP")), QStringLiteral("IDLE"));
    QCOMPARE(recorder.starts(), 0);
    QVERIFY(ui.messages().empty());

    session.handleCommand("START");
    QCOMPARE(QString::fromStdString(session.handleCommand("STOP")), QStringLiteral("TRANSCRIBING"));
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QCOMPARE(committer.texts(), std::vector<std::string> { "按住说话" });

    QCOMPARE(QString::fromStdString(session.handleCommand("STOP")), QStringLiteral("IDLE"));
    QCOMPARE(recorder.starts(), 1);
}

namespace {

struct KeyboardCommitter : FakeCommitter {
    std::uint64_t request = 0;
    std::uint64_t generation = 0;
    std::uint64_t confirmedGeneration = 0;
    std::uint64_t finishedGeneration = 0;
    std::uint64_t holdEndGeneration = 0;
    bool acceptConfirmation = true;
    int confirmations = 0;

    std::pair<bool, std::string> beginKeyboardVoiceSession(std::uint64_t session, std::uint64_t token) override
    {
        generation = session;
        request = token;
        return {true, "OK"};
    }

    std::pair<bool, std::string> beginMouseHoldVoiceSession(std::uint64_t session) override
    {
        generation = session;
        return {true, "OK"};
    }

    bool confirmHandsFreeRecording(std::uint64_t session) override
    {
        confirmedGeneration = session;
        ++confirmations;
        return acceptConfirmation;
    }

    void finishHandsFreeRecording(std::uint64_t session) override
    {
        finishedGeneration = session;
    }

    void notifyHoldEnd(std::uint64_t session) override
    {
        holdEndGeneration = session;
    }
};

} // namespace

void TestVoiceSession::recordingDurationLimitFinalizesAndReportsTimeout()
{
    FakeRecorder recorder;
    FakeAsr asr("duration limited");
    FakeCommitter committer;
    FakeUi ui;
    VoiceSession session(makeTestConfig(), recorder, asr, committer, ui, {}, 25ms);

    QCOMPARE(session.handleCommand("START"), std::string("RECORDING"));
    QVERIFY(ui.waitForMessage("RECORDING_TIMEOUT", 2000ms));
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QCOMPARE(recorder.stops(), 1);
    QCOMPARE(committer.texts(), (std::vector<std::string>{"duration limited"}));
}

void TestVoiceSession::keyboardStopOnlyFinalizesMatchingRecording()
{
    FakeRecorder recorder;
    FakeAsr asr;
    KeyboardCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    QCOMPARE(session.handleCommand("START_HANDS_FREE 0"), "ERR invalid-recording-request");
    QCOMPARE(session.handleCommand("START"), "RECORDING");
    QCOMPARE(session.handleCommand("START_HANDS_FREE 42"), "RECORDING");
    QCOMPARE(session.handleCommand("STOP_KEY 42"), "RECORDING");
    QCOMPARE(committer.confirmedGeneration, std::uint64_t(0));
    session.handleCommand("CANCEL");

    QCOMPARE(session.handleCommand("START_HANDS_FREE 43"), "RECORDING");
    QCOMPARE(committer.request, std::uint64_t(43));
    QVERIFY(committer.generation != 0);
    QCOMPARE(committer.confirmedGeneration, committer.generation);
    QCOMPARE(session.handleCommand("START_MOUSE 43"), "RECORDING");
    QCOMPARE(session.handleCommand("STOP_MOUSE 43"), "RECORDING");
    QCOMPARE(session.handleCommand("CANCEL_MOUSE 43"), "RECORDING");
    QCOMPARE(session.handleCommand("STOP_KEY 42"), "RECORDING");
    QCOMPARE(session.handleCommand("STOP_KEY 43"), "TRANSCRIBING");
    QCOMPARE(committer.finishedGeneration, committer.generation);
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QCOMPARE(committer.texts(), std::vector<std::string>{"hello"});

    QCOMPARE(session.handleCommand("START_KEY_HOLD 44"), "RECORDING");
    QCOMPARE(committer.request, std::uint64_t(44));
    QCOMPARE(committer.confirmedGeneration, committer.generation);
    QCOMPARE(session.handleCommand("STOP_KEY 43"), "RECORDING");
    QCOMPARE(session.handleCommand("STOP_KEY 44"), "TRANSCRIBING");
    QTRY_COMPARE(session.state(), SessionState::Idle);

    QCOMPARE(session.handleCommand("START_MOUSE 45"), "RECORDING");
    QCOMPARE(session.handleCommand("STOP_KEY 45"), "RECORDING");
    QCOMPARE(session.handleCommand("CANCEL_MOUSE 46"), "RECORDING");
    QCOMPARE(session.handleCommand("CANCEL_MOUSE 45"), "CANCELLED");
    QCOMPARE(session.state(), SessionState::Idle);
}

void TestVoiceSession::mouseHoldStopFinalizesAndNotifiesPlugin()
{
    FakeRecorder recorder;
    FakeAsr asr;
    KeyboardCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    QCOMPARE(session.handleCommand("START_MOUSE 61"), "RECORDING");
    QVERIFY(committer.generation != 0);
    QCOMPARE(committer.finishedGeneration, std::uint64_t(0));
    QCOMPARE(committer.holdEndGeneration, std::uint64_t(0));
    QCOMPARE(session.handleCommand("STOP_MOUSE 61"), "TRANSCRIBING");
    QCOMPARE(committer.finishedGeneration, std::uint64_t(0));
    QCOMPARE(committer.holdEndGeneration, committer.generation);
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QCOMPARE(committer.texts(), std::vector<std::string>{"hello"});
}

void TestVoiceSession::mouseHoldStopKeepsSessionAliveForCommit()
{
    // Regression test for corr-3: after STOP_MOUSE sends VOICE_HOLD_END to the
    // plugin, the session must remain alive (Transcribing, not cancelled) so
    // the ASR result can still be committed.  The plugin sets
    // handsFreeFinalizing_ on receiving HoldEnd; this test verifies the
    // server-side contract that HoldEnd does not cancel the session.
    FakeRecorder recorder;
    FakeAsr asr;
    KeyboardCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    QCOMPARE(session.handleCommand("START_MOUSE 71"), "RECORDING");
    QVERIFY(committer.generation != 0);
    const auto gen = committer.generation;

    QCOMPARE(session.handleCommand("STOP_MOUSE 71"), "TRANSCRIBING");
    QCOMPARE(committer.holdEndGeneration, gen);
    QCOMPARE(committer.finishedGeneration, std::uint64_t(0));

    // Session must be in Transcribing, not cancelled.
    QCOMPARE(session.state(), SessionState::Transcribing);

    // No CANCELLING notification should have been sent.
    const auto msgs = ui.messages();
    QVERIFY2(std::find(msgs.begin(), msgs.end(), "CANCELLING") == msgs.end(),
             "Session was cancelled after HoldEnd instead of staying alive for commit");

    // The ASR result must still be committed.
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QCOMPARE(committer.texts(), (std::vector<std::string>{"hello"}));
}

void TestVoiceSession::keyboardHoldRejectedDuringManualRecording()
{
    // Regression test for corr-4: when a manual recording is in progress,
    // START_KEY_HOLD must be rejected (server returns the current phase name
    // instead of starting a new session).  The plugin relies on this contract:
    // no VOICE_BEGIN is sent, so the plugin must not treat the hold request as
    // an active recording session and must not swallow unrelated keys.
    FakeRecorder recorder;
    FakeAsr asr;
    KeyboardCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    QCOMPARE(session.handleCommand("START"), "RECORDING");
    QCOMPARE(recorder.starts(), 1);

    // START_KEY_HOLD while manual recording is active must NOT start a new
    // keyboard hold session.  The server returns the current phase name
    // ("RECORDING") instead of starting — no VOICE_BEGIN is sent to the
    // plugin, so the plugin must not treat the hold as active.
    QCOMPARE(session.handleCommand("START_KEY_HOLD 42"), "RECORDING");
    QCOMPARE(recorder.starts(), 1);
    QCOMPARE(committer.request, std::uint64_t(0));
    QCOMPARE(session.state(), SessionState::Recording);

    // Clean up.
    QCOMPARE(session.handleCommand("CANCEL"), "CANCELLED");
    QTRY_COMPARE(session.state(), SessionState::Idle);
}

void TestVoiceSession::mouseHoldStopStaysResponsiveDuringTranscription()
{
    // Regression test for corr-4: after mouse hold stop, the session must
    // remain responsive during Transcribing so that user input (e.g. Enter)
    // is not lost.  The plugin sets handsFreeFinalizing_ on receiving
    // VOICE_HOLD_END; this test verifies the server-side contract that the
    // session stays alive, responds to commands, and still commits the result.
    FakeRecorder recorder;
    FakeAsr asr;
    KeyboardCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    QCOMPARE(session.handleCommand("START_MOUSE 71"), "RECORDING");
    QVERIFY(committer.generation != 0);
    const auto gen = committer.generation;

    QCOMPARE(session.handleCommand("STOP_MOUSE 71"), "TRANSCRIBING");
    QCOMPARE(committer.holdEndGeneration, gen);
    QCOMPARE(session.state(), SessionState::Transcribing);

    // The session must remain responsive during Transcribing — CTRL_DOWN
    // returns the current phase without restarting or cancelling.
    QCOMPARE(session.handleCommand("CTRL_DOWN"), "TRANSCRIBING");
    QCOMPARE(session.state(), SessionState::Transcribing);

    // The ASR result must still be committed.
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QCOMPARE(committer.texts(), (std::vector<std::string>{"hello"}));
}

void TestVoiceSession::handsFreeStopCanRetryAfterFinalizationLaunchFailure()
{
    FakeLivePipeline pipeline;
    KeyboardCommitter committer;
    FakeUi ui;
    int attempts = 0;
    VoiceSession session(makeTestConfig(), pipeline, committer, ui, [&](std::function<void()> finish) {
        if (++attempts == 1) {
            throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
        }
        return std::thread(std::move(finish));
    });
    QCOMPARE(session.handleCommand("START_HANDS_FREE 55"), "RECORDING");
    QVERIFY(session.handleCommand("STOP_KEY 55").rfind("ERR ", 0) == 0);
    QCOMPARE(session.state(), SessionState::Recording);
    QCOMPARE(committer.confirmations, 2);
    QCOMPARE(committer.confirmedGeneration, committer.generation);
    QCOMPARE(session.handleCommand("STOP_KEY 55"), "TRANSCRIBING");
    QTRY_COMPARE(session.state(), SessionState::Idle);
}

void TestVoiceSession::handsFreeConfirmationFailureCancelsRecording()
{
    FakeRecorder recorder;
    FakeAsr asr;
    KeyboardCommitter committer;
    committer.acceptConfirmation = false;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    QCOMPARE(session.handleCommand("START_HANDS_FREE 51"), "ERR recording-confirmation-failed");
    QCOMPARE(session.state(), SessionState::Idle);
    QCOMPARE(recorder.starts(), 1);
    QCOMPARE(recorder.stops(), 1);
    QVERIFY(committer.texts().empty());
    QCOMPARE(session.handleCommand("STOP_KEY 51"), "IDLE");
}

void TestVoiceSession::keyboardHoldConfirmationFailureCancelsRecording()
{
    FakeRecorder recorder;
    FakeAsr asr;
    KeyboardCommitter committer;
    committer.acceptConfirmation = false;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    QCOMPARE(session.handleCommand("START_KEY_HOLD 61"), "ERR recording-confirmation-failed");
    QCOMPARE(session.state(), SessionState::Idle);
    QCOMPARE(recorder.starts(), 1);
    QCOMPARE(recorder.stops(), 1);
    QVERIFY(committer.texts().empty());
    QCOMPARE(session.handleCommand("STOP_KEY 61"), "IDLE");
}


void TestVoiceSession::keyboardHoldRapidReleaseRepressDoesNotLeakConfirmation()
{
    // Rapid keyboard-hold release+repress must not
    // let a stale VOICE_RECORDING from the old session enable key blocking for
    // the new request.  The server must send a fresh confirmation for each
    // session, and each session must transcribe and commit independently.
    FakeRecorder recorder;
    FakeAsr asr;
    KeyboardCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    // First keyboard-hold session (request 42).
    QCOMPARE(session.handleCommand("START_KEY_HOLD 42"), "RECORDING");
    QCOMPARE(committer.request, std::uint64_t(42));
    QVERIFY(committer.generation != 0);
    QCOMPARE(committer.confirmations, 1);
    QCOMPARE(committer.confirmedGeneration, committer.generation);

    // Stop the first session.
    QCOMPARE(session.handleCommand("STOP_KEY 42"), "TRANSCRIBING");
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QCOMPARE(committer.texts(), std::vector<std::string>{"hello"});

    // Second keyboard-hold session (request 43) — must get its own confirmation.
    QCOMPARE(session.handleCommand("START_KEY_HOLD 43"), "RECORDING");
    QCOMPARE(committer.request, std::uint64_t(43));
    QVERIFY(committer.generation != 0);
    QCOMPARE(committer.confirmations, 2);
    QCOMPARE(committer.confirmedGeneration, committer.generation);

    QCOMPARE(session.handleCommand("STOP_KEY 43"), "TRANSCRIBING");
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QCOMPARE(committer.texts(), (std::vector<std::string>{"hello", "hello"}));
}

void TestVoiceSession::mouseHoldSendsRecordingConfirmation()
{
    // Mouse-hold recording must receive a
    // VOICE_RECORDING confirmation (confirmHandsFreeRecording) before the
    // plugin enables key blocking.  Previously the server only sent
    // confirmations for HandsFree and KeyboardHold, not MouseHold.
    FakeRecorder recorder;
    FakeAsr asr;
    KeyboardCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    QCOMPARE(session.handleCommand("START_MOUSE 71"), "RECORDING");
    QVERIFY(committer.generation != 0);
    QCOMPARE(committer.confirmations, 1);
    QCOMPARE(committer.confirmedGeneration, committer.generation);
    QCOMPARE(committer.holdEndGeneration, std::uint64_t(0));

    QCOMPARE(session.handleCommand("STOP_MOUSE 71"), "TRANSCRIBING");
    QCOMPARE(committer.holdEndGeneration, committer.generation);
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QCOMPARE(committer.texts(), std::vector<std::string>{"hello"});
}

void TestVoiceSession::mouseHoldConfirmationFailureCancelsRecording()
{
    // If the VOICE_RECORDING confirmation fails for
    // a mouse-hold session, the server must cancel the recording so the plugin
    // never enters a state where keys are swallowed without active recording.
    FakeRecorder recorder;
    FakeAsr asr;
    KeyboardCommitter committer;
    committer.acceptConfirmation = false;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    QCOMPARE(session.handleCommand("START_MOUSE 81"), "ERR recording-confirmation-failed");
    QCOMPARE(session.state(), SessionState::Idle);
    QCOMPARE(recorder.starts(), 1);
    QCOMPARE(recorder.stops(), 1);
    QVERIFY(committer.texts().empty());
    QCOMPARE(session.handleCommand("STOP_MOUSE 81"), "IDLE");
}

void TestVoiceSession::secondCtrlStopsTranscribesAndCommits()
{
    FakeRecorder recorder;
    FakeAsr asr("离线语音输入");
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    session.handleCommand("CTRL_DOWN");

    QCOMPARE(
        QString::fromStdString(session.handleCommand("CTRL_DOWN")), QStringLiteral("TRANSCRIBING"));
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QCOMPARE(recorder.stops(), 1);
    const auto audioPaths = asr.audioPaths();
    QCOMPARE(audioPaths.size(), size_t(1));
    QCOMPARE(audioPaths.front(), recorder.path);
    const auto texts = committer.texts();
    QCOMPARE(texts.size(), size_t(1));
    QCOMPARE(QString::fromStdString(texts.front()), QStringLiteral("离线语音输入"));
    const auto messages = ui.messages();
    QCOMPARE(
        QString::fromStdString(messages.at(messages.size() - 2)), QStringLiteral("TRANSCRIBING"));
    QCOMPARE(QString::fromStdString(messages.back()), QStringLiteral("IDLE"));
}

void TestVoiceSession::polisherRewritesTextBeforeCommit()
{
    FakeRecorder recorder;
    FakeAsr asr("嗯那个离线语音输入");
    FakeCommitter committer;
    FakeUi ui;
    FakePolisher polisher;
    auto session = makeSession(recorder, asr, committer, ui);
    session.setTextPolisher(&polisher);

    session.handleCommand("CTRL_DOWN");
    session.handleCommand("CTRL_DOWN");
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QCOMPARE(polisher.inputs(), std::vector<std::string> { "嗯那个离线语音输入" });
    QCOMPARE(committer.texts(), std::vector<std::string> { "polished:嗯那个离线语音输入" });
}

void TestVoiceSession::polisherFailureCommitsRawText()
{
    FakeRecorder recorder;
    FakeAsr asr("离线语音输入");
    FakeCommitter committer;
    FakeUi ui;
    FakePolisher polisher;
    polisher.throwOnPolish = true;
    auto session = makeSession(recorder, asr, committer, ui);
    session.setTextPolisher(&polisher);

    session.handleCommand("CTRL_DOWN");
    session.handleCommand("CTRL_DOWN");
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QCOMPARE(committer.texts(), std::vector<std::string> { "离线语音输入" });
}

void TestVoiceSession::livePolishWaitsForFinalTranscript()
{
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    FakePolisher polisher;
    auto session = makeLiveSession(pipeline, committer, ui);
    session.setTextPolisher(&polisher);
    session.handleCommand("START");
    pipeline.busy(true);
    pipeline.confirm("first");
    QTest::qWait(30);
    QVERIFY(polisher.inputs().empty());
    pipeline.busy(false);
    pipeline.confirm("first second");
    QTest::qWait(30);
    QVERIFY(polisher.inputs().empty());

    pipeline.result = "first second tail";
    session.handleCommand("STOP");
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QCOMPARE(polisher.inputs(), (std::vector<std::string>{"first second tail"}));
    QCOMPARE(committer.texts(), (std::vector<std::string>{"polished:first second tail"}));
}

void TestVoiceSession::finalPolishPreservesLatestActiveTail()
{
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    GatedPolisher polisher;
    auto session = makeLiveSession(pipeline, committer, ui, 1s);
    ScopeExit release{[&] { polisher.release(); }};
    session.setTextPolisher(&polisher);
    session.handleCommand("START");
    const auto callback = pipeline.callback();
    callback("first tail1");
    pipeline.confirm("first");
    callback("first tail2");
    callback("first tail3");
    pipeline.result = "first tail3";
    session.handleCommand("STOP");
    QVERIFY(polisher.waitForEntered());
    QCOMPARE(polisher.inputs(), (std::vector<std::string>{"first tail3"}));
    QCOMPARE(committer.preedits().back(), std::string("first tail3"));
    polisher.release();
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QCOMPARE(committer.texts(), (std::vector<std::string>{"polished:first tail3"}));
    const auto finalMessages = ui.messages();
    QVERIFY(std::find(finalMessages.begin(), finalMessages.end(),
                      "STREAM_TEXT polished:first tail3") == finalMessages.end());
    const auto versions = committer.preeditVersions();
    QVERIFY(!versions.empty());
    for (size_t i = 1; i < versions.size(); ++i) {
        QCOMPARE(versions[i].first, versions.front().first);
        QVERIFY(versions[i].second > versions[i - 1].second);
    }
    const size_t updates = committer.preedits().size();
    callback("late preview");
    QCOMPARE(committer.preedits().size(), updates);
}

void TestVoiceSession::latePolishDoesNotCrossRecordingSessions()
{
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    GatedPolisher polisher;
    auto session = makeLiveSession(pipeline, committer, ui, 1s);
    ScopeExit release{[&] { polisher.release(); }};
    session.setTextPolisher(&polisher);
    session.handleCommand("START");
    pipeline.callback()("old tail");
    pipeline.result = "old tail";
    session.handleCommand("STOP");
    QVERIFY(polisher.waitForEntered());
    QCOMPARE(polisher.inputs(), (std::vector<std::string>{"old tail"}));
    QCOMPARE(QString::fromStdString(session.handleCommand("CANCEL")), QStringLiteral("CANCELLED"));
    QTRY_COMPARE(session.state(), SessionState::Idle);

    const size_t beforeNewSession = committer.preedits().size();
    pipeline.result = "new active";
    session.handleCommand("START");
    pipeline.callback()("new active");
    session.handleCommand("STOP");
    polisher.release();
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QCOMPARE(polisher.inputs(), (std::vector<std::string>{"old tail", "new active"}));
    QCOMPARE(committer.texts(), (std::vector<std::string>{"polished:new active"}));
    const auto previews = committer.preedits();
    for (size_t i = beforeNewSession; i < previews.size(); ++i) {
        QVERIFY(previews[i].find("old") == std::string::npos);
    }
}

void TestVoiceSession::futureConfirmationsDoNotStartPolishDuringRecording()
{
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    FakePolisher polisher;
    auto session = makeLiveSession(pipeline, committer, ui);
    session.setTextPolisher(&polisher);
    session.handleCommand("START");
    const auto callback = pipeline.callback();
    callback("first mid");
    pipeline.confirm("first");
    pipeline.confirm("first second");
    pipeline.confirm("first second third");
    QTest::qWait(30);
    QVERIFY(polisher.inputs().empty());
    QCOMPARE(committer.preedits().back(), std::string("first mid"));

    callback("first second third tail");
    pipeline.result = "first second third tail";
    session.handleCommand("STOP");
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QCOMPARE(polisher.inputs(), (std::vector<std::string>{"first second third tail"}));
    QCOMPARE(committer.texts(), (std::vector<std::string>{"polished:first second third tail"}));
}

void TestVoiceSession::livePolishTimeoutCommitsRawWithoutWaitingForModel()
{
    struct SlowPolisher : ITextPolisher {
        std::mutex mutex;
        std::condition_variable condition;
        bool entered = false;
        bool released = false;
        std::string polish(const std::string& text, const std::function<bool()>&) override
        {
            std::unique_lock<std::mutex> lock(mutex);
            entered = true;
            condition.notify_all();
            condition.wait(lock, [&] { return released; });
            return "late:" + text;
        }
        void release()
        {
            std::lock_guard<std::mutex> lock(mutex);
            released = true;
            condition.notify_all();
        }
        bool waitForEntered()
        {
            std::unique_lock<std::mutex> lock(mutex);
            return condition.wait_for(lock, 1s, [&] { return entered; });
        }
    } polisher;
    FakeLivePipeline pipeline;
    pipeline.result = "blocked";
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui, 1500ms);
    ScopeExit release{[&] { polisher.release(); }};
    session.setTextPolisher(&polisher);
    session.handleCommand("START");
    pipeline.result = "blocked";
    const auto started = std::chrono::steady_clock::now();
    session.handleCommand("STOP");
    QVERIFY(polisher.waitForEntered());
    QTRY_COMPARE_WITH_TIMEOUT(session.state(), SessionState::Idle, 2500);
    QVERIFY(std::chrono::steady_clock::now() - started < 2500ms);
    QVERIFY(ui.waitForMessage("POLISH_TIMEOUT"));
    QVERIFY(ui.waitForMessage("IDLE"));
    const auto firstMessages = ui.messages();
    const auto timeoutMessage = std::find(firstMessages.begin(), firstMessages.end(), "POLISH_TIMEOUT");
    const auto firstIdle = std::find(firstMessages.begin(), firstMessages.end(), "IDLE");
    QVERIFY(timeoutMessage != firstMessages.end());
    QVERIFY(firstIdle != firstMessages.end());
    QVERIFY(timeoutMessage < firstIdle);
    QCOMPARE(committer.texts(), (std::vector<std::string>{"blocked"}));
    polisher.release();
    pipeline.result = "next";
    session.handleCommand("START");
    session.handleCommand("STOP");
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QCOMPARE(committer.texts(), (std::vector<std::string>{"blocked", "late:next"}));
}

void TestVoiceSession::polishTimeoutIsNotReportedWhenCommitFails()
{
    struct SlowPolisher : ITextPolisher {
        std::mutex mutex;
        std::condition_variable condition;
        bool entered = false;
        bool released = false;
        std::string polish(const std::string&, const std::function<bool()>&) override
        {
            std::unique_lock<std::mutex> lock(mutex);
            entered = true;
            condition.notify_all();
            condition.wait(lock, [&] { return released; });
            return {};
        }
        void release()
        {
            std::lock_guard<std::mutex> lock(mutex);
            released = true;
            condition.notify_all();
        }
        bool waitForEntered()
        {
            std::unique_lock<std::mutex> lock(mutex);
            return condition.wait_for(lock, 1s, [&] { return entered; });
        }
    } polisher;
    FakeLivePipeline pipeline;
    pipeline.result = "text";
    FakeCommitter committer;
    committer.ret = {false, "commit failed"};
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui, 1500ms);
    ScopeExit release{[&] { polisher.release(); }};
    session.setTextPolisher(&polisher);
    session.handleCommand("START");

    session.handleCommand("STOP");
    QVERIFY(polisher.waitForEntered());
    QTRY_COMPARE_WITH_TIMEOUT(session.state(), SessionState::Idle, 2500);
    QVERIFY(ui.waitForMessage("IDLE"));
    const auto messages = ui.messages();
    QVERIFY(std::find(messages.begin(), messages.end(), "POLISH_TIMEOUT") == messages.end());
    polisher.release();
}

void TestVoiceSession::recordingAndPolishTimeoutsAreBothReported()
{
    struct SlowPolisher : ITextPolisher {
        std::mutex mutex;
        std::condition_variable condition;
        bool entered = false;
        bool released = false;
        std::string polish(const std::string&, const std::function<bool()>&) override
        {
            std::unique_lock<std::mutex> lock(mutex);
            entered = true;
            condition.notify_all();
            condition.wait(lock, [&] { return released; });
            return {};
        }
        void release()
        {
            std::lock_guard<std::mutex> lock(mutex);
            released = true;
            condition.notify_all();
        }
        bool waitForEntered()
        {
            std::unique_lock<std::mutex> lock(mutex);
            return condition.wait_for(lock, 1s, [&] { return entered; });
        }
    } polisher;
    FakeLivePipeline pipeline;
    pipeline.result = "text";
    FakeCommitter committer;
    FakeUi ui;
    VoiceSession session(makeTestConfig(), pipeline, committer, ui, {}, 60ms, 1500ms);
    ScopeExit release{[&] { polisher.release(); }};
    session.setTextPolisher(&polisher);
    session.handleCommand("START");
    QVERIFY(polisher.waitForEntered());

    QTRY_COMPARE_WITH_TIMEOUT(session.state(), SessionState::Idle, 3000);
    QVERIFY(ui.waitForMessage("RECORDING_TIMEOUT"));
    QVERIFY(ui.waitForMessage("POLISH_TIMEOUT"));
    QVERIFY(ui.waitForMessage("IDLE"));
    const auto messages = ui.messages();
    const auto recordingTimeout = std::find(messages.begin(), messages.end(), "RECORDING_TIMEOUT");
    const auto polishTimeout = std::find(messages.begin(), messages.end(), "POLISH_TIMEOUT");
    const auto idle = std::find(messages.begin(), messages.end(), "IDLE");
    QVERIFY(recordingTimeout < polishTimeout);
    QVERIFY(polishTimeout < idle);
    QCOMPARE(committer.texts(), (std::vector<std::string>{"text"}));
    polisher.release();
}

void TestVoiceSession::cancelDuringPolishAbortsAndDiscards()
{
    FakeRecorder recorder;
    FakeAsr asr("must be discarded");
    FakeCommitter committer;
    FakeUi ui;
    FakePolisher polisher;
    polisher.blockUntilAbort = true;
    auto session = makeSession(recorder, asr, committer, ui);
    session.setTextPolisher(&polisher);

    session.handleCommand("CTRL_DOWN");
    session.handleCommand("CTRL_DOWN");
    QVERIFY(polisher.waitForEntered());

    QCOMPARE(QString::fromStdString(session.handleCommand("CANCEL")),
        QStringLiteral("CANCELLED"));
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QTRY_VERIFY(polisher.sawAbort());
    QVERIFY(committer.texts().empty());
}

void TestVoiceSession::transcribeExceptionReturnsToIdle()
{
    FakeRecorder recorder;
    FakeAsr asr;
    asr.throwOnTranscribe = true;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    session.handleCommand("CTRL_DOWN");

    QCOMPARE(
        QString::fromStdString(session.handleCommand("CTRL_DOWN")), QStringLiteral("TRANSCRIBING"));
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QVERIFY(committer.texts().empty());
    const auto messages = ui.messages();
    QVERIFY(std::find(messages.begin(), messages.end(), "NO_SPEECH") == messages.end());
    QCOMPARE(
        QString::fromStdString(messages.at(messages.size() - 2)), QStringLiteral("TRANSCRIBING"));
    QCOMPARE(QString::fromStdString(messages.back()), QStringLiteral("IDLE"));
}

void TestVoiceSession::tooShortAudioIsCancelled()
{
    FakeRecorder recorder;
    recorder.path.clear();
    FakeAsr asr;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    session.handleCommand("CTRL_DOWN");
    QCOMPARE(
        QString::fromStdString(session.handleCommand("CTRL_DOWN")), QStringLiteral("TRANSCRIBING"));
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QCOMPARE(recorder.stops(), 1);
    QVERIFY(committer.texts().empty());
}

void TestVoiceSession::cancelDiscardsRecording()
{
    // The capsule's X button sends CANCEL: stop the recorder, discard the
    // audio, never transcribe/commit, and emit IDLE so the UI hides.
    FakeRecorder recorder;
    FakeAsr asr;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    session.handleCommand("CTRL_DOWN");
    ui.clear();

    QCOMPARE(QString::fromStdString(session.handleCommand("CANCEL")), QStringLiteral("CANCELLED"));
    QCOMPARE(recorder.stops(), 1);
    QVERIFY(asr.audioPaths().empty());
    QVERIFY(committer.texts().empty());
    QCOMPARE(session.state(), SessionState::Idle);
    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("IDLE"));
}

void TestVoiceSession::blurWhileRecordingCancelsAndDiscards()
{
    FakeRecorder recorder;
    FakeAsr asr;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    session.handleCommand("CTRL_DOWN");
    QCOMPARE(QString::fromStdString(session.handleCommand("BLUR")), QStringLiteral("TOOLTIP hide"));
    QCOMPARE(recorder.stops(), 1);
    QVERIFY(committer.texts().empty());
    QCOMPARE(session.state(), SessionState::Idle);
    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("IDLE"));
}

void TestVoiceSession::liveCtrlStartsPipeline()
{
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);

    QCOMPARE(
        QString::fromStdString(session.handleCommand("CTRL_DOWN")), QStringLiteral("RECORDING"));
    QCOMPARE(pipeline.starts(), 1);
    QCOMPARE(session.state(), SessionState::Recording);
    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("RECORDING"));
}

void TestVoiceSession::livePipelineStartFailureRollsBack()
{
    FakeLivePipeline pipeline;
    pipeline.throwOnStart = true;
    struct BindingCommitter : FakeCommitter {
        std::uint64_t bound = 0;
        bool cancelled = false;

        std::pair<bool, std::string> beginVoiceSession(std::uint64_t generation) override
        {
            bound = generation;
            return {true, "OK"};
        }
        std::pair<bool, std::string> cancelVoiceSession(std::uint64_t generation) override
        {
            cancelled = bound != 0 && bound == generation;
            return {cancelled, cancelled ? "OK" : "no binding"};
        }
    } committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);

    QVERIFY(session.handleCommand("CTRL_DOWN").rfind("ERR ", 0) == 0);
    QCOMPARE(session.state(), SessionState::Idle);
    QCOMPARE(pipeline.starts(), 1);
    QCOMPARE(pipeline.cancels(), 1);
    QVERIFY(committer.cancelled);
    const auto messages = ui.messages();
    QVERIFY(std::find(messages.begin(), messages.end(), "MICROPHONE_BUSY") == messages.end());
}

void TestVoiceSession::beginFailureCancelsAcceptedGeneration_data()
{
    QTest::addColumn<bool>("throws");
    QTest::addColumn<QString>("failure");
    QTest::newRow("ack-timeout") << false << QStringLiteral("timeout");
    QTest::newRow("exception-after-binding") << true << QStringLiteral("begin transport failed");
    QTest::newRow("empty-error") << false << QString();
}

void TestVoiceSession::beginFailureCancelsAcceptedGeneration()
{
    QFETCH(bool, throws);
    QFETCH(QString, failure);
    struct BoundCommitter : FakeCommitter {
        std::uint64_t bound = 0;
        std::uint64_t failedGeneration = 0;
        std::vector<std::uint64_t> cancellations;
        bool failFirst = true;
        bool throws = false;
        std::string failure;
        std::pair<bool, std::string> beginVoiceSession(std::uint64_t generation) override
        {
            if (bound) return {false, "voice-session-active"};
            bound = generation;
            if (failFirst) {
                failFirst = false;
                failedGeneration = generation;
                if (throws) throw std::runtime_error(failure);
                return {false, failure};
            }
            return {true, "OK"};
        }
        std::pair<bool, std::string> cancelVoiceSession(std::uint64_t generation) override
        {
            cancellations.push_back(generation);
            if (bound == generation) bound = 0;
            return {true, "OK"};
        }
    } committer;
    committer.throws = throws;
    committer.failure = failure.toStdString();
    FakeLivePipeline pipeline;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    QVERIFY(session.handleCommand("START").rfind("ERR ", 0) == 0);
    QCOMPARE(session.state(), SessionState::Idle);
    QCOMPARE(committer.cancellations.size(), size_t(1));
    QCOMPARE(committer.cancellations.front(), committer.failedGeneration);
    QCOMPARE(committer.bound, std::uint64_t(0));
    QCOMPARE(pipeline.starts(), 0);
    QCOMPARE(pipeline.cancels(), 0);
    QCOMPARE(session.handleCommand("START"), std::string("RECORDING"));
    QVERIFY(committer.bound != 0);
    QVERIFY(committer.bound != committer.failedGeneration);
    session.handleCommand("CANCEL");
}

void TestVoiceSession::preeditRetriesTransientFailures_data()
{
    QTest::addColumn<QString>("error");
    for (const auto* error : {"sendto", "timeout", "socket", "bind", "throw"}) {
        QTest::newRow(error) << QString::fromLatin1(error);
    }
}

void TestVoiceSession::preeditRetriesTransientFailures()
{
    QFETCH(QString, error);
    FakeLivePipeline pipeline;
    ScriptedPreeditCommitter committer;
    committer.replies = {{false, error.toStdString()}};
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    session.handleCommand("START");
    const auto callback = pipeline.callback();
    callback("hello");
    QCOMPARE(committer.preedits(), (std::vector<std::string>{"hello", "hello"}));
    const auto versions = committer.preeditVersions();
    QCOMPARE(versions[0].first, versions[1].first);
    QVERIFY(versions[1].second > versions[0].second);
    callback("hello");
    QCOMPARE(committer.preedits().size(), size_t(2));
}

void TestVoiceSession::preeditRetryLimitAllowsLaterUpdates()
{
    FakeLivePipeline pipeline;
    ScriptedPreeditCommitter committer;
    committer.replies.assign(3, {false, "sendto"});
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    session.handleCommand("START");
    const auto callback = pipeline.callback();
    callback("hello");
    QCOMPARE(committer.preedits().size(), size_t(3));
    callback("hello");
    QCOMPARE(committer.preedits().size(), size_t(4));
    callback("hello");
    QCOMPARE(committer.preedits().size(), size_t(4));
    callback("hello again");
    QCOMPARE(committer.preedits().back(), std::string("hello again"));
}

void TestVoiceSession::failedPreeditDoesNotSuppressReturningToEarlierText()
{
    FakeLivePipeline pipeline;
    ScriptedPreeditCommitter committer;
    committer.replies = {{true, "OK"}, {false, "timeout"}, {false, "timeout"}, {false, "timeout"}};
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    session.handleCommand("START");
    const auto callback = pipeline.callback();
    callback("old");
    callback("new");
    // A timed-out send may already have changed the client's composition.
    callback("old");
    QCOMPARE(committer.preedits(), (std::vector<std::string>{"old", "new", "new", "new", "old"}));
}

void TestVoiceSession::preeditDoesNotRetryRejectedSession_data()
{
    QTest::addColumn<QString>("error");
    for (const auto* error : {"preedit unsupported", "ERR stale-generation", "ERR input-context-changed"}) {
        QTest::newRow(error) << QString::fromLatin1(error);
    }
}

void TestVoiceSession::preeditDoesNotRetryRejectedSession()
{
    QFETCH(QString, error);
    FakeLivePipeline pipeline;
    ScriptedPreeditCommitter committer;
    committer.replies = {{false, error.toStdString()}};
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    session.handleCommand("START");
    pipeline.callback()("hello");
    QCOMPARE(committer.preedits().size(), size_t(1));
}

void TestVoiceSession::emptyPreeditIsRetried()
{
    FakeLivePipeline pipeline;
    ScriptedPreeditCommitter committer;
    committer.replies = {{true, "OK"}, {false, "timeout"}, {true, "OK"}};
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    session.handleCommand("START");
    const auto callback = pipeline.callback();
    callback("hello");
    callback("");
    QCOMPARE(committer.preedits(), (std::vector<std::string>{"hello", "", ""}));
    callback("");
    QCOMPARE(committer.preedits().size(), size_t(3));
}

void TestVoiceSession::cancellationStopsPreeditRetries()
{
    FakeLivePipeline pipeline;
    ScriptedPreeditCommitter committer;
    committer.ret = {false, "sendto"};
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    session.handleCommand("START");
    const auto callback = pipeline.callback();
    auto delivery = std::async(std::launch::async, [&] { callback("hello"); });
    const bool attempted = committer.waitForAttempt();
    session.handleCommand("CANCEL");
    delivery.get();
    QVERIFY(attempted);
    const auto attempts = committer.preedits().size();
    QVERIFY(attempts >= 1 && attempts <= 3);
    callback("hello");
    QCOMPARE(committer.preedits().size(), attempts);
}

void TestVoiceSession::emptyPartialRetractsPreedit()
{
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    session.handleCommand("START");
    const auto callback = pipeline.callback();
    callback("false preview");
    callback("");
    QCOMPARE(committer.preedits(), (std::vector<std::string>{"false preview", ""}));
    QCOMPARE(ui.messages().back(), std::string("STREAM_TEXT "));
    session.handleCommand("CANCEL");
    callback("");
    QCOMPARE(committer.preedits().size(), size_t(2));
}

void TestVoiceSession::liveSecondCtrlFinishesAndCommits()
{
    FakeLivePipeline pipeline;
    pipeline.result = "实时语音输入";
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);

    session.handleCommand("CTRL_DOWN");

    QCOMPARE(
        QString::fromStdString(session.handleCommand("CTRL_DOWN")), QStringLiteral("TRANSCRIBING"));
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QCOMPARE(pipeline.finishes(), 1);
    const auto texts = committer.texts();
    QCOMPARE(texts.size(), size_t(1));
    QCOMPARE(QString::fromStdString(texts.front()), QStringLiteral("实时语音输入"));
    const auto messages = ui.messages();
    QCOMPARE(
        QString::fromStdString(messages.at(messages.size() - 2)), QStringLiteral("TRANSCRIBING"));
    QCOMPARE(QString::fromStdString(messages.back()), QStringLiteral("IDLE"));
}

void TestVoiceSession::previewRemainsUntilCommitWithoutClearRoundTrip()
{
    struct RetainingCommitter : BlockingCommitter {
        std::vector<std::string> visibleAtCommit;
        std::pair<bool, std::string> commitText(const std::string& text) override
        {
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (!preedits_.empty()) visibleAtCommit.push_back(preedits_.back());
            }
            return BlockingCommitter::commitText(text);
        }
    } committer;
    FakeLivePipeline pipeline;
    pipeline.result = "前文和尾音";
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    ScopeExit release{[&] { committer.releaseCommit(); }};
    session.handleCommand("START");
    pipeline.callback()("前文");
    session.handleCommand("STOP");
    const bool entered = committer.waitForCommitEntered();
    const auto clears = committer.clearPreeditCount();
    const auto preview = committer.preedits();
    committer.releaseCommit();
    QVERIFY(entered);
    QCOMPARE(clears, 0);
    QCOMPARE(preview.back(), std::string("前文"));
    QCOMPARE(committer.visibleAtCommit, (std::vector<std::string>{"前文"}));
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QCOMPARE(committer.texts(), (std::vector<std::string>{"前文和尾音"}));
}

void TestVoiceSession::cancelledFinalizationDoesNotCommit()
{
    BlockingLivePipeline pipeline;
    pipeline.result = "前文和尾音";
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    ScopeExit release{[&] { pipeline.releaseFinish(); }};
    session.handleCommand("START");
    pipeline.callback()("前文");
    session.handleCommand("STOP");
    const bool entered = pipeline.waitForFinishEntered();
    session.handleCommand("CANCEL");
    pipeline.releaseFinish();
    QVERIFY(entered);
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(committer.texts().empty());
    QVERIFY(committer.clearPreeditCount() >= 1); // Cancellation still clears the composition.
}

void TestVoiceSession::liveEmptyResultDoesNotCommit()
{
    FakeLivePipeline pipeline;
    pipeline.result.clear();
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);

    session.handleCommand("CTRL_DOWN");

    QCOMPARE(
        QString::fromStdString(session.handleCommand("CTRL_DOWN")), QStringLiteral("TRANSCRIBING"));
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QVERIFY(ui.waitForMessage("NO_SPEECH"));
    QCOMPARE(pipeline.finishes(), 1);
    QVERIFY(committer.texts().empty());
    const auto messages = ui.messages();
    QVERIFY(std::find(messages.begin(), messages.end(), "NO_SPEECH") != messages.end());
    QCOMPARE(messages.at(messages.size() - 3), std::string("TRANSCRIBING"));
    QCOMPARE(messages.at(messages.size() - 2), std::string("NO_SPEECH"));
    QCOMPARE(messages.back(), std::string("IDLE"));
}

void TestVoiceSession::liveFinishFailurePreservesRecognizedPreview()
{
    FakeLivePipeline pipeline;
    pipeline.throwOnFinish = true;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    session.handleCommand("START");
    pipeline.callback()("前面已经识别的文字");
    session.handleCommand("STOP");
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QCOMPARE(committer.texts(), (std::vector<std::string>{"前面已经识别的文字"}));
    QCOMPARE(committer.clearPreeditCount(), 0);
}

void TestVoiceSession::liveFinishFailureAfterRetractionDoesNotCommit()
{
    FakeLivePipeline pipeline;
    pipeline.throwOnFinish = true;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    session.handleCommand("START");
    pipeline.callback()("noise");
    pipeline.callback()("");
    session.handleCommand("STOP");
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QVERIFY(committer.texts().empty());
}

void TestVoiceSession::cancelledFailedFinalizationDoesNotCommit()
{
    BlockingLivePipeline pipeline;
    pipeline.throwOnFinish = true;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    ScopeExit release{[&] { pipeline.releaseFinish(); }};
    session.handleCommand("START");
    pipeline.callback()("前文");
    session.handleCommand("STOP");
    QVERIFY(pipeline.waitForFinishEntered());
    session.handleCommand("CANCEL");
    pipeline.releaseFinish();
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QVERIFY(committer.texts().empty());
}

void TestVoiceSession::liveFinishExceptionReturnsToIdle()
{
    FakeLivePipeline pipeline;
    pipeline.throwOnFinish = true;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);

    session.handleCommand("CTRL_DOWN");

    QCOMPARE(
        QString::fromStdString(session.handleCommand("CTRL_DOWN")), QStringLiteral("TRANSCRIBING"));
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QCOMPARE(pipeline.finishes(), 1);
    QVERIFY(committer.texts().empty());
    const auto messages = ui.messages();
    QCOMPARE(
        QString::fromStdString(messages.at(messages.size() - 2)), QStringLiteral("TRANSCRIBING"));
    QCOMPARE(QString::fromStdString(messages.back()), QStringLiteral("IDLE"));
}

void TestVoiceSession::liveCancelDiscardsRecording()
{
    // The capsule's X button sends CANCEL: cancel the live pipeline, discard,
    // never finish/commit, and emit IDLE so the UI hides.
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);

    session.handleCommand("CTRL_DOWN");
    ui.clear();

    QCOMPARE(QString::fromStdString(session.handleCommand("CANCEL")), QStringLiteral("CANCELLED"));
    QCOMPARE(pipeline.cancels(), 1);
    QCOMPARE(pipeline.finishes(), 0);
    QVERIFY(committer.texts().empty());
    QCOMPARE(session.state(), SessionState::Idle);
    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("IDLE"));
}

void TestVoiceSession::liveBlurCancelsAndDiscards()
{
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);

    session.handleCommand("CTRL_DOWN");
    QCOMPARE(QString::fromStdString(session.handleCommand("BLUR")), QStringLiteral("TOOLTIP hide"));
    QCOMPARE(pipeline.cancels(), 1);
    QCOMPARE(pipeline.finishes(), 0);
    QVERIFY(committer.texts().empty());
    QCOMPARE(session.state(), SessionState::Idle);
    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("IDLE"));
}

void TestVoiceSession::liveCancelExceptionStillReturnsToIdleAndHidesTooltip()
{
    FakeLivePipeline pipeline;
    pipeline.throwOnCancel = true;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);

    session.handleCommand("CTRL_DOWN");
    QCOMPARE(QString::fromStdString(session.handleCommand("BLUR")), QStringLiteral("TOOLTIP hide"));
    QCOMPARE(pipeline.cancels(), 1);
    QCOMPARE(pipeline.finishes(), 0);
    QVERIFY(committer.texts().empty());
    QCOMPARE(session.state(), SessionState::Idle);
    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("IDLE"));
}

void TestVoiceSession::liveAudioLevelsOnlyFlowDuringRecording()
{
    BlockingLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    ScopeExit release{[&] { pipeline.releaseFinish(); }};
    const auto callback = pipeline.levelCallback();
    QVERIFY(callback);
    callback(AudioLevelFrame{0.9});
    QVERIFY(ui.messages().empty());
    session.handleCommand("START");
    ui.clear();
    callback(AudioLevelFrame{0.75, {0.1, 0.3, 0.9, 0.4, 0.0}});
    callback(AudioLevelFrame{0});
    QCOMPARE(ui.messages(), (std::vector<std::string>{
        "AUDIO_LEVEL 750 100 300 900 400 0 0 0 0 0 0",
        "AUDIO_LEVEL 0 0 0 0 0 0 0 0 0 0 0"}));
    session.handleCommand("STOP");
    QVERIFY(pipeline.waitForFinishEntered());
    ui.clear();
    callback(AudioLevelFrame{0.9});
    QVERIFY(ui.messages().empty());
    session.handleCommand("CANCEL");
    ui.clear();
    callback(AudioLevelFrame{0.9});
    QVERIFY(ui.messages().empty());
    pipeline.releaseFinish();
    QTRY_COMPARE(session.state(), SessionState::Idle);
}

void TestVoiceSession::fileRecorderAudioLevelsFlowDuringRecording()
{
    FakeRecorder recorder;
    FakeAsr asr;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);
    session.handleCommand("START");
    ui.clear();
    const auto callback = recorder.levelCallback();
    QVERIFY(callback);
    callback(AudioLevelFrame{0.4});
    QCOMPARE(ui.messages().back(), std::string("AUDIO_LEVEL 400 0 0 0 0 0 0 0 0 0 0"));
    session.handleCommand("CANCEL");
    ui.clear();
    callback(AudioLevelFrame{1});
    QVERIFY(ui.messages().empty());
}

void TestVoiceSession::copiedAudioLevelCallbackIsSafeAfterDestruction()
{
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    std::function<void(const AudioLevelFrame&)> callback;
    {
        auto session = makeLiveSession(pipeline, committer, ui);
        session.handleCommand("START");
        callback = pipeline.levelCallback();
    }
    QVERIFY(callback);
    QVERIFY(!pipeline.levelCallback());
    ui.clear();
    callback(AudioLevelFrame{1});
    QVERIFY(ui.messages().empty());
}

void TestVoiceSession::audioLevelsDoNotWaitForPreedit()
{
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    BlockingPartialUi ui;
    VoiceSession session(makeTestConfig(), pipeline, committer, ui);
    session.handleCommand("START");
    const auto callback = pipeline.callback();
    auto partial = std::async(std::launch::async, [callback] { callback("pending preview"); });
    ScopeExit release{[&] { ui.releasePartial(); }};
    QVERIFY(ui.waitForPartialEntered());
    pipeline.levelCallback()(AudioLevelFrame{0.5});
    QVERIFY(ui.waitForMessage("AUDIO_LEVEL 500 0 0 0 0 0 0 0 0 0 0"));
    ui.releasePartial();
    partial.get();
    session.handleCommand("CANCEL");
}

void TestVoiceSession::livePartialTextUpdatesTooltip()
{
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);

    const auto callback = pipeline.callback();
    QVERIFY(callback);
    // Partials only flow while a recording is active.
    session.handleCommand("CTRL_DOWN");
    ui.clear();
    callback("实时文本");

    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("STREAM_TEXT 实时文本"));
    QCOMPARE(committer.preedits(), std::vector<std::string>{"实时文本"});

    // After CANCEL, late partials are dropped (the session the user closed).
    session.handleCommand("CANCEL");
    QCOMPARE(committer.clearPreeditCount(), 1);
    ui.clear();
    callback("迟到文本");
    QVERIFY(ui.messages().empty());
}

void TestVoiceSession::livePreviewDoesNotAffectCommittedText()
{
    FakeLivePipeline pipeline;
    pipeline.result = "稳定最终文本";
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);

    session.handleCommand("CTRL_DOWN");
    const auto callback = pipeline.callback();
    QVERIFY(callback);
    callback("错误预览文本");

    QCOMPARE(
        QString::fromStdString(session.handleCommand("CTRL_DOWN")), QStringLiteral("TRANSCRIBING"));
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    const auto texts = committer.texts();
    QCOMPARE(texts.size(), size_t(1));
    QCOMPARE(QString::fromStdString(texts.front()), QStringLiteral("稳定最终文本"));
}

void TestVoiceSession::livePreviewAndCommitUseConfiguredTextFormatting()
{
    FakeLivePipeline pipeline;
    pipeline.result = "我用deepin25。";
    FakeCommitter committer;
    FakeUi ui;
    Config config = makeTestConfig();
    config.punctuationMode = PunctuationMode::ReplaceWithSpace;
    config.englishNumberSpacing = true;
    VoiceSession session(config, pipeline, committer, ui);

    session.handleCommand("CTRL_DOWN");
    pipeline.callback()("我用deepin25。");
    QTRY_COMPARE(committer.preedits(), std::vector<std::string>{"我用 deepin25"});
    QCOMPARE(QString::fromStdString(session.handleCommand("CTRL_DOWN")),
             QStringLiteral("TRANSCRIBING"));
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QCOMPARE(committer.texts(), std::vector<std::string>{"我用 deepin25"});
}

void TestVoiceSession::liveStartExceptionReturnsToIdle()
{
    FakeLivePipeline pipeline;
    pipeline.throwOnStart = true;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);

    QCOMPARE(QString::fromStdString(session.handleCommand("CTRL_DOWN")),
        QStringLiteral("ERR live start unavailable"));
    QCOMPARE(pipeline.starts(), 1);
    QCOMPARE(session.state(), SessionState::Idle);
    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("IDLE"));
}

void TestVoiceSession::stopReturnsWhileLiveFinishIsBlocked()
{
    BlockingLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);

    session.handleCommand("CTRL_DOWN");
    auto stopResult
        = std::async(std::launch::async, [&session] { return session.handleCommand("CTRL_DOWN"); });
    ScopeExit releaseFinish { [&pipeline] { pipeline.releaseFinish(); } };
    QVERIFY(pipeline.waitForFinishEntered());

    const bool returnedPromptly = stopResult.wait_for(200ms) == std::future_status::ready;
    pipeline.releaseFinish();
    QCOMPARE(QString::fromStdString(stopResult.get()), QStringLiteral("TRANSCRIBING"));
    QVERIFY2(returnedPromptly, "CTRL_DOWN waited for livePipeline.finish()");
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
}

void TestVoiceSession::cancelDuringTranscribingDiscardsFinishedText()
{
    BlockingLivePipeline pipeline;
    pipeline.result = "must be discarded";
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    ScopeExit releaseFinish { [&pipeline] { pipeline.releaseFinish(); } };

    session.handleCommand("CTRL_DOWN");
    QCOMPARE(
        QString::fromStdString(session.handleCommand("CTRL_DOWN")), QStringLiteral("TRANSCRIBING"));
    QVERIFY(pipeline.waitForFinishEntered());

    QCOMPARE(QString::fromStdString(session.handleCommand("CANCEL")), QStringLiteral("CANCELLED"));
    QCOMPARE(session.state(), SessionState::Cancelling);
    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("CANCELLING"));
    QCOMPARE(pipeline.cancels(), 0);

    QCOMPARE(QString::fromStdString(session.handleCommand("CANCEL")), QStringLiteral("CANCELLED"));
    QCOMPARE(session.state(), SessionState::Cancelling);
    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("CANCELLING"));

    pipeline.releaseFinish();
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QVERIFY(committer.texts().empty());
    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("IDLE"));
}

void TestVoiceSession::ctrlDuringCancellingDoesNotRestartPipeline()
{
    BlockingLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    ScopeExit releaseFinish { [&pipeline] { pipeline.releaseFinish(); } };

    session.handleCommand("CTRL_DOWN");
    session.handleCommand("CTRL_DOWN");
    QVERIFY(pipeline.waitForFinishEntered());
    session.handleCommand("CANCEL");

    QCOMPARE(
        QString::fromStdString(session.handleCommand("CTRL_DOWN")), QStringLiteral("CANCELLING"));
    QCOMPARE(pipeline.starts(), 1);
    QCOMPARE(pipeline.finishes(), 1);

    pipeline.releaseFinish();
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
}

void TestVoiceSession::cancellingNotificationPrecedesFinalIdle()
{
    BlockingLivePipeline pipeline;
    pipeline.result = "must be discarded";
    FakeCommitter committer;
    BlockingCancellationUi ui;
    VoiceSession session(makeTestConfig(), pipeline, committer, ui);
    ScopeExit releaseFinish { [&pipeline] { pipeline.releaseFinish(); } };
    ScopeExit releaseCancellation { [&ui] { ui.releaseCancellation(); } };

    session.handleCommand("CTRL_DOWN");
    QCOMPARE(
        QString::fromStdString(session.handleCommand("CTRL_DOWN")), QStringLiteral("TRANSCRIBING"));
    const bool finishEntered = pipeline.waitForFinishEntered();
    auto cancelResult
        = std::async(std::launch::async, [&session] { return session.handleCommand("CANCEL"); });
    const bool cancellationEntered = ui.waitForCancellationEntered();

    pipeline.releaseFinish();
    const bool finishExited = pipeline.waitForFinishExited();
    const bool idlePublishedWhileCancellationBlocked = ui.waitForMessage("IDLE", 250ms);
    ui.releaseCancellation();
    const auto result = cancelResult.get();
    const bool idlePublished = ui.waitForMessage("IDLE");
    const auto messages = ui.messages();

    QVERIFY(finishEntered);
    QVERIFY(cancellationEntered);
    QVERIFY(finishExited);
    QVERIFY2(!idlePublishedWhileCancellationBlocked,
        "IDLE overtook the accepted CANCELLING notification");
    QCOMPARE(QString::fromStdString(result), QStringLiteral("CANCELLED"));
    QVERIFY(idlePublished);
    QVERIFY(messages.size() >= size_t(2));
    QCOMPARE(QString::fromStdString(messages.at(messages.size() - 2)), QStringLiteral("CANCELLING"));
    QCOMPARE(QString::fromStdString(messages.back()), QStringLiteral("IDLE"));
    QVERIFY(committer.texts().empty());
}

void TestVoiceSession::cancelAfterCommitClaimRemainsResponsive()
{
    FakeLivePipeline pipeline;
    pipeline.result = "claimed text";
    BlockingCommitter committer;
    FakeUi ui;
    VoiceSession session(makeTestConfig(), pipeline, committer, ui);
    ScopeExit releaseCommit { [&committer] { committer.releaseCommit(); } };

    session.handleCommand("CTRL_DOWN");
    QCOMPARE(
        QString::fromStdString(session.handleCommand("CTRL_DOWN")), QStringLiteral("TRANSCRIBING"));
    QVERIFY(committer.waitForCommitEntered());

    auto statusResult
        = std::async(std::launch::async, [&session] { return session.handleCommand("STATUS"); });
    const bool statusReturnedPromptly = statusResult.wait_for(200ms) == std::future_status::ready;
    auto cancelResult
        = std::async(std::launch::async, [&session] { return session.handleCommand("CANCEL"); });
    const bool cancelReturnedPromptly = cancelResult.wait_for(200ms) == std::future_status::ready;
    committer.releaseCommit();
    const auto status = statusResult.get();
    const auto result = cancelResult.get();
    QVERIFY(ui.waitForMessage("IDLE"));
    const auto messages = ui.messages();

    QVERIFY2(statusReturnedPromptly, "claimed commit held the mutex against STATUS");
    QCOMPARE(QString::fromStdString(status), QStringLiteral("TRANSCRIBING"));
    QVERIFY2(cancelReturnedPromptly, "claimed commit held the session state mutex");
    QCOMPARE(QString::fromStdString(result), QStringLiteral("TRANSCRIBING"));
    QCOMPARE(committer.texts().size(), size_t(1));
    QVERIFY(std::find(messages.begin(), messages.end(), "CANCELLING") == messages.end());
    QCOMPARE(QString::fromStdString(messages.back()), QStringLiteral("IDLE"));
}

void TestVoiceSession::notifierCanReenterSessionWithoutDeadlock()
{
    BlockingLivePipeline pipeline;
    FakeCommitter committer;
    ReentrantUi ui;
    VoiceSession session(makeTestConfig(), pipeline, committer, ui);
    ScopeExit releaseFinish { [&pipeline] { pipeline.releaseFinish(); } };
    ui.session = &session;

    session.handleCommand("CTRL_DOWN");
    const auto callback = pipeline.callback();
    QVERIFY(callback);
    callback("partial");
    session.handleCommand("CTRL_DOWN");
    QVERIFY(pipeline.waitForFinishEntered());
    session.handleCommand("CANCEL");
    pipeline.releaseFinish();
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForReentries());

    QVERIFY2(!ui.reentryBlocked.load(), "IUiNotifier::send ran under the session state mutex");
}

void TestVoiceSession::notifierCanDispatchCommandAcrossThreadWithoutDeadlock()
{
    FakeRecorder recorder;
    FakeAsr asr;
    FakeCommitter committer;
    CrossThreadCommandUi ui;
    VoiceSession session(makeTestConfig(), recorder, asr, committer, ui);
    ui.session = &session;
    ui.armed = true;

    QCOMPARE(
        QString::fromStdString(session.handleCommand("CTRL_DOWN")), QStringLiteral("RECORDING"));
    QVERIFY(ui.waitForReentries());
    QVERIFY2(!ui.reentryBlocked.load(),
        "phase publisher waited on a command dispatched by its own notifier");

    session.handleCommand("CANCEL");
}

void TestVoiceSession::notifierCanDispatchCommandOnSameThreadWithoutDeadlock()
{
    FakeRecorder recorder;
    FakeAsr asr;
    FakeCommitter committer;
    SameThreadCommandUi ui;
    VoiceSession session(makeTestConfig(), recorder, asr, committer, ui);
    ui.session = &session;
    ui.armed = true;

    QCOMPARE(
        QString::fromStdString(session.handleCommand("CTRL_DOWN")), QStringLiteral("RECORDING"));
    QCOMPARE(QString::fromStdString(ui.response), QStringLiteral("RECORDING"));

    session.handleCommand("CANCEL");
}

void TestVoiceSession::partialCompletesBeforeTranscribingNotification()
{
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    BlockingPartialUi ui;
    VoiceSession session(makeTestConfig(), pipeline, committer, ui);
    session.handleCommand("CTRL_DOWN");
    const auto callback = pipeline.callback();

    auto partial = std::async(std::launch::async, [callback] { callback("blocked partial"); });
    ScopeExit releasePartial { [&ui] { ui.releasePartial(); } };
    const bool partialEntered = ui.waitForPartialEntered();
    const auto preeditsBeforeUiReleased = committer.preedits();
    auto stopResult
        = std::async(std::launch::async, [&session] { return session.handleCommand("CTRL_DOWN"); });
    const bool transcribingPublishedWhilePartialBlocked
        = ui.waitForMessage("TRANSCRIBING", 250ms);

    ui.releasePartial();
    partial.get();
    const auto result = stopResult.get();
    const bool transcribingPublished = ui.waitForMessage("TRANSCRIBING");
    const auto messages = ui.messages();
    const auto partialPosition
        = std::find(messages.begin(), messages.end(), "STREAM_TEXT blocked partial");
    const auto transcribingPosition
        = std::find(messages.begin(), messages.end(), "TRANSCRIBING");

    QVERIFY(partialEntered);
    QCOMPARE(preeditsBeforeUiReleased, std::vector<std::string>{"blocked partial"});
    QVERIFY2(!transcribingPublishedWhilePartialBlocked,
        "TRANSCRIBING overtook an admitted partial notification");
    QCOMPARE(QString::fromStdString(result), QStringLiteral("TRANSCRIBING"));
    QVERIFY(transcribingPublished);
    QVERIFY(partialPosition != messages.end());
    QVERIFY(transcribingPosition != messages.end());
    QVERIFY(partialPosition < transcribingPosition);
}

void TestVoiceSession::partialCompletesBeforeRecordingCancelIdle()
{
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    BlockingPartialUi ui;
    VoiceSession session(makeTestConfig(), pipeline, committer, ui);
    session.handleCommand("CTRL_DOWN");
    const auto callback = pipeline.callback();

    auto partial = std::async(std::launch::async, [callback] { callback("blocked partial"); });
    ScopeExit releasePartial { [&ui] { ui.releasePartial(); } };
    const bool partialEntered = ui.waitForPartialEntered();
    auto cancelResult
        = std::async(std::launch::async, [&session] { return session.handleCommand("CANCEL"); });
    const bool idlePublishedWhilePartialBlocked = ui.waitForMessage("IDLE", 250ms);

    ui.releasePartial();
    partial.get();
    const auto result = cancelResult.get();
    const bool idlePublished = ui.waitForMessage("IDLE");
    const auto messages = ui.messages();
    const auto partialPosition
        = std::find(messages.begin(), messages.end(), "STREAM_TEXT blocked partial");
    const auto idlePosition = std::find(messages.begin(), messages.end(), "IDLE");

    QVERIFY(partialEntered);
    QVERIFY2(!idlePublishedWhilePartialBlocked,
        "recording cancellation IDLE overtook an admitted partial notification");
    QCOMPARE(QString::fromStdString(result), QStringLiteral("CANCELLED"));
    QVERIFY(idlePublished);
    QVERIFY(partialPosition != messages.end());
    QVERIFY(idlePosition != messages.end());
    QVERIFY(partialPosition < idlePosition);
}

void TestVoiceSession::destructorWaitsForBlockedPartialNotification()
{
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    BlockingPartialUi ui;
    auto session = std::make_unique<VoiceSession>(
        makeTestConfig(), pipeline, committer, ui);
    session->handleCommand("CTRL_DOWN");
    const auto callback = pipeline.callback();
    QVERIFY(callback);

    auto partial = std::async(std::launch::async, [callback] { callback("blocked partial"); });
    ScopeExit releasePartial { [&ui] { ui.releasePartial(); } };
    QVERIFY(ui.waitForPartialEntered());
    auto destruction = std::async(std::launch::async,
        [owned = std::move(session)]() mutable { owned.reset(); });
    const bool destructorWaited
        = destruction.wait_for(200ms) == std::future_status::timeout;

    ui.releasePartial();
    partial.get();
    destruction.get();

    QVERIFY2(destructorWaited, "VoiceSession outlived neither an active partial nor its notifier");
}

void TestVoiceSession::copiedPartialCallbackIsSafeAfterDestruction()
{
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    std::function<void(const std::string&)> copiedCallback;
    {
        VoiceSession session(makeTestConfig(), pipeline, committer, ui);
        session.handleCommand("CTRL_DOWN");
        copiedCallback = pipeline.callback();
        QVERIFY(copiedCallback);
    }

    ui.clear();
    copiedCallback("late copied callback");
    QVERIFY(ui.messages().empty());
}

void TestVoiceSession::destructorClosesCommitGateBeforeCallbackTeardown()
{
    BlockingCallbackTeardownPipeline pipeline;
    pipeline.result = "must not commit";
    FakeCommitter committer;
    FakeUi ui;
    auto session = std::make_unique<VoiceSession>(
        makeTestConfig(), pipeline, committer, ui);
    ScopeExit releaseFinish { [&pipeline] { pipeline.releaseFinish(); } };
    ScopeExit releaseTeardown { [&pipeline] { pipeline.releaseTeardown(); } };

    session->handleCommand("CTRL_DOWN");
    session->handleCommand("CTRL_DOWN");
    QVERIFY(pipeline.waitForFinishEntered());
    auto destruction = std::async(std::launch::async,
        [owned = std::move(session)]() mutable { owned.reset(); });
    const bool teardownEntered = pipeline.waitForTeardownEntered();

    pipeline.releaseFinish();
    const bool finishExited = pipeline.waitForFinishExited();
    const bool idlePublishedDuringTeardown = ui.waitForMessage("IDLE", 250ms);
    const auto committedTexts = committer.texts();
    pipeline.releaseTeardown();
    destruction.get();

    QVERIFY(teardownEntered);
    QVERIFY(finishExited);
    QVERIFY2(!idlePublishedDuringTeardown,
        "finalizer emitted IDLE after destruction began");
    QVERIFY2(committedTexts.empty(),
        "finalizer committed text while destructor was blocked in callback teardown");
}

void TestVoiceSession::stopBeginsFinalizationBeforePhaseNotification()
{
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    BlockingStatusUi ui;
    VoiceSession session(makeTestConfig(), pipeline, committer, ui);
    QCOMPARE(session.handleCommand("START"), std::string("RECORDING"));
    ui.blockNext("TRANSCRIBING");
    auto stop = std::async(std::launch::async, [&session] { return session.handleCommand("STOP"); });
    const bool phaseBlocked = ui.waitForStatusEntered();
    const bool beganBeforeNotification = pipeline.finalizationStarted.load();
    const int finishedWhileBlocked = pipeline.finishes();
    ui.releaseStatus();
    QCOMPARE(stop.get(), std::string("TRANSCRIBING"));
    QVERIFY(phaseBlocked);
    QVERIFY(beganBeforeNotification);
    QCOMPARE(finishedWhileBlocked, 0);
    QTRY_COMPARE(committer.texts(), std::vector<std::string>{pipeline.result});
}

void TestVoiceSession::threadLaunchFailureRestoresRecording()
{
    FakeLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    VoiceSession::ThreadLauncher failingLauncher = [](std::function<void()>) -> std::thread {
        throw std::system_error(
            std::make_error_code(std::errc::resource_unavailable_try_again));
    };
    VoiceSession session(
        makeTestConfig(), pipeline, committer, ui, std::move(failingLauncher));

    session.handleCommand("CTRL_DOWN");
    ui.clear();
    const auto response = session.handleCommand("CTRL_DOWN");

    QVERIFY(QString::fromStdString(response).startsWith(QStringLiteral("ERR ")));
    QCOMPARE(session.state(), SessionState::Recording);
    QVERIFY(!pipeline.finalizationStarted);
    QCOMPARE(pipeline.finishes(), 0);
    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("RECORDING"));
    session.handleCommand("CANCEL");
}

void TestVoiceSession::statusReportsEveryPhaseWithoutMutation()
{
    BlockingLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    ScopeExit releaseFinish { [&pipeline] { pipeline.releaseFinish(); } };

    QCOMPARE(QString::fromStdString(session.handleCommand("STATUS")), QStringLiteral("IDLE"));
    QCOMPARE(session.state(), SessionState::Idle);
    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("IDLE"));

    session.handleCommand("CTRL_DOWN");
    QCOMPARE(QString::fromStdString(session.handleCommand("STATUS")), QStringLiteral("RECORDING"));
    QCOMPARE(session.state(), SessionState::Recording);
    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("RECORDING"));

    session.handleCommand("CTRL_DOWN");
    QVERIFY(pipeline.waitForFinishEntered());
    QCOMPARE(
        QString::fromStdString(session.handleCommand("STATUS")), QStringLiteral("TRANSCRIBING"));
    QCOMPARE(session.state(), SessionState::Transcribing);
    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("TRANSCRIBING"));

    session.handleCommand("CANCEL");
    QCOMPARE(QString::fromStdString(session.handleCommand("STATUS")), QStringLiteral("CANCELLING"));
    QCOMPARE(session.state(), SessionState::Cancelling);
    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("CANCELLING"));

    pipeline.releaseFinish();
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
}

void TestVoiceSession::staleStatusCannotOvertakeFinalIdle()
{
    BlockingLivePipeline pipeline;
    pipeline.result.clear();
    FakeCommitter committer;
    BlockingStatusUi ui;
    VoiceSession session(makeTestConfig(), pipeline, committer, ui);
    ScopeExit releaseBlockedCalls {
        [&pipeline, &ui] {
            pipeline.releaseFinish();
            ui.releaseStatus();
        }
    };

    session.handleCommand("CTRL_DOWN");
    session.handleCommand("CTRL_DOWN");
    QVERIFY(pipeline.waitForFinishEntered());
    ui.clear();

    ui.blockNext("TRANSCRIBING");
    auto status
        = std::async(std::launch::async, [&session] { return session.handleCommand("STATUS"); });
    QVERIFY(ui.waitForStatusEntered());

    pipeline.releaseFinish();
    QTRY_COMPARE(session.state(), SessionState::Idle);
    ui.releaseStatus();

    QCOMPARE(status.wait_for(1000ms), std::future_status::ready);
    QCOMPARE(QString::fromStdString(status.get()), QStringLiteral("TRANSCRIBING"));
    QVERIFY(ui.waitForMessage("IDLE"));
    const auto messages = ui.messages();
    QCOMPARE(messages.size(), std::size_t(3));
    QCOMPARE(QString::fromStdString(messages[0]), QStringLiteral("TRANSCRIBING"));
    QCOMPARE(QString::fromStdString(messages[1]), QStringLiteral("NO_SPEECH"));
    QCOMPARE(QString::fromStdString(messages[2]), QStringLiteral("IDLE"));
}

void TestVoiceSession::queuedCancellationStillPrecedesFinalIdle()
{
    BlockingLivePipeline pipeline;
    pipeline.result = "must be discarded";
    FakeCommitter committer;
    BlockingStatusUi ui;
    VoiceSession session(makeTestConfig(), pipeline, committer, ui);
    ScopeExit releaseBlockedCalls {
        [&pipeline, &ui] {
            pipeline.releaseFinish();
            ui.releaseStatus();
        }
    };

    session.handleCommand("CTRL_DOWN");
    session.handleCommand("CTRL_DOWN");
    QVERIFY(pipeline.waitForFinishEntered());
    ui.clear();

    ui.blockNext("TRANSCRIBING");
    auto status
        = std::async(std::launch::async, [&session] { return session.handleCommand("STATUS"); });
    QVERIFY(ui.waitForStatusEntered());

    auto cancel
        = std::async(std::launch::async, [&session] { return session.handleCommand("CANCEL"); });
    QCOMPARE(cancel.wait_for(200ms), std::future_status::ready);
    QCOMPARE(QString::fromStdString(cancel.get()), QStringLiteral("CANCELLED"));
    pipeline.releaseFinish();
    QTRY_COMPARE(session.state(), SessionState::Idle);
    ui.releaseStatus();

    QCOMPARE(status.wait_for(1000ms), std::future_status::ready);
    status.get();
    QVERIFY(ui.waitForMessage("IDLE"));
    const auto messages = ui.messages();
    QCOMPARE(messages.size(), std::size_t(3));
    QCOMPARE(QString::fromStdString(messages[0]), QStringLiteral("TRANSCRIBING"));
    QCOMPARE(QString::fromStdString(messages[1]), QStringLiteral("CANCELLING"));
    QCOMPARE(QString::fromStdString(messages[2]), QStringLiteral("IDLE"));
    QVERIFY(committer.texts().empty());
}

void TestVoiceSession::blurDuringTranscribingDiscardsFinishedText()
{
    BlockingLivePipeline pipeline;
    pipeline.result = "must be discarded";
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    ScopeExit releaseFinish { [&pipeline] { pipeline.releaseFinish(); } };

    session.handleCommand("CTRL_DOWN");
    session.handleCommand("CTRL_DOWN");
    QVERIFY(pipeline.waitForFinishEntered());

    QCOMPARE(QString::fromStdString(session.handleCommand("BLUR")), QStringLiteral("TOOLTIP hide"));
    QCOMPARE(session.state(), SessionState::Cancelling);
    QCOMPARE(QString::fromStdString(ui.messages().back()), QStringLiteral("CANCELLING"));
    QCOMPARE(pipeline.cancels(), 0);

    pipeline.releaseFinish();
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QVERIFY(committer.texts().empty());
}

void TestVoiceSession::destructorWaitsForFinalization()
{
    BlockingLivePipeline pipeline;
    FakeCommitter committer;
    FakeUi ui;
    auto lifetime = std::async(std::launch::async, [&] {
        auto session = makeLiveSession(pipeline, committer, ui);
        session.handleCommand("CTRL_DOWN");
        return session.handleCommand("CTRL_DOWN");
    });
    ScopeExit releaseFinish { [&pipeline] { pipeline.releaseFinish(); } };

    QVERIFY(pipeline.waitForFinishEntered());
    QCOMPARE(lifetime.wait_for(200ms), std::future_status::timeout);
    pipeline.releaseFinish();
    QCOMPARE(lifetime.wait_for(1000ms), std::future_status::ready);
    QCOMPARE(QString::fromStdString(lifetime.get()), QStringLiteral("TRANSCRIBING"));
    QVERIFY(!pipeline.callback());
}

void TestVoiceSession::partialAfterStopDoesNotRepublishDuringDrain()
{
    BlockingLivePipeline pipeline;
    pipeline.result = "final complete transcript";
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeLiveSession(pipeline, committer, ui);
    ScopeExit releaseFinish { [&pipeline] { pipeline.releaseFinish(); } };

    session.handleCommand("CTRL_DOWN");
    const auto callback = pipeline.callback();
    QVERIFY(callback);
    callback("live preview");
    QCOMPARE(committer.preedits(), std::vector<std::string>{"live preview"});

    session.handleCommand("CTRL_DOWN");
    QVERIFY(pipeline.waitForFinishEntered());
    ui.clear();
    const auto preeditsAtStop = committer.preedits();

    // The ASR worker may still publish while draining queued audio, but after
    // STOP these revisions must not race the final COMMIT into the input app.
    callback("late partial while draining");
    QCOMPARE(committer.preedits(), preeditsAtStop);
    const auto messagesDuringDrain = ui.messages();
    QVERIFY(std::find(messagesDuringDrain.begin(), messagesDuringDrain.end(),
                      "STREAM_TEXT late partial while draining") == messagesDuringDrain.end());

    pipeline.releaseFinish();
    QTRY_COMPARE(session.state(), SessionState::Idle);
    QVERIFY(ui.waitForMessage("IDLE"));
    QCOMPARE(committer.texts(), (std::vector<std::string>{"final complete transcript"}));
}

void TestVoiceSession::unknownCommandReturnsError()
{
    FakeRecorder recorder;
    FakeAsr asr;
    FakeCommitter committer;
    FakeUi ui;
    auto session = makeSession(recorder, asr, committer, ui);

    QCOMPARE(QString::fromStdString(session.handleCommand("FROBNICATE")),
        QStringLiteral("ERR unknown-command"));
}

QTEST_GUILESS_MAIN(TestVoiceSession)
#include "test_voice_session.moc"
