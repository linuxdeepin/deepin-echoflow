// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "StreamingTextPolisher.h"

#include "PolishPrompt.h"
#include "log.h"

#include <algorithm>
#include <exception>

namespace echoflow {
namespace {
constexpr auto kPieceTimeout = std::chrono::seconds(30);

std::size_t completedSentencePrefix(const std::string& text)
{
    std::size_t boundary = 0;
    const char* const kSentenceMarks[] = {"。", "！", "？", "；", ".", "!", "?", ";", "\n"};
    for (const char* mark : kSentenceMarks) {
        const std::size_t length = std::char_traits<char>::length(mark);
        std::size_t pos = 0;
        while ((pos = text.find(mark, pos)) != std::string::npos) {
            std::size_t end = pos + length;
            while (end < text.size() && (text[end] == ' ' || text[end] == '\t' ||
                                          text[end] == '\r' || text[end] == '\n')) {
                ++end;
            }
            boundary = std::max(boundary, end);
            pos += length;
        }
    }
    return boundary;
}
}

StreamingTextPolisher::StreamingTextPolisher(ITextPolisher& polisher, Update update)
    : polisher_(polisher), update_(std::move(update)),
      worker_(&StreamingTextPolisher::run, this)
{
}

StreamingTextPolisher::~StreamingTextPolisher()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
        if (session_) session_->abort = true;
        jobs_.clear();
    }
    ready_.notify_all();
    worker_.join();
}

std::uint64_t StreamingTextPolisher::start()
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (session_) session_->abort = true;
    jobs_.clear();
    session_ = std::make_shared<Session>();
    session_->id = ++nextSession_;
    ready_.notify_all();
    return session_->id;
}

void StreamingTextPolisher::queueThroughLocked(std::size_t end)
{
    if (!session_ || end <= session_->queuedBytes) return;
    const auto text = session_->raw.substr(session_->queuedBytes, end - session_->queuedBytes);
    const auto pieces = splitTranscriptForPolish(text, kPolishChunkMaxChars);
    session_->queuedBytes = end;
    for (const auto& raw : pieces) {
        const size_t index = session_->pieces.size();
        session_->pieces.push_back({raw, raw, false});
        jobs_.push_back({session_, index});
    }
}

void StreamingTextPolisher::appendLocked(const std::string& text, bool finalize)
{
    if (!session_ || session_->sealed || session_->abort || text == session_->raw) {
        if (finalize && session_ && !session_->sealed && !session_->abort) {
            queueThroughLocked(text.size());
            ready_.notify_all();
        }
        return;
    }
    if (text.rfind(session_->raw, 0) != 0) {
        // A final ASR correction invalidates old polished segments. Keep the
        // session token so current previews remain in the same recording, but
        // abort old work and rebuild from the final corrected transcript.
        const auto sessionId = session_->id;
        session_->abort = true;
        jobs_.clear();
        session_ = std::make_shared<Session>();
        session_->id = sessionId;
    }
    session_->raw = text;
    const auto end = finalize ? text.size() : completedSentencePrefix(text);
    queueThroughLocked(end);
    ready_.notify_all();
}

void StreamingTextPolisher::appendConfirmed(const std::string& text)
{
    std::lock_guard<std::mutex> lock(mutex_);
    appendLocked(text, false);
}

std::string StreamingTextPolisher::render(const Session& session)
{
    std::string result;
    for (const auto& piece : session.pieces) result += piece.done ? piece.result : piece.raw;
    if (session.queuedBytes < session.raw.size()) {
        result += session.raw.substr(session.queuedBytes);
    }
    return result;
}

std::string StreamingTextPolisher::finish(const std::string& text, std::chrono::milliseconds wait,
                                          bool* timedOut)
{
    if (timedOut) *timedOut = false;
    const auto started = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(mutex_);
    if (!session_ || session_->abort || session_->sealed) return text;
    appendLocked(text, true);
    const auto session = session_;
    if (session->abort) return text;
    session->sealed = true;
    const bool completed = ready_.wait_until(lock, started + wait, [&] {
        return session->abort || std::all_of(session->pieces.begin(), session->pieces.end(),
                                             [](const Piece& piece) { return piece.done; });
    });
    if (session->abort) return text;
    if (timedOut) *timedOut = !completed;
    const std::string result = render(*session);
    const size_t unfinished = static_cast<size_t>(std::count_if(
        session->pieces.begin(), session->pieces.end(), [](const Piece& piece) { return !piece.done; }));
    session->abort = true;
    jobs_.clear();
    lock.unlock();
    ready_.notify_all();
    log("stream polish finish: wait_ms=" + std::to_string(std::chrono::duration_cast<
        std::chrono::milliseconds>(std::chrono::steady_clock::now() - started).count())
        + ", unfinished_pieces=" + std::to_string(unfinished));
    return result;
}

void StreamingTextPolisher::cancel()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (session_) session_->abort = true;
        jobs_.clear();
    }
    ready_.notify_all();
}

void StreamingTextPolisher::setRecognitionBusy(bool busy)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (recognitionBusy_ == busy) return;
        recognitionBusy_ = busy;
        if (busy) ++recognitionEpoch_;
    }
    ready_.notify_all();
}

void StreamingTextPolisher::run()
{
    while (true) {
        Job job;
        std::string raw;
        std::uint64_t epoch;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            ready_.wait(lock, [&] { return stopping_ || (!recognitionBusy_ && !jobs_.empty()); });
            if (stopping_) return;
            job = std::move(jobs_.front());
            jobs_.pop_front();
            raw = job.session->pieces[job.index].raw;
            epoch = recognitionEpoch_.load();
        }
        if (job.session->abort) continue;
        std::string result = raw;
        const auto cancelled = [this, session = job.session, epoch] {
            return session->abort || recognitionEpoch_.load() != epoch;
        };
        const size_t first = raw.find_first_not_of(" \t\r\n");
        const size_t last = raw.find_last_not_of(" \t\r\n");
        try {
            // Model loading and prompt warm-up are not part of the per-piece
            // generation budget. This prevents the first queued segment from
            // falling back to raw text while the background preload finishes.
            polisher_.waitUntilReady(cancelled);
            if (polisher_.isPermanentlyUnavailable()) {
                if (!permanentFailureLogged_) {
                    log("stream polish disabled after permanent model-load failure");
                    permanentFailureLogged_ = true;
                }
            } else {
                const auto deadline = std::chrono::steady_clock::now() + kPieceTimeout;
                const auto aborted = [this, session = job.session, deadline, epoch] {
                    return session->abort || recognitionEpoch_.load() != epoch
                        || std::chrono::steady_clock::now() >= deadline;
                };
                if (first != std::string::npos && !aborted()) {
                    const auto polished = polisher_.polish(raw.substr(first, last - first + 1), aborted);
                    if (!polished.empty() && !aborted()) {
                        result = raw.substr(0, first) + polished + raw.substr(last + 1);
                    }
                }
            }
        } catch (const std::exception& error) {
            log(std::string("stream polish fallback: ") + error.what());
        } catch (...) {
            log("stream polish fallback: unknown error");
        }
        std::string rawPrefix;
        std::string polishedPrefix;
        bool changed = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!job.session->abort && recognitionEpoch_.load() != epoch) {
                // A temporary ASR interruption leaves this piece pending.
                jobs_.push_front(job);
            } else if (!job.session->abort) {
                auto& piece = job.session->pieces[job.index];
                changed = result != piece.raw;
                piece.result = std::move(result);
                piece.done = true;
                if (changed && update_) {
                    rawPrefix = job.session->raw;
                    polishedPrefix = render(*job.session);
                }
            }
        }
        ready_.notify_all();
        if (changed && update_ && !job.session->abort) {
            try {
                update_(job.session->id, rawPrefix, polishedPrefix);
            } catch (const std::exception& error) {
                log(std::string("stream polish preview failed: ") + error.what());
            } catch (...) {
                log("stream polish preview failed: unknown error");
            }
        }
    }
}

} // namespace echoflow
