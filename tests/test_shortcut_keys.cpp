// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "ShortcutKeys.h"

#include <QtTest>
#include <fcitx-utils/event.h>

using namespace echoflow;

class TestShortcutKeys : public QObject {
    Q_OBJECT
private slots:
    void modifierSides();
    void unsupportedCaptureKeys();
    void captureFunctionKeyCombination();
    void captureStandaloneFunctionAndModifierChord();
    void repeatReleaseDoesNotEndHold();
    void pendingReleasesKeepTheirOwnRequests();
    void releaseTimerSurvivesRepeatedKey();
};

void TestShortcutKeys::modifierSides()
{
    QCOMPARE(shortcutModifierFromKeySym(FcitxKey_Shift_L), VoiceShortcut::LeftShift);
    QCOMPARE(shortcutModifierFromKeySym(FcitxKey_Shift_R), VoiceShortcut::RightShift);
    QCOMPARE(shortcutModifierFromKeySym(FcitxKey_Super_L), VoiceShortcut::LeftSuper);
    QCOMPARE(shortcutModifierFromKeySym(FcitxKey_Super_R), VoiceShortcut::RightSuper);
    QCOMPARE(shortcutModifierFromKeySym(FcitxKey_Control_L), VoiceShortcut::LeftCtrl);
    QCOMPARE(shortcutModifierFromKeySym(FcitxKey_Alt_R), VoiceShortcut::RightAlt);
    QCOMPARE(shortcutModifierFromKeySym(FcitxKey_F1), VoiceShortcut::None);
}

void TestShortcutKeys::unsupportedCaptureKeys()
{
    ShortcutCaptureState capture;
    capture.press(VoiceShortcut::LeftShift);
    const auto space = capture.key(FcitxKey_space);
    QVERIFY(space.has_value());
    QCOMPARE(*space, makeVoiceShortcut(static_cast<unsigned>(VoiceShortcut::LeftShift), ' '));
    QVERIFY(!capture.key(FcitxKey_Tab).has_value());
    QVERIFY(!isShortcutCaptureEditKey(FcitxKey_Tab, capture.hasModifiers()));
    QVERIFY(!isShortcutCaptureEditKey(FcitxKey_BackSpace, capture.hasModifiers()));
    QVERIFY(isShortcutCaptureEditKey(FcitxKey_Escape, capture.hasModifiers()));
    capture.reset();
    QVERIFY(isShortcutCaptureEditKey(FcitxKey_BackSpace, capture.hasModifiers()));
    QVERIFY(!capture.key(FcitxKey_a).has_value());
    QVERIFY(!isShortcutCaptureEditKey(FcitxKey_a, capture.hasModifiers()));
}

void TestShortcutKeys::captureFunctionKeyCombination()
{
    ShortcutCaptureState capture;
    capture.press(shortcutModifierFromKeySym(FcitxKey_Shift_L));
    capture.press(shortcutModifierFromKeySym(FcitxKey_Super_R));
    const auto expected = makeVoiceShortcut(static_cast<unsigned>(VoiceShortcut::LeftShift)
                                            | static_cast<unsigned>(VoiceShortcut::RightSuper), FcitxKey_F5);
    const auto captured = capture.key(FcitxKey_F5);
    QVERIFY(captured.has_value());
    QCOMPARE(*captured, expected);
    QCOMPARE(shortcutFromKeySym(shortcutModifiers(expected), FcitxKey_F5), captured);
    QVERIFY(!capture.release(VoiceShortcut::RightShift).has_value());
    QVERIFY(!capture.release(VoiceShortcut::RightSuper).has_value());
    QCOMPARE(capture.release(VoiceShortcut::LeftShift).value(),
             makeVoiceShortcut(static_cast<unsigned>(VoiceShortcut::LeftShift)
                               | static_cast<unsigned>(VoiceShortcut::RightSuper)));
}

void TestShortcutKeys::captureStandaloneFunctionAndModifierChord()
{
    ShortcutCaptureState capture;
    QCOMPARE(capture.key(FcitxKey_F35).value(), makeVoiceShortcut(0, FcitxKey_F35));
    QVERIFY(!capture.key(FcitxKey_A).has_value());
    capture.press(VoiceShortcut::RightShift);
    QCOMPARE(capture.key(FcitxKey_A).value(),
             makeVoiceShortcut(static_cast<unsigned>(VoiceShortcut::RightShift), 'a'));
    QCOMPARE(capture.key(FcitxKey_exclam).value(),
             makeVoiceShortcut(static_cast<unsigned>(VoiceShortcut::RightShift), '!'));
    capture.press(VoiceShortcut::LeftSuper);
    QVERIFY(!capture.release(VoiceShortcut::RightShift).has_value());
    QCOMPARE(capture.release(VoiceShortcut::LeftSuper).value(),
             makeVoiceShortcut(static_cast<unsigned>(VoiceShortcut::RightShift)
                               | static_cast<unsigned>(VoiceShortcut::LeftSuper)));
    QVERIFY(!capture.release(VoiceShortcut::LeftSuper).has_value());
}


void TestShortcutKeys::repeatReleaseDoesNotEndHold()
{
    ShortcutReleaseDebouncer releases;
    constexpr int keyF = 41;
    constexpr std::uint64_t request = 42;
    std::uint64_t now = 1000000;
    for (int i = 0; i < 5; ++i) {
        releases.release(keyF, request, now);
        QCOMPARE(releases.nextDeadline().value(), now + ShortcutReleaseDebouncer::kDelayUsec);
        QVERIFY(releases.takeExpired(now + 25000).empty());
        QVERIFY(releases.press(keyF));
        QVERIFY(!releases.nextDeadline().has_value());
        now += 50000;
    }
    releases.release(keyF, request, now);
    QVERIFY(releases.takeExpired(now + ShortcutReleaseDebouncer::kDelayUsec - 1).empty());
    const auto finished = releases.takeExpired(now + ShortcutReleaseDebouncer::kDelayUsec);
    QCOMPARE(finished.size(), size_t(1));
    QCOMPARE(finished.front().key, keyF);
    QCOMPARE(finished.front().request, request);
    QVERIFY(!releases.nextDeadline().has_value());
    QVERIFY(releases.takeExpired(now + 200000).empty());
}

void TestShortcutKeys::pendingReleasesKeepTheirOwnRequests()
{
    ShortcutReleaseDebouncer releases;
    releases.release(41, 100, 1000000);
    releases.release(42, 200, 1020000);
    QCOMPARE(releases.nextDeadline().value(), std::uint64_t(1080000));
    const auto first = releases.takeExpired(1080000);
    QCOMPARE(first.size(), size_t(1));
    QCOMPARE(first.front().key, 41);
    QCOMPARE(first.front().request, std::uint64_t(100));
    QCOMPARE(releases.nextDeadline().value(), std::uint64_t(1100000));
    QVERIFY(releases.press(42));
    QVERIFY(releases.takeExpired(1200000).empty());
    releases.release(42, 300, 1300000);
    const auto cleared = releases.clear();
    QCOMPARE(cleared.size(), size_t(1));
    QCOMPARE(cleared.front().request, std::uint64_t(300));
    QVERIFY(!releases.nextDeadline().has_value());
    QVERIFY(!releases.press(42));
}


void TestShortcutKeys::releaseTimerSurvivesRepeatedKey()
{
    fcitx::EventLoop loop;
    ShortcutReleaseDebouncer releases;
    constexpr int key = 41;
    constexpr std::uint64_t request = 42;
    int stopCount = 0;
    std::uint64_t stoppedRequest = 0;
    bool resumed = false;
    bool timedOut = false;
    const auto start = fcitx::now(CLOCK_MONOTONIC);
    auto releaseTimer = loop.addTimeEvent(CLOCK_MONOTONIC, start, 0,
        [&](fcitx::EventSourceTime *timer, std::uint64_t) {
            timer->setEnabled(false);
            const auto expired = releases.takeExpired(fcitx::now(CLOCK_MONOTONIC));
            for (const auto &item : expired) {
                ++stopCount;
                stoppedRequest = item.request;
            }
            if (const auto next = releases.nextDeadline()) {
                timer->setTime(*next);
                timer->setEnabled(true);
            } else if (stopCount) {
                loop.exit();
            }
            return true;
        });
    releaseTimer->setEnabled(false);
    const auto scheduleRelease = [&] {
        releases.release(key, request, fcitx::now(CLOCK_MONOTONIC));
        releaseTimer->setTime(releases.nextDeadline().value());
        releaseTimer->setEnabled(true);
    };
    scheduleRelease();
    auto repeatPress = loop.addTimeEvent(CLOCK_MONOTONIC, start + 20000, 0,
        [&](fcitx::EventSourceTime *timer, std::uint64_t) {
            timer->setEnabled(false);
            resumed = releases.press(key);
            if (!releases.nextDeadline()) releaseTimer->setEnabled(false);
            return true;
        });
    auto finalRelease = loop.addTimeEvent(CLOCK_MONOTONIC, start + 50000, 0,
        [&](fcitx::EventSourceTime *timer, std::uint64_t) {
            timer->setEnabled(false);
            scheduleRelease();
            return true;
        });
    auto watchdog = loop.addTimeEvent(CLOCK_MONOTONIC, start + 500000, 0,
        [&](fcitx::EventSourceTime *timer, std::uint64_t) {
            timer->setEnabled(false);
            timedOut = true;
            loop.exit();
            return true;
        });
    loop.exec();
    QVERIFY(!timedOut);
    QVERIFY(resumed);
    QCOMPARE(stopCount, 1);
    QCOMPARE(stoppedRequest, request);
}

QTEST_MAIN(TestShortcutKeys)
#include "test_shortcut_keys.moc"
