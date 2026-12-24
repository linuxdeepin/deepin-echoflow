// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "ShortcutCaptureGuard.h"

#include <QGuiApplication>
#include <QPointer>
#include <QTimer>
#include <QWindow>
#include <memory>
#include <utility>

#ifdef ECHOFLOW_HAVE_SHORTCUT_INHIBIT
#include <QWaylandClientExtension>
#include <qguiapplication_platform.h>
#include <qpa/qplatformnativeinterface.h>
#include "qwayland-keyboard-shortcuts-inhibit-unstable-v1.h"
#include <functional>

namespace {

class ShortcutInhibitManager final
    : public QWaylandClientExtensionTemplate<ShortcutInhibitManager>
    , public QtWayland::zwp_keyboard_shortcuts_inhibit_manager_v1 {
public:
    ShortcutInhibitManager() : QWaylandClientExtensionTemplate<ShortcutInhibitManager>(1) { initialize(); }
    ~ShortcutInhibitManager() override { if (isActive()) destroy(); }
};

class ShortcutInhibitor final : public QtWayland::zwp_keyboard_shortcuts_inhibitor_v1 {
public:
    ShortcutInhibitor(struct ::zwp_keyboard_shortcuts_inhibitor_v1 *object,
                      std::function<void(bool)> callback)
        : QtWayland::zwp_keyboard_shortcuts_inhibitor_v1(object), callback_(std::move(callback)) {}
    ~ShortcutInhibitor() override { if (isInitialized()) destroy(); }

private:
    void zwp_keyboard_shortcuts_inhibitor_v1_active() override { callback_(true); }
    void zwp_keyboard_shortcuts_inhibitor_v1_inactive() override { callback_(false); }
    std::function<void(bool)> callback_;
};

} // namespace
#endif

namespace echoflow {
namespace {

class NativeShortcutCaptureGuard final : public ShortcutCaptureGuard {
public:
    explicit NativeShortcutCaptureGuard(QObject *parent) : ShortcutCaptureGuard(parent) {
#ifdef ECHOFLOW_HAVE_SHORTCUT_INHIBIT
        if (QGuiApplication::platformName().startsWith(QLatin1String("wayland")))
            manager_ = std::make_unique<ShortcutInhibitManager>();
#endif
    }
    ~NativeShortcutCaptureGuard() override { stop(); }

    StartResult start(QWindow *window) override {
        stop();
        if (!window || !window->isVisible() || !window->isActive()) return StartResult::Failed;
        const QString platform = QGuiApplication::platformName();
        if ((platform == QLatin1String("xcb") || platform == QLatin1String("dxcb"))
            && qEnvironmentVariable("XDG_SESSION_TYPE") != QLatin1String("wayland")) {
            const QString inputMethod = qEnvironmentVariable("QT_IM_MODULE");
            if (!inputMethod.isEmpty() && !inputMethod.startsWith(QLatin1String("fcitx"), Qt::CaseInsensitive))
                return StartResult::Failed;
            if (!window->setKeyboardGrabEnabled(true)) return StartResult::Failed;
            grabbedWindow_ = window;
            return StartResult::Active;
        }
#ifdef ECHOFLOW_HAVE_SHORTCUT_INHIBIT
        if (platform.startsWith(QLatin1String("wayland")) && manager_ && manager_->isActive()) {
            auto *native = QGuiApplication::platformNativeInterface();
            auto *wayland = qGuiApp->nativeInterface<QNativeInterface::QWaylandApplication>();
            auto *surface = native ? static_cast<wl_surface *>(native->nativeResourceForWindow("surface", window)) : nullptr;
            auto *seat = wayland ? (wayland->lastInputSeat() ? wayland->lastInputSeat() : wayland->seat()) : nullptr;
            if (!surface || !seat) return StartResult::Failed;
            auto *object = manager_->inhibit_shortcuts(surface, seat);
            if (!object) return StartResult::Failed;
            const auto generation = ++generation_;
            inhibitor_ = std::make_unique<ShortcutInhibitor>(object, [this, generation](bool active) {
                QTimer::singleShot(0, this, [this, generation, active] {
                    if (generation != generation_ || !inhibitor_) return;
                    if (active) emit activated();
                    else emit lost();
                });
            });
            return StartResult::Pending;
        }
#endif
        return StartResult::Failed;
    }

    void stop() override {
#ifdef ECHOFLOW_HAVE_SHORTCUT_INHIBIT
        ++generation_;
        inhibitor_.reset();
#endif
        if (grabbedWindow_) grabbedWindow_->setKeyboardGrabEnabled(false);
        grabbedWindow_.clear();
    }

private:
    QPointer<QWindow> grabbedWindow_;
#ifdef ECHOFLOW_HAVE_SHORTCUT_INHIBIT
    std::unique_ptr<ShortcutInhibitManager> manager_;
    std::unique_ptr<ShortcutInhibitor> inhibitor_;
    quint64 generation_ = 0;
#endif
};

} // namespace

ShortcutCaptureGuard *createShortcutCaptureGuard(QObject *parent) {
    return new NativeShortcutCaptureGuard(parent);
}

} // namespace echoflow
