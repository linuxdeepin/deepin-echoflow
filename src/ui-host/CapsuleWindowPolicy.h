// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <QObject>
#include <memory>

class CapsuleController;
class QEvent;
class QScreen;
class QWindow;

void configureCapsuleWindow(QWindow *window, CapsuleController &controller);
class PromptWindowPlacement;
PromptWindowPlacement *configurePromptWindow(QWindow *window);

// Positions the interactive polish prompt on the selected output. On Treeland,
// use the DDE shell position hint just like the capsule; other compositors get
// the standard Qt screen/position hints and may choose the final placement.
class PromptWindowPlacement final : public QObject {
public:
    explicit PromptWindowPlacement(QWindow *window);
    ~PromptWindowPlacement() override;

    void setScreen(QScreen *screen);

protected:
    bool eventFilter(QObject *watched, QEvent *event) override;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
