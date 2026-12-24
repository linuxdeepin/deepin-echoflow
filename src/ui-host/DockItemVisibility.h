// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef ECHOFLOW_DOCK_ITEM_VISIBILITY_H
#define ECHOFLOW_DOCK_ITEM_VISIBILITY_H

#include <QString>

namespace echoflow {

// Request the Dock to show EchoFlow's plugin-area item.
bool showDockItem(QString *error = nullptr);

} // namespace echoflow

#endif
