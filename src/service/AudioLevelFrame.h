// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef ECHOFLOW_AUDIO_LEVEL_FRAME_H
#define ECHOFLOW_AUDIO_LEVEL_FRAME_H

#include <array>
#include <cstddef>

namespace echoflow {

inline constexpr std::size_t kAudioWaveformBarCount = 10;

// Bars describe one frequency band per visible waveform column from the same
// current audio window. One absolute loudness scale drives the frame.
struct AudioLevelFrame {
    double level = 0;
    std::array<double, kAudioWaveformBarCount> bars{};
};

} // namespace echoflow

#endif
