// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef ECHOFLOW_LOG_H
#define ECHOFLOW_LOG_H

#include <cstdio>
#include <ctime>
#include <string>

namespace echoflow {

inline std::FILE*& logOutput()
{
    static std::FILE* output = stdout;
    return output;
}

inline void setLogOutput(std::FILE* output)
{
    logOutput() = output ? output : stdout;
}

inline void log(const std::string& message)
{
    std::time_t t = std::time(nullptr);
    char ts[20];
    std::tm localTime {};
    localtime_r(&t, &localTime);
    std::strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", &localTime);
    std::FILE* output = logOutput();
    std::fprintf(output, "[%s] %s\n", ts, message.c_str());
    std::fflush(output);
}

}  // namespace echoflow

#endif
