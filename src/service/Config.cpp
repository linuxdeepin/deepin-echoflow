// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "Config.h"

#include "ModelCatalog.h"

#include <cctype>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <cctype>
#include <fstream>
#include <set>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#include <sstream>
#include <stdexcept>
#include <sys/types.h>
#include <unistd.h>

namespace echoflow {
namespace fs = std::filesystem;

namespace {

std::string trim(const std::string& value)
{
    auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

bool parseBool(const std::string& value)
{
    std::string lower;
    lower.reserve(value.size());
    for (unsigned char c : value) {
        lower += static_cast<char>(std::tolower(c));
    }
    return lower == "true" || lower == "1" || lower == "yes" || lower == "on";
}

int countPhysicalCores()
{
    std::set<std::pair<int, int>> cores;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator("/sys/devices/system/cpu", ec)) {
        const std::string name = entry.path().filename().string();
        if (name.size() <= 3 || name.compare(0, 3, "cpu") != 0
            || !std::all_of(name.begin() + 3, name.end(),
                            [](unsigned char ch) { return std::isdigit(ch) != 0; })) {
            continue;
        }
        std::ifstream package(entry.path() / "topology/physical_package_id");
        std::ifstream core(entry.path() / "topology/core_id");
        int packageId = 0;
        int coreId = 0;
        if (package >> packageId && core >> coreId) {
            cores.emplace(packageId, coreId);
        }
    }
    if (!cores.empty()) {
        return static_cast<int>(cores.size());
    }
    return static_cast<int>(std::thread::hardware_concurrency() / 2);
}

}  // namespace

int crispThreadsForPhysicalCores(int physicalCores)
{
    constexpr int kFallbackThreads = 4;
    constexpr int kMaxThreads = 8;
    if (physicalCores <= 0) {
        return kFallbackThreads;
    }
    return std::min(physicalCores, kMaxThreads);
}

int defaultCrispThreads()
{
    static const int threads = crispThreadsForPhysicalCores(countPhysicalCores());
    return threads;
}

Config Config::defaultConfig()
{
    const char* home = std::getenv("HOME");
    std::string h = home ? home : "/tmp";

    Config c;
    c.recordingsDir = h + "/.local/share/deepin-echoflow/recordings";
    return c;
}

std::string normalizeModelName(const std::string& value)
{
    if (value == "qwen-asr-0.6b" || value == "0.6b" || value == "0.6B") {
        return "qwen3-asr-0.6b";
    }
    if (value == "qwen-asr-1.7b" || value == "1.7b" || value == "1.7B") {
        return "qwen3-asr-1.7b";
    }
    return value;
}

std::string polishModelPathFor(const fs::path& configDir, const std::string& id)
{
    const ModelEntry* entry = findPolishModel(id);
    return entry ? (configDir / entry->id / entry->files.front()).string() : std::string();
}

std::string expandPath(const std::string& value, const fs::path& baseDir)
{
    std::string s = value;
    const char* home = std::getenv("HOME");
    std::string homeValue = home ? home : "/";

    const std::string token = "$HOME";
    for (size_t pos = 0; (pos = s.find(token, pos)) != std::string::npos; pos += homeValue.size()) {
        s.replace(pos, token.size(), homeValue);
    }
    if (!s.empty() && s[0] == '~') {
        s.replace(0, 1, homeValue);
    }

    fs::path p(s);
    if (!p.is_absolute()) {
        p = baseDir / p;
    }
    return p.string();
}

fs::path runtimeDir()
{
    fs::path userRuntime = fs::path("/run/user") / std::to_string(getuid());
    if (fs::is_directory(userRuntime) && access(userRuntime.c_str(), W_OK | X_OK) == 0) {
        return userRuntime;
    }
    const char* xdg = std::getenv("XDG_RUNTIME_DIR");
    if (xdg && access(xdg, W_OK | X_OK) == 0) {
        return xdg;
    }
    return "/tmp";
}

fs::path controlSocketPath(const Config&)
{
    return runtimeDir() / "deepin-echoflow-control.sock";
}

fs::path fcitxSocketPath(const Config&)
{
    return runtimeDir() / "deepin-echoflow-fcitx.sock";
}

fs::path uiSocketPath(const Config&)
{
    return runtimeDir() / "deepin-echoflow-ui.sock";
}

std::string stripPunctuation(const std::string& text)
{
    // Trailing punctuation must be matched as whole UTF-8 code points. A
    // byte-wise find_last_not_of would treat the continuation bytes of
    // multi-byte punctuation (、 = e3 80 81, 。 = e3 80 82) as strippable on
    // their own and cut into the last real character — "推送。" lost 送's
    // continuation bytes and left a dangling 0xe9, and fcitx5 died with the
    // invalid commit.
    static const char* kTrail[] = {
        "。", "．", ".", "，", ",", "、", "！", "!",
        "？", "?", "；", ";", "：", ":", "\n", "\r", "\t", " ",
    };
    std::string result = text;
    bool stripped = true;
    while (!result.empty() && stripped) {
        stripped = false;
        for (const char* mark : kTrail) {
            const size_t len = std::strlen(mark);
            if (result.size() >= len &&
                result.compare(result.size() - len, len, mark) == 0) {
                result.resize(result.size() - len);
                stripped = true;
                break;
            }
        }
    }
    return result;
}

namespace {

struct Utf8Char {
    std::uint32_t value;
    std::string bytes;
};

std::vector<Utf8Char> decodeUtf8(const std::string& text)
{
    std::vector<Utf8Char> chars;
    for (std::size_t i = 0; i < text.size();) {
        const auto first = static_cast<unsigned char>(text[i]);
        std::size_t length = first < 0x80 ? 1
            : (first & 0xe0) == 0xc0 ? 2
            : (first & 0xf0) == 0xe0 ? 3
            : (first & 0xf8) == 0xf0 ? 4 : 1;
        if (i + length > text.size()) length = 1;
        std::uint32_t codepoint = length == 1 ? first : first & ((1u << (7 - length)) - 1u);
        bool valid = length == 1
            || (length == 2 && first >= 0xc2 && first <= 0xdf)
            || (length == 3 && first >= 0xe0 && first <= 0xef)
            || (length == 4 && first >= 0xf0 && first <= 0xf4);
        for (std::size_t j = 1; valid && j < length; ++j) {
            const auto continuation = static_cast<unsigned char>(text[i + j]);
            if ((continuation & 0xc0) != 0x80) {
                valid = false;
                break;
            }
            codepoint = (codepoint << 6) | (continuation & 0x3f);
        }
        if (valid && ((length == 3 && codepoint < 0x800)
                      || (length == 4 && codepoint < 0x10000)
                      || (codepoint >= 0xd800 && codepoint <= 0xdfff)
                      || codepoint > 0x10ffff)) {
            valid = false;
        }
        if (!valid) {
            length = 1;
            codepoint = first;
        }
        chars.push_back({codepoint, text.substr(i, length)});
        i += length;
    }
    return chars;
}

bool isAsciiAlphaNumeric(std::uint32_t c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
        || (c >= '0' && c <= '9');
}

bool isCjk(std::uint32_t c)
{
    return (c >= 0x2e80 && c <= 0x2fff) || (c >= 0x3040 && c <= 0x30ff)
        || (c >= 0x3100 && c <= 0x312f) || (c >= 0x3130 && c <= 0x318f)
        || (c >= 0x31a0 && c <= 0x31bf) || (c >= 0x3400 && c <= 0x4dbf)
        || (c >= 0x4e00 && c <= 0x9fff) || (c >= 0xac00 && c <= 0xd7af)
        || (c >= 0xf900 && c <= 0xfaff) || (c >= 0x20000 && c <= 0x3134f);
}

bool isWhitespace(std::uint32_t c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f'
        || c == '\v' || c == 0x00a0 || c == 0x3000;
}

bool isPunctuation(std::uint32_t c)
{
    if (c < 0x80) return std::ispunct(static_cast<unsigned char>(c)) != 0;
    return c == 0x00a1 || c == 0x00ab || c == 0x00b7 || c == 0x00bb || c == 0x00bf
        || (c >= 0x2010 && c <= 0x2027) || (c >= 0x2030 && c <= 0x205e)
        || (c >= 0x2e00 && c <= 0x2e7f)
        || (c >= 0x3001 && c <= 0x3003) || (c >= 0x3008 && c <= 0x301f)
        || c == 0x3030 || c == 0x303d
        || (c >= 0xfe10 && c <= 0xfe1f)
        || (c >= 0xfe30 && c <= 0xfe4f) || (c >= 0xff01 && c <= 0xff0f)
        || (c >= 0xff1a && c <= 0xff20) || (c >= 0xff3b && c <= 0xff40)
        || (c >= 0xff5b && c <= 0xff65);
}

bool isSentencePeriod(std::uint32_t c)
{
    return c == '.' || c == 0x3002 || c == 0xff0e;
}

bool isSentenceTerminator(std::uint32_t c)
{
    return isSentencePeriod(c) || c == '!' || c == '?' || c == 0x2026
        || c == 0xff01 || c == 0xff1f;
}

bool isTrailingClausePunctuation(std::uint32_t c)
{
    return c == ',' || c == ':' || c == ';' || c == 0x3001 || c == 0xff0c
        || c == 0xff1a || c == 0xff1b;
}

bool isClosingDelimiter(std::uint32_t c)
{
    switch (c) {
    case ')': case ']': case '}': case '\'': case '"':
    case 0x00bb: case 0x2019: case 0x201d: case 0x203a:
    case 0x232a: case 0x2769: case 0x276b: case 0x276d: case 0x276f:
    case 0x2771: case 0x2773: case 0x2775:
    case 0x27e7: case 0x27e9: case 0x27eb: case 0x27ed: case 0x27ef:
    case 0x2984: case 0x2986: case 0x2988: case 0x298a: case 0x298c:
    case 0x298e: case 0x2990: case 0x2992: case 0x2994: case 0x2996:
    case 0x2998: case 0x29d9: case 0x29db: case 0x29fd: case 0x2e23:
    case 0x2e25: case 0x2e27: case 0x2e29: case 0x3009: case 0x300b:
    case 0x300d: case 0x300f: case 0x3011: case 0x3015: case 0x3017:
    case 0x3019: case 0x301b: case 0x301e: case 0x301f: case 0xfd3f:
    case 0xfe18: case 0xfe36: case 0xfe38: case 0xfe3a: case 0xfe3c:
    case 0xfe3e: case 0xfe40: case 0xfe42: case 0xfe44: case 0xfe48:
    case 0xfe5a: case 0xfe5c: case 0xfe5e: case 0xff09: case 0xff3d:
    case 0xff5d: case 0xff60: case 0xff63: case 0xff64:
        return true;
    default:
        return false;
    }
}

std::size_t trailingDelimiterBegin(const std::vector<Utf8Char>& chars)
{
    std::size_t begin = chars.size();
    while (begin > 0 && isClosingDelimiter(chars[begin - 1].value)) --begin;
    return begin;
}

std::string punctuationLanguage(std::string_view language)
{
    std::string code(language);
    if (code.empty()) {
        for (const char* variable : {"LC_ALL", "LC_MESSAGES", "LANG"}) {
            const char* value = std::getenv(variable);
            if (value && value[0] != '\0') {
                code = value;
                break;
            }
        }
    }
    const auto separator = code.find_first_of("_.@-");
    if (separator != std::string::npos) code.resize(separator);
    std::transform(code.begin(), code.end(), code.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (code == "chinese") return "zh";
    if (code == "english") return "en";
    if (code == "spanish") return "es";
    if (code == "portuguese") return "pt";
    if (code == "french") return "fr";
    if (code == "italian") return "it";
    return code;
}

bool usesCjkSentencePunctuation(std::string_view language)
{
    const auto code = punctuationLanguage(language);
    return code == "zh" || code == "cmn";
}

std::string sentencePeriod(std::string_view language)
{
    return usesCjkSentencePunctuation(language) ? "。" : ".";
}

bool isUrlTokenChar(std::uint32_t c)
{
    return isAsciiAlphaNumeric(c) || c == '.' || c == '-' || c == '_' || c == '+'
        || c == '%' || c == '@' || c == ':' || c == '/' || c == '?' || c == '&'
        || c == '=' || c == '#' || c == '~';
}

std::vector<bool> protectedUrlPunctuation(const std::vector<Utf8Char>& chars)
{
    std::vector<bool> protectedChars(chars.size(), false);
    for (std::size_t begin = 0; begin < chars.size();) {
        if (chars[begin].value > 0x7f || !isUrlTokenChar(chars[begin].value)) {
            ++begin;
            continue;
        }
        std::size_t end = begin;
        while (end < chars.size() && chars[end].value <= 0x7f
               && isUrlTokenChar(chars[end].value)) {
            ++end;
        }
        std::size_t contentEnd = end;
        while (contentEnd > begin) {
            const auto c = chars[contentEnd - 1].value;
            if (c == '.' || c == ',' || c == '!' || c == '?' || c == ';'
                || c == ':' || c == ')' || c == ']' || c == '}') {
                --contentEnd;
            } else {
                break;
            }
        }
        std::string token;
        for (std::size_t i = begin; i < contentEnd; ++i) token += chars[i].bytes;
        std::string lower = token;
        std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        const auto at = token.find('@');
        const bool email = at != std::string::npos && at > 0
            && token.find('@', at + 1) == std::string::npos
            && token.find('.', at + 1) != std::string::npos;
        const bool explicitUrl = lower.rfind("http://", 0) == 0
            || lower.rfind("https://", 0) == 0 || lower.rfind("www.", 0) == 0;
        const auto dot = token.rfind('.');
        const bool domain = dot != std::string::npos && dot > 0
            && dot + 2 < token.size()
            && std::all_of(token.begin() + static_cast<std::ptrdiff_t>(dot + 1), token.end(),
                           [](unsigned char c) { return std::isalpha(c) != 0; });
        if (email || explicitUrl || domain) {
            for (std::size_t i = begin; i < contentEnd; ++i) {
                protectedChars[i] = isPunctuation(chars[i].value);
            }
        }
        begin = end;
    }
    return protectedChars;
}

std::string encode(const std::vector<Utf8Char>& chars)
{
    std::string result;
    for (const auto& ch : chars) result += ch.bytes;
    return result;
}

void trimAndCollapseSpaces(std::vector<Utf8Char>& chars)
{
    std::vector<Utf8Char> result;
    result.reserve(chars.size());
    bool pendingSpace = false;
    for (const auto& ch : chars) {
        if (isWhitespace(ch.value)) {
            pendingSpace = !result.empty();
            continue;
        }
        if (pendingSpace) result.push_back({' ', " "});
        result.push_back(ch);
        pendingSpace = false;
    }
    chars = std::move(result);
}

} // namespace

std::string formatTranscript(const std::string& text, PunctuationMode punctuationMode,
                             bool englishNumberSpacing, bool final,
                             std::string_view language)
{
    auto chars = decodeUtf8(text);
    if (punctuationMode == PunctuationMode::ReplaceWithSpace) {
        const auto protectedPunctuation = protectedUrlPunctuation(chars);
        std::vector<Utf8Char> replaced;
        replaced.reserve(chars.size());
        for (std::size_t i = 0; i < chars.size(); ++i) {
            const auto& ch = chars[i];
            // Preserve decimal points in numbers: 3.14 must not become "3 14".
            const bool decimalPoint = ch.value == '.' && i > 0 && i + 1 < chars.size()
                && chars[i - 1].value >= '0' && chars[i - 1].value <= '9'
                && chars[i + 1].value >= '0' && chars[i + 1].value <= '9';
            if (isPunctuation(ch.value) && !decimalPoint && !protectedPunctuation[i]) {
                if (replaced.empty() || !isWhitespace(replaced.back().value)) {
                    replaced.push_back({' ', " "});
                }
            } else {
                replaced.push_back(ch);
            }
        }
        chars = std::move(replaced);
    }

    if (englishNumberSpacing && !chars.empty()) {
        std::vector<Utf8Char> spaced;
        spaced.reserve(chars.size() + 8);
        for (std::size_t i = 0; i < chars.size(); ++i) {
            if (i > 0 && ((isCjk(chars[i - 1].value) && isAsciiAlphaNumeric(chars[i].value))
                          || (isAsciiAlphaNumeric(chars[i - 1].value) && isCjk(chars[i].value)))
                && !isWhitespace(chars[i - 1].value) && !isWhitespace(chars[i].value)) {
                spaced.push_back({' ', " "});
            }
            spaced.push_back(chars[i]);
        }
        chars = std::move(spaced);
    }

    if (punctuationMode == PunctuationMode::ReplaceWithSpace
        || punctuationMode == PunctuationMode::NoTrailingPeriod
        || englishNumberSpacing || final) {
        trimAndCollapseSpaces(chars);
    }
    if (punctuationMode == PunctuationMode::NoTrailingPeriod) {
        std::size_t delimiterBegin = trailingDelimiterBegin(chars);
        while (delimiterBegin > 0) {
            std::size_t punctuation = delimiterBegin;
            while (punctuation > 0 && isWhitespace(chars[punctuation - 1].value)) --punctuation;
            if (punctuation == 0 || !isSentencePeriod(chars[punctuation - 1].value)) break;
            chars.erase(chars.begin() + static_cast<std::ptrdiff_t>(punctuation - 1));
            delimiterBegin = trailingDelimiterBegin(chars);
        }
    }

    if (final && punctuationMode == PunctuationMode::KeepAll && !chars.empty()) {
        std::size_t delimiterBegin = trailingDelimiterBegin(chars);
        const auto hasTerminator = [&chars](std::size_t begin) {
            while (begin > 0 && isWhitespace(chars[begin - 1].value)) --begin;
            return begin > 0 && isSentenceTerminator(chars[begin - 1].value);
        };
        if (!hasTerminator(delimiterBegin)) {
            while (delimiterBegin > 0
                   && isTrailingClausePunctuation(chars[delimiterBegin - 1].value)) {
                chars.erase(chars.begin() + static_cast<std::ptrdiff_t>(delimiterBegin - 1));
                delimiterBegin = trailingDelimiterBegin(chars);
            }
            if (!hasTerminator(delimiterBegin)) {
                const auto periodChars = decodeUtf8(sentencePeriod(language));
                chars.insert(chars.begin() + static_cast<std::ptrdiff_t>(delimiterBegin),
                             periodChars.begin(), periodChars.end());
            }
        }
    }
    return encode(chars);
}

namespace {

std::optional<std::string> readConfigContents(const fs::path& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return std::nullopt;
    }
    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

Config parseDtkConf(std::istream& in, const fs::path& path)
{
    Config cfg = Config::defaultConfig();
    std::optional<bool> legacyStripTrailingPunctuation;
    bool hasPunctuationMode = false;
    std::string line;
    std::string section;
    while (std::getline(in, line)) {
        auto hash = line.find('#');
        if (hash != std::string::npos
            && (section != "basic.recognition.hotwords" || hash == line.find_first_not_of(" \t"))) {
            line.erase(hash);
        }

        std::string stripped = trim(line);
        if (stripped.empty()) {
            continue;
        }
        if (stripped.front() == '[') {
            auto close = stripped.find(']');
            section = close == std::string::npos ? std::string() : stripped.substr(1, close - 1);
            continue;
        }
        if (section.empty()) {
            continue;
        }

        auto eq = stripped.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        std::string key = trim(stripped.substr(0, eq));
        if (key != "value") {
            continue;
        }
        std::string val = trim(stripped.substr(eq + 1));

        if (section == "basic.model.model_name") {
            cfg.modelName = val;
        } else if (section == "basic.recognition.language") {
            cfg.language = val.empty() || val == "auto"
                ? std::optional<std::string>{}
                : std::optional<std::string>(val);
        } else if (section == "basic.recognition.prompt") {
            cfg.prompt = val;
        } else if (section == "basic.recognition.hotwords") {
            cfg.hotwords = val;
        } else if (section == "basic.recognition.stream_transcription") {
            cfg.streamTranscription = parseBool(val);
        } else if (section == "basic.recognition.noise_suppression") {
            cfg.noiseSuppression = parseBool(val);
        } else if (section == "basic.recognition.stream_step_ms") {
            size_t parsed = 0;
            cfg.streamStepMs = std::stoi(val, &parsed);
            if (parsed != val.size()) {
                throw std::invalid_argument("invalid stream step: " + val);
            }
        } else if (section == "other.output.punctuation_mode") {
            if (val == "keep") {
                cfg.punctuationMode = PunctuationMode::KeepAll;
            } else if (val == "replace_with_space") {
                cfg.punctuationMode = PunctuationMode::ReplaceWithSpace;
            } else if (val == "no_trailing_period") {
                cfg.punctuationMode = PunctuationMode::NoTrailingPeriod;
            } else {
                throw std::invalid_argument("unsupported punctuation mode: " + val);
            }
            hasPunctuationMode = true;
        } else if (section == "other.output.english_number_spacing") {
            if (val == "with_spaces") {
                cfg.englishNumberSpacing = true;
            } else if (val == "none") {
                cfg.englishNumberSpacing = false;
            } else {
                // Accept the boolean representation from versions where this
                // option was initially exposed as a checkbox.
                cfg.englishNumberSpacing = parseBool(val);
            }
        } else if (section == "basic.recognition.strip_trailing_punctuation") {
            legacyStripTrailingPunctuation = parseBool(val);
        } else if (section == "basic.polish.enabled") {
            cfg.polishEnabled = parseBool(val);
        } else if (section == "basic.polish.model_name") {
            cfg.polishModelName = val;
        } else if (section == "basic.recording.min_record_seconds") {
            cfg.minRecordSeconds = std::stod(val);
        } else if (section == "basic.recording.rate") {
            cfg.pwRecord.rate = std::stoi(val);
        } else if (section == "basic.recording.channels") {
            cfg.pwRecord.channels = std::stoi(val);
        } else if (section == "basic.recording.format") {
            cfg.pwRecord.format = val;
        } else if (section == "basic.recording.source") {
            cfg.pwRecord.source = val;
        } else if (section == "advanced.runtime.asr_timeout_seconds") {
            cfg.asrTimeoutSeconds = std::stoi(val);
        } else if (section == "advanced.runtime.openblas_threads") {
            cfg.openBlasThreads = std::max(1, std::stoi(val));
        } else if (section == "advanced.storage.recordings_dir") {
            cfg.recordingsDir = val;
        } else if (section == "advanced.storage.log_transcripts") {
            cfg.logTranscripts = parseBool(val);
        } else if (section == "advanced.storage.save_live_debug_audio") {
            cfg.saveLiveDebugAudio = parseBool(val);
        } else if (section == "advanced.crisp.model") {
            cfg.crispModelPath = val;
        } else if (section == "advanced.crisp.backend") {
            cfg.crispBackend = val;
        } else if (section == "advanced.crisp.threads") {
            cfg.crispThreads = std::max(1, std::stoi(val));
        } else if (section == "advanced.crisp.max_new_tokens") {
            cfg.crispMaxNewTokens = std::max(0, std::stoi(val));
        } else if (section == "advanced.vad.backend") {
            cfg.vadBackend = val;
        } else if (section == "advanced.vad.model") {
            cfg.vadModelPath = val;
        } else if (section == "advanced.vad.threshold") {
            cfg.vadThreshold = std::stof(val);
        } else if (section == "advanced.vad.end_threshold") {
            cfg.vadEndThreshold = std::stof(val);
        } else if (section == "advanced.vad.min_speech_ms") {
            cfg.vadMinSpeechMs = std::stoi(val);
        } else if (section == "advanced.vad.min_silence_ms") {
            cfg.vadMinSilenceMs = std::stoi(val);
        }
    }

    // Migrate the retired boolean without letting it override the new enum
    // when both are present (including old configs with legacy key last).
    if (!hasPunctuationMode && legacyStripTrailingPunctuation.has_value()) {
        cfg.punctuationMode = *legacyStripTrailingPunctuation
            ? PunctuationMode::NoTrailingPeriod : PunctuationMode::KeepAll;
    }

    if (cfg.streamStepMs < 100 || cfg.streamStepMs > 4000) {
        throw std::invalid_argument("stream step must be between 100 and 4000 ms");
    }

    if (cfg.vadBackend != "energy" && cfg.vadBackend != "silero") {
        throw std::invalid_argument("unsupported VAD backend: " + cfg.vadBackend);
    }
    if (!(cfg.vadThreshold > 0.0f && cfg.vadThreshold <= 1.0f)) {
        throw std::invalid_argument("VAD threshold must be in (0, 1]");
    }
    if (!(cfg.vadEndThreshold > 0.0f && cfg.vadEndThreshold <= 1.0f)) {
        throw std::invalid_argument("VAD end threshold must be in (0, 1]");
    }
    if (cfg.vadEndThreshold > cfg.vadThreshold) {
        throw std::invalid_argument(
            "VAD end threshold must not exceed the start threshold");
    }
    if (cfg.vadMinSpeechMs <= 0 || cfg.vadMinSilenceMs <= 0) {
        throw std::invalid_argument("VAD durations must be positive");
    }

    fs::path base = path.parent_path();
    cfg.recordingsDir = expandPath(cfg.recordingsDir, base);
    cfg.modelName = normalizeModelName(cfg.modelName);
    cfg.modelDir = (base / cfg.modelName).string();
    if (cfg.crispModelPath.empty()) {
        cfg.crispModelPath = (base / cfg.modelName / (cfg.modelName + "-q4_k.gguf")).string();
    } else {
        cfg.crispModelPath = expandPath(cfg.crispModelPath, base);
    }
    if (!cfg.vadModelPath.empty()) {
        cfg.vadModelPath = expandPath(cfg.vadModelPath, base);
    }
    cfg.polishModelPath = polishModelPathFor(base, cfg.polishModelName);
    return cfg;
}

}  // namespace

Config loadDtkConf(const fs::path& path)
{
    std::ifstream in(path);
    return in ? parseDtkConf(in, path) : Config::defaultConfig();
}

ConfigFileSnapshot::ConfigFileSnapshot(fs::path path)
    : path_(std::move(path))
    , contents_(readConfigContents(path_))
{
}

Config ConfigFileSnapshot::load() const
{
    std::istringstream in(contents_.value_or(std::string()));
    return parseDtkConf(in, path_);
}

Config ConfigFileSnapshot::loadCurrent() const
{
    const auto contents = readConfigContents(path_);
    if (!contents) {
        throw std::runtime_error("cannot read current config: " + path_.string());
    }
    std::istringstream in(*contents);
    return parseDtkConf(in, path_);
}

bool ConfigFileSnapshot::changed() const
{
    return contents_ != readConfigContents(path_);
}

}  // namespace echoflow
