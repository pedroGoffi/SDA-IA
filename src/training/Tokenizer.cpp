#include "training/Tokenizer.hpp"

#include <cctype>
#include <cstddef>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace training {

namespace {

constexpr std::size_t UNK_ID = 0;
constexpr std::size_t BOS_ID = 1;
constexpr std::size_t EOS_ID = 2;

auto isAsciiWhitespace(unsigned char c) noexcept -> bool
{
    return
        c == ' ' ||
        c == '\t' ||
        c == '\n' ||
        c == '\r' ||
        c == '\f' ||
        c == '\v';
}

auto isAsciiPunctuation(unsigned char c) noexcept -> bool
{
    switch (c) {
        case '.':
        case ',':
        case ';':
        case ':':
        case '!':
        case '?':
        case '(':
        case ')':
        case '[':
        case ']':
        case '{':
        case '}':
        case '"':
        case '\'':
        case '-':
        case '_':
        case '/':
        case '\\':
            return true;

        default:
            return false;
    }
}

/*
 * Retorna o tamanho, em bytes, do próximo caractere UTF-8.
 *
 * Exemplo:
 *
 * a  -> 1 byte
 * ç  -> 2 bytes
 * ã  -> 2 bytes
 * 😀 -> 4 bytes
 */
auto utf8CharLength(
    unsigned char first
) noexcept -> std::size_t
{
    if ((first & 0x80U) == 0) {
        return 1;
    }

    if ((first & 0xE0U) == 0xC0U) {
        return 2;
    }

    if ((first & 0xF0U) == 0xE0U) {
        return 3;
    }

    if ((first & 0xF8U) == 0xF0U) {
        return 4;
    }

    return 1;
}

}

Tokenizer::Tokenizer()
{
    addToken("<UNK>");
    addToken("<BOS>");
    addToken("<EOS>");
}

auto Tokenizer::train(
    const std::vector<Sample>& samples
) -> void
{
    for (const auto& sample : samples) {

        for (const auto& token : tokenize(sample.text)) {
            addToken(token);
        }
    }
}

auto Tokenizer::encode(
    std::string_view text
) const -> std::vector<std::size_t>
{
    std::vector<std::size_t> ids;

    ids.reserve(text.size() + 2);

    ids.push_back(BOS_ID);

    for (const auto& token : tokenize(text)) {

        const auto it =
            tokenToId_.find(token);

        if (it == tokenToId_.end()) {
            ids.push_back(UNK_ID);
            continue;
        }

        ids.push_back(it->second);
    }

    ids.push_back(EOS_ID);

    return ids;
}

auto Tokenizer::decode(
    const std::vector<std::size_t>& ids
) const -> std::string
{
    std::string result;

    for (const auto id : ids) {

        if (id >= idToToken_.size()) {
            continue;
        }

        if (
            id == UNK_ID ||
            id == BOS_ID ||
            id == EOS_ID
        ) {
            continue;
        }

        if (!result.empty()) {
            result += ' ';
        }

        result += idToToken_[id];
    }

    return result;
}

auto Tokenizer::vocabularySize() const noexcept
    -> std::size_t
{
    return idToToken_.size();
}

auto Tokenizer::addToken(
    std::string token
) -> void
{
    if (tokenToId_.contains(token)) {
        return;
    }

    const auto id =
        idToToken_.size();

    tokenToId_.emplace(
        token,
        id
    );

    idToToken_.push_back(
        std::move(token)
    );
}

auto Tokenizer::tokenize(
    std::string_view text
) const -> std::vector<std::string>
{
    std::vector<std::string> tokens;
    std::string current;

    std::size_t i = 0;

    while (i < text.size()) {

        const auto byte =
            static_cast<unsigned char>(text[i]);

        if (isAsciiWhitespace(byte)) {

            if (!current.empty()) {
                tokens.push_back(std::move(current));
                current.clear();
            }

            ++i;
            continue;
        }

        if (isAsciiPunctuation(byte)) {

            if (!current.empty()) {
                tokens.push_back(std::move(current));
                current.clear();
            }

            tokens.emplace_back(
                text.substr(i, 1)
            );

            ++i;
            continue;
        }

        const auto length =
            utf8CharLength(byte);

        if (
            i + length > text.size()
        ) {
            if (!current.empty()) {
                tokens.push_back(std::move(current));
                current.clear();
            }

            tokens.emplace_back("<UNK>");
            break;
        }

        current.append(
            text.substr(i, length)
        );

        i += length;
    }

    if (!current.empty()) {
        tokens.push_back(std::move(current));
    }

    return tokens;
}
}