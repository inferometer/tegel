// src/program/tokenizer/pretok_cased.hpp - the pre-tokenizer of the cased-letter expressions (OpenAI's o200k and its
// relatives): the text split into the pieces BPE merges, the alternatives tried in order at each position, the first that
// matches taking its piece:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   \p{N}{1,3}
//    ?[^\s\p{L}\p{N}]+[\r\n/]*
//   \s*[\r\n]+
//   \s+(?!\S)
//   \s+
// The contractions are optional (`contractions`), the digits may go in groups of three from the run's end
// (`right_digits`: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))) or one code point at a time (`single_digit`: \p{N}, the pixtral
// pre-tokenizer). The letters' case classes are the Unicode categories; letters, numbers, marks and whitespace come
// from the shared table.
#pragma once

#include <cstddef>
#include <vector>

namespace basalt::program::tokenizer {

struct CasedSplit {
    bool contractions = true;    ///< the (?i:'s|'t|'re|'ve|'m|'ll|'d)? suffix of the letter alternatives
    bool right_digits = false;   ///< digit runs in groups of three from their end
    bool single_digit = false;   ///< one digit code point a piece (\p{N}); takes precedence over right_digits
};

/// The byte offsets where the pieces of `text` end.
void pretok_cased(const char* text, size_t size, std::vector<size_t>& ends, const CasedSplit& how);

/// The pixtral pre-tokenizer (llama.cpp's `pixtral` / legacy `tekken` label): the cased split without contractions
/// and with one digit code point a piece. BPE uses ignore_merges with it.
void pretok_pixtral(const char* text, size_t size, std::vector<size_t>& ends);

}  // namespace basalt::program::tokenizer
