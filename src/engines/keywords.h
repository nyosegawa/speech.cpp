#pragma once

#include <initializer_list>
#include <string>
#include <vector>

#include "engine.h"

/**
 * The keywords of a request, the lines of its option keywords that are not blank, stripped as str.strip() strips them;
 * none for a request without keywords, which is refused where it sets an option of `unused`, those that apply only with
 * them. Keywords of blank lines alone are refused rather than read as none, so that a request has keywords exactly where
 * their value is not "", which a caller tells without the rules of whitespace.
 */
std::vector<std::string> keywords_of(const RequestValues & values, std::initializer_list<speech_option> unused);
