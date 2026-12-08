#pragma once

/**
 * `x` rounded as Python's round(x, digits) rounds a float, for `digits` from 0 to 3: the nearest double to the multiple of
 * 10^-digits nearest to x's exact value, ties to even.
 */
double python_round(double x, int digits);
