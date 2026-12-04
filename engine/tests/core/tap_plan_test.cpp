// Unit tests for strata::core::tap_plan (header-only, CPU).
#include "strata/core/tap_plan.hpp"

#include <cstdio>
#include <vector>

using namespace strata::core::tap_plan;

int main() {
    const std::vector<int> q4 = {19, 23, 27, 31, 35};
    const std::vector<int> fn = {5, 15, 25, 35, 45};
    if (total(q4, 40) != 5 || total(fn, 48) != 5) return 1;
    if (layer_of(19, Style::Output) != 19 || layer_of(19, Style::BlockInput) != 20) return 2;
    if (stage_layers(q4, Style::BlockInput, 0, 40, 40) != std::vector<int>({20, 24, 28, 32, 36})) return 3;
    if (stage_layers(q4, Style::BlockInput, 0, 24, 40) != std::vector<int>({20})) return 4;
    if (stage_layers(q4, Style::BlockInput, 24, 40, 40) != std::vector<int>({24, 28, 32, 36})) return 5;
    if (slot0(q4, Style::BlockInput, 24, 40) != 1) return 6;
    if (stage_layers(fn, Style::Output, 0, 48, 48) != fn) return 7;
    Style st = Style::Output;
    if (!parse_style("block-input", &st) || st != Style::BlockInput) return 8;
    if (!parse_style("output", &st) || st != Style::Output) return 9;
    if (parse_style("invalid", &st)) return 10;
    std::printf("tap_plan_test PASS\n");
    return 0;
}
