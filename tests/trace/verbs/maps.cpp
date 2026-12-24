// Answers the questions of `maps.py` with ds41-fast's own parser, as `mover-ring/src/bin/map_table.rs` does with the
// ported one.
#include <cstdio>
#include <iterator>

#include "ds41_sparknet_config.hpp"

using namespace ds41::sparknet_bridge;

int main() {
    std::string in, out;
    char block[65536];
    for (size_t got; (got = fread(block, 1, sizeof block, stdin)) > 0;) in.append(block, got);
    size_t at = 0;
    const auto word = [&] { uint32_t v; memcpy(&v, in.data() + at, 4); at += 4; return v; };
    while (at < in.size()) {
        const uint32_t rank = word(), len = word();
        std::array<HcaLinkInfo, kSparknetMaxLocalHcas> speeds{};
        for (auto& speed : speeds) { speed.port_gbps = int(word()); speed.mtu = int(word()); }
        const std::string text = in.substr(at, len);
        at += len;
        SparknetRankConfig map;
        std::string why;
        if (!load_rank_config_from_json_text(text, int(rank), 1, map, why)) out += "no " + why + "\n";
        else {
            out += "yes " + std::to_string(map.n_stripes) + " [";
            for (size_t i = 0; i < map.route_hca.size(); ++i)
                out += (i ? ", " : "") + std::to_string(map.route_hca[i]);
            out += "]\n";
            for (size_t i = 0; i < size_t(map.n_hca); ++i) {
                char net[40];
                snprintf(net, sizeof net, " %x/%d\n", map.gid_network[i], map.gid_prefix[i]);
                out += map.hca_names[i] + net;
            }
            const LinkReport report = describe_links(map, speeds);
            for (const auto& line : report.lines) out += line + "\n";
            for (const auto& line : report.warnings) out += line + "\n";
        }
        for (const auto& line : ring_map_warnings(text)) out += line + "\n";
        out += "\1";
    }
    fwrite(out.data(), 1, out.size(), stdout);
}
