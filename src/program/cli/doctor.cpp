// src/program/cli/doctor.cpp - the judgements of `basalt doctor` over what was found (no CUDA, no OS calls), so a CPU
// test can give them any machine. What the machine is asked lives in doctor_run.cpp.
#include "doctor.hpp"

#include "basalt/program/gpu_select.hpp"

#include <cstdio>
#include <string>

namespace basalt::program::cli {

namespace {

constexpr const char* kDriverUrl = "https://www.nvidia.com/drivers";

std::string cc_text(int major, int minor) { return std::to_string(major) + "." + std::to_string(minor); }

std::string quote(const std::string& in) {
    std::string out = "\"";
    for (const unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else out += (char) c;
        }
    }
    return out + "\"";
}

std::string number_or_null(unsigned long long v) { return v ? std::to_string(v) : "null"; }

// TEGEL-BEGIN
constexpr int kNewestOld = 86;   // Ada (8.9) could load the code of 8.0, and is not a target

bool runs_here(const DoctorCard& c, const std::vector<int>& archs) {
    return c.cc_major * 10 + c.cc_minor <= kNewestOld && program::runs_code_for(c.cc_major, c.cc_minor, archs);
}
// TEGEL-END

}  // namespace

Finding check_driver(int driver_cuda, const std::string& driver_name, int need_major) {
    const std::string named = driver_name.empty() ? std::string() : " " + driver_name;
    // TEGEL-BEGIN: the legacy profile is a CUDA 12 build
    const std::string release = need_major < 13 ? "release 535 or newer" : "release 580 or newer";
    // TEGEL-END
    if (driver_cuda <= 0)
        return {true, "no NVIDIA driver was found: install the NVIDIA driver, " + release + ", from " + std::string(kDriverUrl)};
    const int major = driver_cuda / 1000, minor = (driver_cuda % 1000) / 10;
    const std::string have = "the NVIDIA driver" + named + " (CUDA " + std::to_string(major) + "." + std::to_string(minor) + ")";
    // TEGEL-BEGIN: the program's own name
    if (major < need_major)
        return {true, have + " is older than Tegel needs (CUDA " + std::to_string(need_major) +
                          "): install " + release + " from " + kDriverUrl};
    // TEGEL-END
    return {false, have};
}

// TEGEL-BEGIN: the cards of a build by the names they are sold under
#if defined(BASALT_TEGEL_OLDGPU)
static std::string card_series(const std::vector<int>& archs) {
    std::string out;
    for (const int cc : archs) {
        const std::string one = cc < 70 ? "GTX 10" : cc < 75 ? "Volta" : cc < 80 ? "GTX 16 and RTX 20" : "RTX 30";
        if (out.find(one) == std::string::npos) out += (out.empty() ? "" : ", ") + one;
    }
    return out;
}
#endif
// TEGEL-END

Finding check_gpus(const std::vector<DoctorCard>& cards, bool known, int build_cc, const std::vector<int>& archs) {
    if (!known)
        return {true, "the NVIDIA management library (NVML) did not load, so the GPUs cannot be listed: reinstall the "
                      "NVIDIA driver from " + std::string(kDriverUrl)};
    // TEGEL-BEGIN: old-GPU multi-arch profile diagnostics (build_cc == 0; upstream passes 120/121)
#if defined(BASALT_TEGEL_OLDGPU)
    if (build_cc == 0) {
        std::string found, names;
        bool usable = false, other_build = false;
        for (const DoctorCard& c : cards) {
            const bool cc_known = c.cc_major > 0;
            if (runs_here(c, archs)) usable = true;
            else if (c.cc_major * 10 + c.cc_minor >= 60 && c.cc_major * 10 + c.cc_minor <= kNewestOld) other_build = true;
            if (!found.empty()) found += ", ";
            found += "GPU " + (c.number >= 0 ? std::to_string(c.number) : std::string("?")) + " " +
                     (c.name.empty() ? std::string("(unnamed)") : c.name) + " (" +
                     (cc_known ? cc_text(c.cc_major, c.cc_minor) : std::string("compute capability unknown")) + ")";
            names += (names.empty() ? "" : ", ") + (c.name.empty() ? std::string("an unnamed card") : c.name);
        }
        const std::string made = "this Tegel is made for " + card_series(archs) + " cards";
        if (cards.empty())
            return {true, "no NVIDIA card was found (CUDA_VISIBLE_DEVICES may hide it): " + made};
        if (!usable)
            return {true, made + ", and this PC has: " + names + ". " +
                              (other_build ? "Download the Tegel for this card from https://github.com/inferometer/tegel/releases"
                                           : "Tegel runs on GTX 10 to RTX 30 cards only")};
        return {false, found};
    }
#endif
    // TEGEL-END
    const std::string need = cc_text(build_cc / 10, build_cc % 10);
    std::string found;
    bool usable = false;
    for (const DoctorCard& c : cards) {
        const bool cc_known = c.cc_major > 0;
        if (cc_known && c.cc_major * 10 + c.cc_minor == build_cc) usable = true;
        if (!found.empty()) found += ", ";
        found += "GPU " + (c.number >= 0 ? std::to_string(c.number) : std::string("?")) + " " +
                 (c.name.empty() ? std::string("(unnamed)") : c.name) + " (" +
                 (cc_known ? cc_text(c.cc_major, c.cc_minor) : std::string("compute capability unknown")) + ")";
    }
    if (cards.empty())
        return {true, "no GPU is visible (CUDA_VISIBLE_DEVICES may hide them): Basalt needs a Blackwell GPU of compute "
                      "capability " + need};
    if (!usable)
        return {true, "no Blackwell GPU of compute capability " + need + " is visible (found " + found +
                          "): this build runs on " + (build_cc == 121 ? "the integrated GPU of a DGX Spark or RTX Spark"
                                                                       : "an RTX 50-series or RTX PRO Blackwell card")};
    return {false, found};
}

Finding check_ram(unsigned long long total_mib, unsigned long long available_mib) {
    const std::string total = total_mib ? std::to_string(total_mib / 1024) + " GiB" : std::string("unknown");
    if (available_mib == 0) return {false, "RAM: " + total + " total, the available amount is unknown"};
    const std::string have = "RAM: " + total + " total, " + std::to_string(available_mib / 1024) + " GiB available";
    if (available_mib < kRamWarnMib)
        return {false, have + ": experts that do not fit in VRAM are held in RAM, so close other programs or expect a small model", true};
    return {false, have};
}

Finding check_wsl(const std::string& os_name) {
    if (os_name != "WSL2") return {};
    return {false,
            "WSL2 limits CUDA page-locked host memory far below guest RAM: lower --conversation-cache-mib / "
            "--checkpoint-pool-mib or use --vision cpu if pinned allocations fail",
            true, "wsl"};
}

std::string machine_json(const MachineReport& r) {
    std::string out = "{\"driver\":";
    if (!r.queried) out += "null";
    else {
        out += "{\"name\":" + (r.driver_name.empty() ? std::string("null") : quote(r.driver_name)) + ",\"cuda\":";
        out += r.driver_cuda > 0 ? quote(cc_text(r.driver_cuda / 1000, (r.driver_cuda % 1000) / 10)) : std::string("null");
        out += "}";
    }
    out += ",\"gpus\":";
    if (!r.queried || !r.cards_known) out += "null";
    else {
        out += "[";
        for (size_t i = 0; i < r.cards.size(); ++i) {
            const DoctorCard& c = r.cards[i];
            if (i) out += ",";
            out += "{\"index\":" + (c.number >= 0 ? std::to_string(c.number) : std::string("null"));
            out += ",\"name\":" + (c.name.empty() ? std::string("null") : quote(c.name));
            out += ",\"arch\":" + (c.cc_major > 0 ? quote(cc_text(c.cc_major, c.cc_minor)) : std::string("null"));
            out += ",\"vram_mib\":" + number_or_null(c.vram_mib) + "}";
        }
        out += "]";
    }
    // TEGEL-BEGIN
    out += ",\"usable_gpus\":[";
    for (const DoctorCard& c : r.cards)
        if (runs_here(c, r.kernel_archs)) out += (out.back() == '[' ? "" : ",") + std::to_string(c.number);
    out += "]";
    const auto list = [](const std::vector<std::string>& names) {
        std::string s;
        for (const std::string& n : names) s += (s.empty() ? "" : ",") + quote(n);
        return "[" + s + "]";
    };
    out += ",\"models\":" + list(r.models) + ",\"expert_types\":[";
    for (size_t i = 0; i < r.expert_types.size(); ++i) out += (i ? "," : "") + list(r.expert_types[i]);
    out += "],\"kv\":{";
    for (size_t i = 0; i < r.kv.size() && i < r.models.size(); ++i) out += (i ? "," : "") + quote(r.models[i]) + ":" + quote(r.kv[i]);
    out += "},\"cpu\":{\"cores\":" + number_or_null(r.cores) + ",\"performance_cores\":" + number_or_null(r.performance_cores) +
           ",\"l3_cores\":[";
    for (size_t i = 0; i < r.l3_cores.size(); ++i) out += (i ? "," : "") + std::to_string(r.l3_cores[i]);
    out += "],\"expert_threads\":" + number_or_null(r.expert_threads) + "}";
    // TEGEL-END
    out += ",\"cuda\":{\"cublas\":";
    if (!r.queried) out += "null";
    else if (!r.cublas_loaded) out += "{\"found\":false,\"path\":null,\"version\":null}";
    else out += "{\"found\":true,\"path\":" + (r.cublas_path.empty() ? std::string("null") : quote(r.cublas_path)) +
                ",\"version\":" + quote(r.cublas_version) + "}";
    out += "},\"ram\":{\"total_mib\":" + number_or_null(r.ram_total_mib) +
           ",\"available_mib\":" + number_or_null(r.ram_available_mib) + "},\"checks\":[";
    for (size_t i = 0; i < r.findings.size(); ++i) {
        const Finding& f = r.findings[i];
        if (i) out += ",";
        out += "{\"id\":" + quote(f.id) + ",\"status\":" + (f.problem ? "\"fail\"" : f.warn ? "\"warn\"" : "\"ok\"") +
               ",\"message\":" + quote(f.text) + "}";
    }
    return out + "]}";
}

}  // namespace basalt::program::cli
