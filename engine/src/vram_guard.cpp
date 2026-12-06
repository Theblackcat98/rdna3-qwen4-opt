#include "qwen4/vram_guard.hpp"
#include "qwen4/hip_check.hpp"

#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace qwen4 {

namespace {

bool read_u64_file(const std::string & path, uint64_t & out) {
    std::ifstream f(path);
    if (!f.is_open()) return false;
    f >> out;
    return f.good() || f.eof();
}

std::string find_amdgpu_dgpu_card(bool & display_connected) {
    display_connected = false;
    namespace fs = std::filesystem;
    if (!fs::exists("/sys/class/drm")) return "";

    std::string best_card;
    uint64_t best_vram = 0;

    for (const auto & entry : fs::directory_iterator("/sys/class/drm")) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos) continue;
        uint64_t tot = 0;
        if (!read_u64_file(entry.path().string() + "/device/mem_info_vram_total", tot)) continue;
        if (tot > best_vram) {
            best_vram = tot;
            best_card = name;
        }
    }

    if (!best_card.empty()) {
        const std::string prefix = best_card + "-";
        for (const auto & entry : fs::directory_iterator("/sys/class/drm")) {
            const std::string name = entry.path().filename().string();
            if (name.rfind(prefix, 0) != 0) continue;
            std::ifstream st(entry.path().string() + "/status");
            std::string line;
            if (st && std::getline(st, line) && line == "connected") {
                display_connected = true;
                break;
            }
        }
    }
    return best_card;
}

} // namespace

VramStatus VramGuard::query(int hip_device) {
    VramStatus s;
    HIP_CHECK(hipSetDevice(hip_device));

    size_t hip_free = 0, hip_total = 0;
    HIP_CHECK(hipMemGetInfo(&hip_free, &hip_total));
    s.total_mib    = hip_total / (1024 * 1024);
    s.hip_free_mib = hip_free  / (1024 * 1024);

    s.drm_card = find_amdgpu_dgpu_card(s.display_attached);
    if (!s.drm_card.empty()) {
        uint64_t used_b = 0, tot_b = 0;
        if (read_u64_file("/sys/class/drm/" + s.drm_card + "/device/mem_info_vram_used", used_b) &&
            read_u64_file("/sys/class/drm/" + s.drm_card + "/device/mem_info_vram_total", tot_b)) {
            s.sysfs_used_mib = (size_t)(used_b / (1024 * 1024));
            s.sysfs_free_mib = tot_b > used_b ? (size_t)((tot_b - used_b) / (1024 * 1024)) : 0;
        }
    } else {
        s.sysfs_free_mib = s.hip_free_mib;
        s.sysfs_used_mib = s.total_mib > s.hip_free_mib ? (s.total_mib - s.hip_free_mib) : 0;
    }
    return s;
}

void VramGuard::assert_safe_idle(int hip_device) {
    const auto s = query(hip_device);
    if (s.sysfs_used_mib > kMaxIdleVramMiB) {
        throw std::runtime_error(
            "VramGuard ABORT: " + s.drm_card + " already using " + std::to_string(s.sysfs_used_mib) +
            " MiB VRAM (> " + std::to_string(kMaxIdleVramMiB) + " MiB idle limit). Stop other GPU jobs first.");
    }
}

size_t VramGuard::safe_budget_bytes(size_t margin_mib, int hip_device) {
    const auto s = query(hip_device);
    const size_t effective_margin = s.display_attached ? std::max(margin_mib, kMinDisplayMarginMiB) : margin_mib;
    const size_t free_mib = std::min(s.hip_free_mib, s.sysfs_free_mib);
    if (free_mib <= effective_margin) {
        throw std::runtime_error("VramGuard ABORT: insufficient free VRAM (" + std::to_string(free_mib) + " MiB)");
    }
    return (free_mib - effective_margin) * 1024ULL * 1024ULL;
}

} // namespace qwen4
