#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace qwen4 {

struct VramStatus {
    size_t total_mib         = 0;
    size_t hip_free_mib      = 0;
    size_t sysfs_used_mib    = 0;
    size_t sysfs_free_mib    = 0;
    bool   display_attached  = false;
    std::string drm_card;
};

// Hard-enforced VRAM safety guard for display-attached RX 7900 XT (card1-DP-3).
// Prevents GNOME Wayland / amdgpu -ENOMEM framebuffer pin crashes.
class VramGuard {
public:
    static constexpr size_t kMinDisplayMarginMiB = 1536; // >= 1.5 GiB reserved for GNOME
    static constexpr size_t kMaxIdleVramMiB      = 2500; // abort if another GPU job is running

    static VramStatus query(int hip_device = 0);
    static void assert_safe_idle(int hip_device = 0);
    // Returns maximum safe allocation budget in bytes (always leaves >= margin_mib free).
    static size_t safe_budget_bytes(size_t margin_mib = kMinDisplayMarginMiB, int hip_device = 0);
};

} // namespace qwen4
