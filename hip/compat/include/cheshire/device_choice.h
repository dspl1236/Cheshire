// Cheshire (step 17a, after 0.4.6): which GPUs DepthMap runs on.
//
// DepthMap runs one estimator per device, and with `--nbGPUs 0` (Meshroom's default) on every device the runtime
// lists. On a machine with an APU and a discrete card, that includes the APU's integrated GPU: the Linux bundle's
// generic code objects cover it, so it takes its share of the tiles. Issue #8 (an RX 7900 XTX beside a HawkPoint
// gfx1103) hung the iGPU's scheduler that way. No APU has been validated here, and the memory bridge was designed and
// measured on discrete cards behind PCIe. So with a discrete GPU present, the integrated ones are left out by default;
// CHESHIRE_DEPTHMAP_IGPU=1 keeps them. A machine whose only GPUs are integrated keeps them all: they are all it has.
//
// Plain C++ with no runtime calls, so hip/tests/device_choice can test it on its own. utils.cpp (step 17a) asks the
// runtime and logs the outcome.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace cheshire {

/// The arch name without its target features ("gfx1103:xnack-" -> "gfx1103").
inline std::string baseArchName(const std::string& gcnArchName)
{
    return gcnArchName.substr(0, gcnArchName.find(':'));
}

/// Whether an arch only ever ships as an APU's integrated GPU. This backs up the runtime's own `integrated` flag in
/// case a runtime leaves it unset; it never decides which code object runs (the payload choice asks the card).
inline bool isIntegratedArch(const std::string& gcnArchName)
{
    static const char* const apuOnly[] = {
        "gfx902",  "gfx909",  "gfx90c",  "gfx912",                         // Vega APUs: Raven, Picasso, Renoir/Cezanne
        "gfx1033", "gfx1035", "gfx1036", "gfx1037",                        // RDNA2 APUs: Van Gogh, Rembrandt, Raphael, Mendocino
        "gfx1103",                                                         // RDNA3: Phoenix, HawkPoint
        "gfx1150", "gfx1151", "gfx1152", "gfx1153",                        // RDNA3.5: Strix Point, Strix Halo, Krackan
    };
    const std::string a = baseArchName(gcnArchName);
    for (const char* x : apuOnly)
        if (a == x)
            return true;
    return false;
}

/// The devices to run on, in the runtime's order, from each device's integrated flag: every device when
/// includeIntegrated is set or none is discrete, otherwise only the discrete ones.
inline std::vector<int> chooseDevices(const std::vector<bool>& integrated, bool includeIntegrated)
{
    std::vector<int> all, discrete;
    for (std::size_t i = 0; i < integrated.size(); ++i)
    {
        all.push_back(static_cast<int>(i));
        if (!integrated[i])
            discrete.push_back(static_cast<int>(i));
    }
    return (includeIntegrated || discrete.empty()) ? all : discrete;
}

}  // namespace cheshire
