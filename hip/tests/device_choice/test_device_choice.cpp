// Tests hip/compat/include/cheshire/device_choice.h (step 17a): which GPUs DepthMap runs on.
// No machine here has an APU beside a discrete card, so the choice is tested on its own, from the integrated flags.
// Build and run (any C++17 compiler):
//   g++ -std=c++17 -I hip/compat/include hip/tests/device_choice/test_device_choice.cpp -o test_device_choice && ./test_device_choice
//   clang-cl /std:c++17 /EHsc /I hip\compat\include hip\tests\device_choice\test_device_choice.cpp && test_device_choice.exe
#include <cheshire/device_choice.h>

#include <cstdio>
#include <string>
#include <vector>

static int failures = 0;

static std::string show(const std::vector<int>& v)
{
    std::string s = "{";
    for (std::size_t i = 0; i < v.size(); ++i)
        s += (i ? "," : "") + std::to_string(v[i]);
    return s + "}";
}

static void expect(const char* what, const std::vector<int>& got, const std::vector<int>& want)
{
    const bool ok = got == want;
    failures += !ok;
    std::printf("%s %-58s got %-9s want %s\n", ok ? "PASS" : "FAIL", what, show(got).c_str(), show(want).c_str());
}

static void expectArch(const char* arch, bool want)
{
    const bool got = cheshire::isIntegratedArch(arch);
    failures += got != want;
    std::printf("%s isIntegratedArch(%-22s) = %d\n", got == want ? "PASS" : "FAIL", (std::string("\"") + arch + "\"").c_str(), got);
}

int main()
{
    using cheshire::chooseDevices;
    const bool D = false, I = true;  // discrete, integrated

    expect("no device", chooseDevices({}, false), {});
    expect("one discrete card", chooseDevices({D}, false), {0});
    expect("issue #8: 7900 XTX (0) + HawkPoint iGPU (1)", chooseDevices({D, I}, false), {0});
    expect("iGPU listed first: iGPU (0) + discrete (1)", chooseDevices({I, D}, false), {1});
    expect("two discrete cards: both, in order", chooseDevices({D, D}, false), {0, 1});
    expect("discrete, iGPU, discrete: the two discrete, in order", chooseDevices({D, I, D}, false), {0, 2});
    expect("an APU on its own keeps its iGPU", chooseDevices({I}, false), {0});
    expect("only integrated GPUs: all of them", chooseDevices({I, I}, false), {0, 1});
    expect("CHESHIRE_DEPTHMAP_IGPU=1: discrete + iGPU", chooseDevices({D, I}, true), {0, 1});
    expect("CHESHIRE_DEPTHMAP_IGPU=1: iGPU first, order kept", chooseDevices({I, D}, true), {0, 1});
    expect("CHESHIRE_DEPTHMAP_IGPU=1 on two discrete cards: unchanged", chooseDevices({D, D}, true), {0, 1});

    expectArch("gfx1103", true);              // Phoenix / HawkPoint (issue #8)
    expectArch("gfx1103:xnack-", true);       // target features are ignored
    expectArch("gfx1036", true);              // Raphael, every desktop Ryzen 7000/9000
    expectArch("gfx1151", true);              // Strix Halo
    expectArch("gfx90c:sramecc-:xnack-", true);
    expectArch("gfx1100", false);             // RX 7900 XTX
    expectArch("gfx1201", false);             // RX 9070
    expectArch("gfx1034", false);             // RX 6500 XT, a discrete RDNA2 chip between the APUs' numbers
    expectArch("gfx1010", false);             // RX 5700 XT
    expectArch("", false);

    std::printf("%s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
