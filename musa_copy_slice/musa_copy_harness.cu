// Deterministic executable harness for the repository-owned copy kernels.
// It includes kernels.cuh and links kernels.cu, so the tested implementation
// is the production MUSA slice rather than a duplicate toy kernel.

#include "../kernels.cuh"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr size_t kGuardElements = 8;
constexpr unsigned int kSimpleBlockThreads = 128;
constexpr size_t kUint4Bytes = sizeof(uint4);

struct StridingShape {
    unsigned int blocks;
    unsigned int blockThreads;
};

static_assert(kUint4Bytes == 16, "the bounded contract requires a 16-byte uint4");

uint4 oraclePayload(size_t index) {
    // Four independently varying lanes make byte/word swaps visible.
    const uint32_t x = 0x13579BDFu ^ static_cast<uint32_t>(index * 0x9E3779B9u);
    const uint32_t y = 0x2468ACE0u + static_cast<uint32_t>(index * 17u);
    const uint32_t z = static_cast<uint32_t>((index << 1) ^ (index >> 3) ^ 0xA5A5A5A5u);
    const uint32_t w = 0xC001D00Du ^ static_cast<uint32_t>(index * 31u);
    return make_uint4(x, y, z, w);
}

uint4 guardValue(uint32_t tag, size_t index) {
    return make_uint4(tag ^ static_cast<uint32_t>(index),
                      tag + static_cast<uint32_t>(index * 3u),
                      tag ^ 0x5A5A5A5Au ^ static_cast<uint32_t>(index * 7u),
                      tag + 0x10203040u + static_cast<uint32_t>(index));
}

void storeElementBytes(std::vector<std::uint8_t> &image, size_t elementIndex,
                       const uint4 &value) {
    std::memcpy(image.data() + elementIndex * kUint4Bytes, &value, kUint4Bytes);
}

// Build an expected byte image without reading either device allocation.  The
// destination image uses a poison payload when initializePayload is false, so
// a missing or partial device write cannot accidentally pass.
std::vector<std::uint8_t> oracleImage(size_t elements, uint32_t guardTag,
                                      bool initializePayload) {
    const size_t totalElements = elements + 2 * kGuardElements;
    std::vector<std::uint8_t> image(totalElements * kUint4Bytes);
    for (size_t i = 0; i < kGuardElements; ++i) {
        storeElementBytes(image, i, guardValue(guardTag, i));
    }
    for (size_t i = 0; i < elements; ++i) {
        const uint4 value = initializePayload
            ? oraclePayload(i)
            : guardValue(guardTag ^ 0x00FF00FFu, kGuardElements + i);
        storeElementBytes(image, kGuardElements + i, value);
    }
    for (size_t i = 0; i < kGuardElements; ++i) {
        storeElementBytes(image, kGuardElements + elements + i,
                          guardValue(guardTag, kGuardElements + elements + i));
    }
    return image;
}

std::vector<uint4> imageAsUint4(const std::vector<std::uint8_t> &image) {
    std::vector<uint4> values(image.size() / kUint4Bytes);
    std::memcpy(values.data(), image.data(), image.size());
    return values;
}

const char *errorString(musaError_t error) {
    const char *text = musaGetErrorString(error);
    return text ? text : "unknown MUSA error";
}

bool checkMusa(musaError_t error, const char *operation) {
    if (error == musaSuccess) return true;
    std::cerr << "MUSA_FAILURE operation=" << operation
              << " code=" << static_cast<int>(error)
              << " message=" << errorString(error) << '\n';
    return false;
}

const char *regionForElement(size_t element, size_t elements) {
    if (element < kGuardElements) return "leading_guard";
    if (element < kGuardElements + elements) return "payload";
    return "trailing_guard";
}

bool compareBytes(const std::vector<uint4> &actual,
                  const std::vector<std::uint8_t> &expected,
                  size_t elements, const char *path, unsigned long long loops,
                  unsigned int strideElements, const char *imageName) {
    const size_t actualBytes = actual.size() * kUint4Bytes;
    if (actualBytes != expected.size()) {
        std::cerr << "BYTE_ORACLE_FAIL path=" << path << " elements=" << elements
                  << " loops=" << loops << " stride_elements=" << strideElements
                  << " image=" << imageName << " reason=size actual_bytes="
                  << actualBytes << " expected_bytes=" << expected.size() << '\n';
        return false;
    }

    const auto *actualData = reinterpret_cast<const std::uint8_t *>(actual.data());
    // memcmp is intentionally over the complete allocation: every payload and
    // guard byte is checked against an independently generated host image.
    if (std::memcmp(actualData, expected.data(), expected.size()) != 0) {
        for (size_t byte = 0; byte < expected.size(); ++byte) {
            if (actualData[byte] != expected[byte]) {
                const size_t element = byte / kUint4Bytes;
                std::cerr << "BYTE_ORACLE_FAIL path=" << path
                          << " elements=" << elements << " loops=" << loops
                          << " stride_elements=" << strideElements
                          << " image=" << imageName << " region="
                          << regionForElement(element, elements)
                          << " element=" << element
                          << " byte_in_element=" << (byte % kUint4Bytes)
                          << " actual=" << static_cast<unsigned int>(actualData[byte])
                          << " expected=" << static_cast<unsigned int>(expected[byte])
                          << '\n';
                break;
            }
        }
        return false;
    }
    std::cout << "BYTE_ORACLE_PASS path=" << path << " elements=" << elements
              << " loops=" << loops << " stride_elements=" << strideElements
              << " image=" << imageName << " bytes=" << expected.size()
              << " guards_each=" << kGuardElements << '\n';
    return true;
}

bool runCase(musaStream_t stream, size_t elements, unsigned long long loops,
             bool striding, StridingShape shape = {0, 0}) {
    const char *path = striding ? "stridingMemcpyKernel" : "simpleCopyKernel";
    const uint32_t sourceTag = 0xA1000000u;
    const uint32_t destinationTag = 0xB2000000u;
    const size_t totalElements = elements + 2 * kGuardElements;
    const size_t bytes = totalElements * kUint4Bytes;

    const std::vector<std::uint8_t> sourceOracle =
        oracleImage(elements, sourceTag, true);
    const std::vector<std::uint8_t> destinationInitial =
        oracleImage(elements, destinationTag, false);
    const std::vector<std::uint8_t> destinationOracle =
        oracleImage(elements, destinationTag, true);
    std::vector<uint4> source = imageAsUint4(sourceOracle);
    std::vector<uint4> destination = imageAsUint4(destinationInitial);

    uint4 *deviceSource = nullptr;
    uint4 *deviceDestination = nullptr;
    bool ok = checkMusa(musaMalloc(reinterpret_cast<void **>(&deviceSource), bytes),
                        "musaMalloc(source)");
    if (ok) {
        ok = checkMusa(musaMalloc(reinterpret_cast<void **>(&deviceDestination), bytes),
                       "musaMalloc(destination)");
    }
    if (!ok) {
        if (deviceSource) checkMusa(musaFree(deviceSource), "musaFree(source) after failure");
        if (deviceDestination) {
            checkMusa(musaFree(deviceDestination),
                      "musaFree(destination) after failure");
        }
        return false;
    }

    ok = checkMusa(musaMemcpy(deviceSource, source.data(), bytes, musaMemcpyHostToDevice),
                   "musaMemcpy(source H2D)");
    if (ok) {
        ok = checkMusa(musaMemcpy(deviceDestination, destination.data(), bytes,
                                  musaMemcpyHostToDevice),
                       "musaMemcpy(destination H2D)");
    }

    uint4 *payloadSource = deviceSource + kGuardElements;
    uint4 *payloadDestination = deviceDestination + kGuardElements;
    if (ok) {
        const musaError_t launch = striding
            ? launchStridingMemcpyKernel(stream, payloadDestination, payloadSource,
                                         elements, shape.blocks,
                                         shape.blockThreads, loops)
            : launchSimpleCopyKernel(stream, payloadDestination, payloadSource,
                                     elements, kSimpleBlockThreads, loops);
        ok = checkMusa(launch, striding ? "launchStridingMemcpyKernel"
                                        : "launchSimpleCopyKernel");
    }

    // No host comparison occurs until the production kernel has completed.
    if (ok) {
        ok = checkMusa(musaStreamSynchronize(stream), "musaStreamSynchronize");
    }

    std::vector<uint4> result(totalElements);
    if (ok) {
        ok = checkMusa(musaMemcpy(result.data(), deviceDestination, bytes,
                                  musaMemcpyDeviceToHost),
                       "musaMemcpy(result D2H)");
    }
    if (ok) {
        const unsigned int workers = striding
            ? shape.blocks * shape.blockThreads : kSimpleBlockThreads;
        const size_t remainder = elements % workers;
        std::cout << "CASE path=" << path << " elements=" << elements
                  << " loops=" << loops << " workers=" << workers
                  << " blocks=" << (striding ? shape.blocks : 1)
                  << " block_threads="
                  << (striding ? shape.blockThreads : kSimpleBlockThreads)
                  << " tail_remainder=" << remainder << '\n';
        ok = compareBytes(result, destinationOracle, elements, path, loops,
                          workers, "destination");
    }

    // Verify that the read-only source, including both source guards, was not
    // modified.  This is another complete byte comparison to the host oracle.
    if (ok) {
        std::vector<uint4> sourceAfter(totalElements);
        ok = checkMusa(musaMemcpy(sourceAfter.data(), deviceSource, bytes,
                                  musaMemcpyDeviceToHost),
                       "musaMemcpy(source verification D2H)");
        if (ok) {
            ok = compareBytes(sourceAfter, sourceOracle, elements, path, loops,
                              striding ? shape.blocks * shape.blockThreads
                                       : kSimpleBlockThreads,
                              "source");
        }
    }

    const bool sourceFreed = checkMusa(musaFree(deviceSource), "musaFree(source)");
    const bool destinationFreed =
        checkMusa(musaFree(deviceDestination), "musaFree(destination)");
    return ok && sourceFreed && destinationFreed;
}

bool captureInheritedMapping(std::string &mapping) {
    const char *visible = std::getenv("MTHREADS_VISIBLE_DEVICES");
    if (visible == nullptr || visible[0] == '\0') {
        std::cerr << "DYNAMIC_MAPPING_FAIL reason=missing_inherited_mapping\n";
        return false;
    }
    mapping.assign(visible);
    std::cout << "INHERITED_MAPPING value=" << mapping << '\n';
    return true;
}

bool mappingStillUnchanged(const std::string &mapping) {
    const char *visible = std::getenv("MTHREADS_VISIBLE_DEVICES");
    if (visible == nullptr || mapping != visible) {
        std::cerr << "DYNAMIC_MAPPING_FAIL reason=mapping_changed\n";
        return false;
    }
    return true;
}

}  // namespace

int main() {
    std::string inheritedMapping;
    if (!captureInheritedMapping(inheritedMapping)) return 2;

    int deviceCount = 0;
    if (!checkMusa(musaGetDeviceCount(&deviceCount), "musaGetDeviceCount") ||
        deviceCount != 1) {
        std::cerr << "DYNAMIC_MAPPING_FAIL visible_device_count=" << deviceCount
                  << " expected=1\n";
        return 2;
    }
    if (!checkMusa(musaSetDevice(0), "musaSetDevice(logical_0)")) return 2;

    int currentDevice = -1;
    if (!checkMusa(musaGetDevice(&currentDevice), "musaGetDevice") ||
        currentDevice != 0) {
        std::cerr << "DYNAMIC_MAPPING_FAIL selected_logical_device="
                  << currentDevice << " expected=0\n";
        return 2;
    }
    if (!mappingStillUnchanged(inheritedMapping)) return 2;

    musaDeviceProp properties{};
    if (!checkMusa(musaGetDeviceProperties(&properties, 0),
                   "musaGetDeviceProperties(logical_0)")) {
        return 2;
    }
    int runtimeVersion = 0;
    int driverVersion = 0;
    if (!checkMusa(musaRuntimeGetVersion(&runtimeVersion),
                   "musaRuntimeGetVersion") ||
        !checkMusa(musaDriverGetVersion(&driverVersion), "musaDriverGetVersion")) {
        return 2;
    }
    std::cout << "DYNAMIC_DEVICE_PROOF mapping_unchanged=yes visible_device_count="
              << deviceCount << " selected_logical_device=0\n";
    std::cout << "DEVICE logical_ordinal=0 name=" << properties.name
              << " compute_capability=" << properties.major << '.' << properties.minor
              << " multiprocessors=" << properties.multiProcessorCount
              << " runtime_api_version=" << runtimeVersion
              << " driver_version=" << driverVersion << '\n';

    musaStream_t stream = nullptr;
    if (!checkMusa(musaStreamCreate(&stream), "musaStreamCreate")) return 2;

    // Small, aligned, and deliberately non-multiple sizes.  4608 exercises
    // exact twelve-way groups and 12345 exercises tails.  Every case has eight
    // uint4 guards on both sides, and striding uses two distinct grid strides.
    const std::array<size_t, 6> sizes = {1, 17, 257, 4095, 4608, 12345};
    const std::array<unsigned long long, 2> simpleLoops = {1, 3};
    const std::array<unsigned long long, 2> stridingLoops = {1, 4};
    const std::array<StridingShape, 2> stridingShapes = {{{3, 128}, {5, 128}}};
    bool ok = true;
    size_t casesRun = 0;
    for (size_t elements : sizes) {
        for (unsigned long long loops : simpleLoops) {
            if (!runCase(stream, elements, loops, false)) {
                ok = false;
                break;
            }
            ++casesRun;
        }
        if (!ok) break;
        for (const StridingShape &shape : stridingShapes) {
            for (unsigned long long loops : stridingLoops) {
                if (!runCase(stream, elements, loops, true, shape)) {
                    ok = false;
                    break;
                }
                ++casesRun;
            }
            if (!ok) break;
        }
        if (!ok) break;
    }

    ok = checkMusa(musaStreamDestroy(stream), "musaStreamDestroy") && ok;
    const size_t expectedCases = sizes.size() *
        (simpleLoops.size() + stridingLoops.size() * stridingShapes.size());
    std::cout << "RESULT " << (ok ? "PASS" : "FAIL")
              << " cases=" << casesRun << '/' << expectedCases
              << " uint4_bytes=" << kUint4Bytes
              << " cpu_oracle=independent_byte_image"
              << " cpu_fallback=forbidden" << '\n';
    return ok ? 0 : 1;
}
