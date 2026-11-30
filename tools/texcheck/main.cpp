// pxvk-texcheck: texture results from a CUDA driver, to compare pxvk with
// NVIDIA's. Samples a 3D array through a texture reference (point and linear,
// clamp and border, normalized or not) and a buffer through a texture object,
// as 64-bit FleX does, and writes every result to a file.
//
//   pxvk-texcheck <nvcuda.dll> <out.bin> [<other.bin to compare with>]
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using Ptr = std::uint64_t;
struct ArrayDescriptor {
    std::size_t width, height, depth;
    int format;
    unsigned channels, flags;
};
struct Side {
    std::size_t x, y, z, lod;
    int type;
    const void *host;
    Ptr device;
    void *array, *reserved;
    std::size_t pitch, height;
};
struct Copy {
    Side src, dst;
    std::size_t width, height, depth;
};
struct ResourceDesc {
    int type, padding;
    struct {
        Ptr device;
        int format;
        unsigned channels;
        std::size_t bytes;
    } linear;
    char rest[104];
    unsigned flags;
};
struct TextureDesc {
    int address[3], filter;
    unsigned flags;
    char rest[236];
};

const char *kPtx = R"(.version 4.1
.target sm_52
.address_size 64
.global .texref vol;
.visible .entry volume(.param .u64 pin, .param .u64 pout)
{
.reg .u32 %r<4>;
.reg .u64 %a<4>;
.reg .f32 %f<8>;
mov.u32 %r0, %ctaid.x;
mov.u32 %r1, %ntid.x;
mov.u32 %r2, %tid.x;
mad.lo.s32 %r3, %r0, %r1, %r2;
mul.wide.u32 %a2, %r3, 16;
ld.param.u64 %a0, [pin];
ld.param.u64 %a1, [pout];
add.s64 %a0, %a0, %a2;
add.s64 %a1, %a1, %a2;
ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%a0];
tex.3d.v4.f32.f32 {%f4, %f5, %f6, %f7}, [vol, {%f0, %f1, %f2, %f3}];
st.global.v4.f32 [%a1], {%f4, %f5, %f6, %f7};
ret;
}
.visible .entry buffer(.param .u64 handle, .param .u64 pout)
{
.reg .u32 %r<4>;
.reg .u64 %a<4>;
.reg .f32 %f<4>;
mov.u32 %r0, %ctaid.x;
mov.u32 %r1, %ntid.x;
mov.u32 %r2, %tid.x;
mad.lo.s32 %r3, %r0, %r1, %r2;
mul.wide.u32 %a2, %r3, 16;
ld.param.u64 %a0, [handle];
ld.param.u64 %a1, [pout];
add.s64 %a1, %a1, %a2;
sub.s32 %r3, %r3, 8;
tex.1d.v4.f32.s32 {%f0, %f1, %f2, %f3}, [%a0, {%r3}];
st.global.v4.f32 [%a1], {%f0, %f1, %f2, %f3};
ret;
}
)";

HMODULE g_driver;
bool g_failed = false;

template <typename... Args>
void call(const char *name, Args... args)
{
    auto fn = reinterpret_cast<int (*)(Args...)>(reinterpret_cast<void *>(GetProcAddress(g_driver, name)));
    const int result = fn ? fn(args...) : -1;
    if (result != 0) {
        std::printf("%s failed: %d\n", name, result);
        g_failed = true;
    }
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 3) {
        std::printf("usage: pxvk-texcheck <nvcuda.dll> <out.bin> [<compare.bin>]\n");
        return 2;
    }
    g_driver = LoadLibraryA(argv[1]);
    if (!g_driver) {
        std::printf("cannot load %s\n", argv[1]);
        return 2;
    }
    char loaded[MAX_PATH] = "";
    GetModuleFileNameA(g_driver, loaded, MAX_PATH);
    std::printf("driver: %s\n", loaded);
    int device = 0;
    void *context = nullptr, *module = nullptr, *volume = nullptr, *buffer = nullptr, *texref = nullptr;
    call("cuInit", 0u);
    call("cuDeviceGet", &device, 0);
    call("cuCtxCreate_v2", &context, 0u, device);
    call("cuModuleLoadData", &module, static_cast<const void *>(kPtx));
    call("cuModuleGetFunction", &volume, module, "volume");
    call("cuModuleGetFunction", &buffer, module, "buffer");
    call("cuModuleGetTexRef", &texref, module, "vol");
    if (g_failed) return 2;

    constexpr int kThreads = 256, kGroups = 64, kSamples = kThreads * kGroups;
    constexpr std::size_t kBytes = kSamples * 16;
    const std::size_t size[3] = {7, 5, 6};
    std::mt19937 random(1);
    std::uniform_real_distribution<float> value(-10.0f, 10.0f), around(-2.0f, 9.0f);
    Ptr in = 0, out = 0;
    call("cuMemAlloc_v2", &in, kBytes);
    call("cuMemAlloc_v2", &out, kBytes);
    std::vector<float> results, output(kSamples * 4);
    const unsigned grid = kGroups, block = kThreads;
    auto run = [&](void *function, void **params) {
        call("cuLaunchKernel", function, grid, 1u, 1u, block, 1u, 1u, 0u, static_cast<void *>(nullptr), params,
             static_cast<void **>(nullptr));
        call("cuCtxSynchronize");
        call("cuMemcpyDtoH_v2", static_cast<void *>(output.data()), out, kBytes);
        results.insert(results.end(), output.begin(), output.end());
    };

    for (unsigned channels : {1u, 4u}) {
        std::vector<float> texels(size[0] * size[1] * size[2] * channels);
        for (float &t : texels) t = value(random);
        ArrayDescriptor d{size[0], size[1], size[2], 0x20, channels, 0};
        void *array = nullptr;
        call("cuArray3DCreate_v2", &array, &d);
        Copy c{};
        c.src.type = 1;
        c.src.host = texels.data();
        c.src.pitch = size[0] * channels * 4;
        c.src.height = size[1];
        c.dst.type = 3;
        c.dst.array = array;
        c.width = c.src.pitch;
        c.height = size[1];
        c.depth = size[2];
        call("cuMemcpy3D_v2", static_cast<const Copy *>(&c));
        call("cuTexRefSetArray", texref, array, 1u);
        for (int normalized = 0; normalized < 2; ++normalized)
            for (int linear = 0; linear < 2; ++linear)
                for (int address : {1 /* clamp */, 3 /* border */}) {
                    call("cuTexRefSetFlags", texref, normalized ? 2u : 0u);
                    call("cuTexRefSetFilterMode", texref, linear);
                    for (int dim = 0; dim < 3; ++dim) call("cuTexRefSetAddressMode", texref, dim, address);
                    std::vector<float> coords(kSamples * 4);
                    for (int i = 0; i < kSamples; ++i)
                        for (int axis = 0; axis < 3; ++axis) {
                            float x = around(random);
                            if (i % 4 == 0) x = std::floor(x * 2.0f) / 2.0f; // centres and edges
                            coords[i * 4 + axis] = normalized ? x / float(size[axis]) : x;
                        }
                    call("cuMemcpyHtoD_v2", in, static_cast<const void *>(coords.data()), kBytes);
                    void *params[] = {&in, &out};
                    run(volume, params);
                }
        call("cuArrayDestroy", array);
    }

    // The buffer fetch starts 8 elements before the start, to go out of range.
    for (unsigned channels : {1u, 4u}) {
        std::vector<float> data(1000 * channels);
        for (float &t : data) t = value(random);
        Ptr memory = 0;
        call("cuMemAlloc_v2", &memory, data.size() * 4);
        call("cuMemcpyHtoD_v2", memory, static_cast<const void *>(data.data()), data.size() * 4);
        ResourceDesc resource{};
        resource.type = 2;
        resource.linear.device = memory;
        resource.linear.format = 0x20;
        resource.linear.channels = channels;
        resource.linear.bytes = data.size() * 4;
        TextureDesc texture{};
        texture.flags = 1; // CU_TRSF_READ_AS_INTEGER
        unsigned long long handle = 0;
        call("cuTexObjectCreate", &handle, static_cast<const ResourceDesc *>(&resource),
             static_cast<const TextureDesc *>(&texture), static_cast<const void *>(nullptr));
        void *params[] = {&handle, &out};
        run(buffer, params);
        call("cuTexObjectDestroy", handle);
    }
    if (g_failed) return 2;

    if (FILE *f = std::fopen(argv[2], "wb")) {
        std::fwrite(results.data(), 4, results.size(), f);
        std::fclose(f);
    }
    std::printf("%u results written\n", static_cast<unsigned>(results.size()));
    if (argc < 4) return 0;
    std::vector<float> other(results.size());
    FILE *f = std::fopen(argv[3], "rb");
    if (!f || std::fread(other.data(), 4, other.size(), f) != other.size()) {
        std::printf("cannot read %s\n", argv[3]);
        return 2;
    }
    std::fclose(f);
    // One section per launch: 16 volume samplings (1 then 4 channels), 2 buffers.
    const std::size_t section = kSamples * 4;
    int differing_sections = 0;
    for (std::size_t s = 0; s * section < results.size(); ++s) {
        std::size_t different = 0;
        float worst = 0;
        for (std::size_t i = s * section; i < (s + 1) * section; ++i) {
            if (std::memcmp(&results[i], &other[i], 4) == 0) continue;
            ++different;
            worst = std::max(worst, std::fabs(results[i] - other[i]));
        }
        differing_sections += different != 0;
        if (s < 16)
            std::printf("volume channels=%d normalized=%d linear=%d %s: ", s < 8 ? 1 : 4, int(s / 4 % 2),
                        int(s / 2 % 2), s % 2 ? "border" : "clamp");
        else std::printf("buffer channels=%d: ", s == 16 ? 1 : 4);
        std::printf("%u of %u differ, largest %g\n", static_cast<unsigned>(different), static_cast<unsigned>(section), worst);
    }
    return differing_sections ? 1 : 0;
}
