// Lets the FleX 0.25 demo draw on OpenGL drivers other than NVIDIA's (Mesa).
// Its shaders use GL_EXT_geometry_shader4 and a few Cg names (float2, lerp,
// ddx), which only NVIDIA accepts. Inject this instead of nvcuda.dll
// (pxvk-launch --inject-dll pxvk-glcompat.dll demo.exe); it loads the
// nvcuda.dll beside it, hooks the application's glewInit and rewrites shader
// sources as they are passed to GL.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <cstring>
#include <string>

namespace {

using ShaderSourceFn = void(APIENTRY *)(unsigned, int, const char *const *, const int *);
using GlewInitFn = unsigned(APIENTRY *)();

HMODULE g_glew = nullptr;
GlewInitFn g_glew_init = nullptr;
ShaderSourceFn g_shader_source = nullptr;

void replace(std::string &text, const std::string &from, const std::string &to)
{
    for (std::size_t at = 0; (at = text.find(from, at)) != std::string::npos; at += to.size())
        text.replace(at, from.size(), to);
}

std::string translate(std::string source)
{
    const std::string extension = "#extension GL_EXT_geometry_shader4 : enable";
    if (source.find(extension) != std::string::npos) {
        replace(source, extension, "");
        replace(source, "#version 120", "");
        replace(source, "gl_PositionIn[0]", "gl_in[0].gl_Position");
        replace(source, "gl_TexCoordIn[0]", "gl_in[0].gl_TexCoord");
        // The demo's geometry shaders all expand a point into a quad, which
        // it declares with glProgramParameteriEXT.
        return "#version 150 compatibility\n"
               "layout(points) in;\n"
               "layout(triangle_strip, max_vertices = 4) out;\n" + source;
    }
    // The ground shader also needs int-to-float conversion (GLSL 1.20).
    if (source.find("float2") != std::string::npos)
        return "#version 120\n#define float2 vec2\n#define lerp mix\n#define ddx dFdx\n#define ddy dFdy\n" + source;
    return source;
}

void APIENTRY shader_source(unsigned shader, int count, const char *const *strings, const int *lengths)
{
    std::string source;
    for (int i = 0; i < count; ++i) {
        if (lengths && lengths[i] >= 0) source.append(strings[i], lengths[i]);
        else source.append(strings[i]);
    }
    source = translate(std::move(source));
    const char *text = source.c_str();
    g_shader_source(shader, 1, &text, nullptr);
}

// The geometry layout is in the translated source instead.
void APIENTRY program_parameter(unsigned, unsigned, int) {}

unsigned APIENTRY glew_init()
{
    const unsigned result = g_glew_init();
    auto source = reinterpret_cast<ShaderSourceFn *>(
        reinterpret_cast<void *>(GetProcAddress(g_glew, "__glewShaderSource")));
    auto parameter = reinterpret_cast<void **>(
        reinterpret_cast<void *>(GetProcAddress(g_glew, "__glewProgramParameteriEXT")));
    // NVIDIA's driver provides the entry point and takes the shaders as is.
    if (result == 0 && source && *source && parameter && !*parameter) {
        g_shader_source = *source;
        *source = shader_source;
        *parameter = reinterpret_cast<void *>(program_parameter);
    }
    return result;
}

// Points the executable's import of glew32's glewInit at the hook above.
void hook_glew_init()
{
    auto *base = reinterpret_cast<unsigned char *>(GetModuleHandleW(nullptr));
    const auto *dos = reinterpret_cast<const IMAGE_DOS_HEADER *>(base);
    const auto *nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(base + dos->e_lfanew);
    const IMAGE_DATA_DIRECTORY &dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!dir.VirtualAddress) return;
    for (auto *d = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR *>(base + dir.VirtualAddress); d->Name; ++d) {
        if (!d->OriginalFirstThunk) continue;
        auto *names = reinterpret_cast<IMAGE_THUNK_DATA *>(base + d->OriginalFirstThunk);
        auto *slots = reinterpret_cast<IMAGE_THUNK_DATA *>(base + d->FirstThunk);
        for (; names->u1.AddressOfData; ++names, ++slots) {
            if (IMAGE_SNAP_BY_ORDINAL(names->u1.Ordinal)) continue;
            const auto *import = reinterpret_cast<const IMAGE_IMPORT_BY_NAME *>(base + names->u1.AddressOfData);
            // __stdcall: decorated in 32-bit glew32.
            const char *name = reinterpret_cast<const char *>(import->Name);
            if (std::strcmp(name, "glewInit") != 0 && std::strcmp(name, "_glewInit@0") != 0) continue;
            g_glew = GetModuleHandleA(reinterpret_cast<const char *>(base + d->Name));
            DWORD old = 0;
            if (!g_glew || !VirtualProtect(&slots->u1.Function, sizeof(slots->u1.Function), PAGE_READWRITE, &old))
                return;
            g_glew_init = reinterpret_cast<GlewInitFn>(slots->u1.Function);
            slots->u1.Function = reinterpret_cast<decltype(slots->u1.Function)>(&glew_init);
            VirtualProtect(&slots->u1.Function, sizeof(slots->u1.Function), old, &old);
            return;
        }
    }
}

} // namespace

extern "C" BOOL WINAPI DllMain(HINSTANCE module, DWORD reason, LPVOID)
{
    if (reason != DLL_PROCESS_ATTACH) return TRUE;
    wchar_t path[MAX_PATH]{};
    const DWORD length = GetModuleFileNameW(module, path, MAX_PATH);
    wchar_t *slash = length && length < MAX_PATH ? wcsrchr(path, L'\\') : nullptr;
    if (!slash || slash + 12 > path + MAX_PATH) return FALSE;
    lstrcpyW(slash + 1, L"nvcuda.dll");
    if (!LoadLibraryW(path)) return FALSE;
    hook_glew_init();
    return TRUE;
}
