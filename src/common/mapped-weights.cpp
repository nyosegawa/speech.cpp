#include "model-file.h"

#include <limits>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#elif !defined(__EMSCRIPTEN__)
#include <sys/mman.h>
#endif

#include "error.h"
#include "utf8.h"

namespace {

std::shared_ptr<void> map_weights(const std::string & path, size_t bytes) {
    std::unique_ptr<FILE, decltype(&std::fclose)> file(open_file(path, "rb"), &std::fclose);
    if (!file) throw Error(Fault::Io, "cannot open " + path);
#ifdef _WIN32
    HANDLE handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(file.get())));
    HANDLE mapping = CreateFileMappingW(handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mapping) {
        void * view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, bytes);
        CloseHandle(mapping);
        if (view) return {view, [](void * p) { UnmapViewOfFile(p); }};
    }
#elif !defined(__EMSCRIPTEN__)
    void * view = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fileno(file.get()), 0);
    if (view != MAP_FAILED) return {view, [bytes](void * p) { munmap(p, bytes); }};
#else
    (void) bytes;
    throw Error(Fault::Unsupported, "memory-mapped CPU weights need a native file system");
#endif
    throw Error(Fault::Io, "cannot map " + path + " for reading");
}

}  // namespace

ModelFile::ModelFile(const std::string & path, const Layout & layout, MappedCpu) : ModelFile(path, layout) {
    const uint64_t size = file_bytes(), start = gguf_get_data_offset(gguf_.get());
    if (size > std::numeric_limits<size_t>::max() || size <= start)
        throw Error(Fault::File, path + ": cannot map the model data in this address space");
    mapping_ = map_weights(path, (size_t) size);
    buffers_.emplace_back(ggml_backend_cpu_buffer_from_ptr(mapping_.get(), (size_t) size), ggml_backend_buffer_free);
    auto * buffer = buffers_.back().get();
    if (!buffer) throw Error(Fault::OutOfMemory, "cannot create a CPU buffer for " + path);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (int64_t i = 0; i < tensor_count(); ++i) {
        const auto name = tensor_name(i);
        auto * t = ggml_get_tensor(ctx_.get(), name.c_str());
        const uint64_t offset = gguf_get_tensor_offset(gguf_.get(), i);
        if (offset > size - start || ggml_backend_buffer_get_alloc_size(buffer, t) > size - start - offset)
            throw Error(Fault::File, path + ": tensor " + name + " extends beyond the file");
        auto * data = static_cast<char *>(mapping_.get()) + start + offset;
        if (ggml_backend_tensor_alloc(buffer, t, data) != GGML_STATUS_SUCCESS)
            throw Error(Fault::Device, "cannot bind " + name + " to the CPU mapping of " + path);
        by_name_.emplace(name, t);
    }
}
