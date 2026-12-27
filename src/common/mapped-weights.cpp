#include "model-file.h"

#include <limits>

#if defined(__APPLE__) && defined(__aarch64__)
#include <mach/mach.h>
#endif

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

uint64_t ModelFile::MappedCpu::memory_limit() {
#if defined(__APPLE__) && defined(__aarch64__)
    // Metal reports the recommended working set minus this process's allocations. Mapped CPU experts
    // and other applications share the same RAM. Only free and inactive pages are available for new weights.
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const auto host = mach_host_self();
    const auto result = host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count);
    mach_port_deallocate(mach_task_self(), host);
    if (result != KERN_SUCCESS) throw Error(Fault::Device, "cannot read available memory for mapped weights");
    return ((uint64_t) vm.free_count + vm.inactive_count) * vm_page_size;
#else
    return UINT64_MAX;
#endif
}

ModelFile::ModelFile(const std::string & path, const Layout & layout, MappedCpu selection) : ModelFile(path, layout) {
    const uint64_t size = file_bytes(), start = gguf_get_data_offset(gguf_.get());
    if (size > std::numeric_limits<size_t>::max() || size <= start)
        throw Error(Fault::File, path + ": cannot map the model data in this address space");
    if (selection.upload) {
        allocate(selection.upload);
        load();
        if (by_name_.size() == (size_t) tensor_count()) return;
    }
    mapping_ = map_weights(path, (size_t) size);
    buffers_.emplace_back(ggml_backend_cpu_buffer_from_ptr(mapping_.get(), (size_t) size), ggml_backend_buffer_free);
    auto * buffer = buffers_.back().get();
    if (!buffer) throw Error(Fault::OutOfMemory, "cannot create a CPU buffer for " + path);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (int64_t i = 0; i < tensor_count(); ++i) {
        const auto name = tensor_name(i);
        if (by_name_.count(name)) continue;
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
