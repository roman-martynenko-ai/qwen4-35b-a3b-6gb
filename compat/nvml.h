#pragma once

// Build-only declaration shim for the four NVIDIA NVML entry points that
// b13045 resolves with GetProcAddress/dlsym. No static NVML import or library.
// ABI declarations and ID values checked against NVIDIA NVML from CUDA 12.9.
#ifdef __cplusplus
extern "C" {
#endif
typedef struct nvmlDevice_st * nvmlDevice_t;
typedef enum nvmlReturn_enum {
    NVML_SUCCESS = 0,
    QF_NVML_RETURN_FORCE_INT = 0x7fffffff
} nvmlReturn_t;
typedef enum nvmlBrandType_enum {
    NVML_BRAND_UNKNOWN = 0,
    NVML_BRAND_QUADRO = 1,
    NVML_BRAND_QUADRO_RTX = 12,
    NVML_BRAND_NVIDIA_RTX = 13,
    QF_NVML_BRAND_FORCE_INT = 0x7fffffff
} nvmlBrandType_t;
#if defined(_WIN32)
#define QF_NVML_CALL __cdecl
#else
#define QF_NVML_CALL
#endif
nvmlReturn_t QF_NVML_CALL nvmlInit_v2(void);
nvmlReturn_t QF_NVML_CALL nvmlShutdown(void);
nvmlReturn_t QF_NVML_CALL nvmlDeviceGetHandleByPciBusId_v2(const char * pciBusId, nvmlDevice_t * device);
nvmlReturn_t QF_NVML_CALL nvmlDeviceGetBrand(nvmlDevice_t device, nvmlBrandType_t * type);
#undef QF_NVML_CALL
#ifdef __cplusplus
}
static_assert(sizeof(nvmlReturn_t) == 4 && sizeof(nvmlBrandType_t) == 4, "NVML ABI");
#endif
