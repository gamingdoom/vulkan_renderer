#include "dlss.h"
#include "nvsdk_ngx_vk.h"
#include "nvsdk_ngx_helpers_vk.h"
#include <stdio.h>
#include <string>
#include <string.h>

static NVSDK_NGX_Parameter* g_params = nullptr;
static NVSDK_NGX_Handle* g_feature = nullptr;
static uint32_t g_feature_dims[4] = {};

static void ngx_log(const char* what, NVSDK_NGX_Result r) {
	if (NVSDK_NGX_FAILED(r))
		printf("DLSS: %s failed (0x%08x).\n", what, (unsigned) r);
}

extern "C" int dlss_get_required_extensions(uint32_t* instance_count, const char*** instance_exts, uint32_t* device_count, const char*** device_exts) {
	NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_RequiredExtensions(instance_count, instance_exts, device_count, device_exts);
	ngx_log("NVSDK_NGX_VULKAN_RequiredExtensions", r);
	return NVSDK_NGX_FAILED(r);
}

extern "C" int dlss_init(VkInstance instance, VkPhysicalDevice physical_device, VkDevice device, const char* feature_lib_dir) {
	static std::wstring lib_dir_w;
	lib_dir_w.assign(feature_lib_dir, feature_lib_dir + strlen(feature_lib_dir));
	static const wchar_t* paths[1];
	paths[0] = lib_dir_w.c_str();
	NVSDK_NGX_FeatureCommonInfo common = {};
	common.PathListInfo.Path = paths;
	common.PathListInfo.Length = 1;
	NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_Init_with_ProjectID("8a0b7f3e-6a4e-4a53-9a0e-0c0a0a5a2f01", NVSDK_NGX_ENGINE_TYPE_CUSTOM, "1.0",
		L"/tmp", instance, physical_device, device, nullptr, nullptr, &common);
	ngx_log("NVSDK_NGX_VULKAN_Init_with_ProjectID", r);
	if (NVSDK_NGX_FAILED(r)) return 1;
	r = NVSDK_NGX_VULKAN_GetCapabilityParameters(&g_params);
	ngx_log("GetCapabilityParameters", r);
	if (NVSDK_NGX_FAILED(r)) return 1;
	int available = 0, needs_update = 0;
	NVSDK_NGX_Parameter_GetI(g_params, NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver, &needs_update);
	NVSDK_NGX_Parameter_GetI(g_params, NVSDK_NGX_Parameter_SuperSampling_Available, &available);
	if (!available) {
		printf("DLSS super sampling is not available (needs updated driver: %d).\n", needs_update);
		return 1;
	}
	return 0;
}

extern "C" int dlss_ensure_feature(VkCommandBuffer cmd, uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh, float scale, int hdr) {
	if (g_feature) return 0;
	NVSDK_NGX_DLSS_Create_Params create = {};
	create.Feature.InWidth = rw;
	create.Feature.InHeight = rh;
	create.Feature.InTargetWidth = ow;
	create.Feature.InTargetHeight = oh;
	// Pick the DLSS mode whose nominal per-axis scale is closest to the requested one
	NVSDK_NGX_PerfQuality_Value mode = NVSDK_NGX_PerfQuality_Value_MaxPerf;       // 0.50
	if (scale > 0.54f) mode = NVSDK_NGX_PerfQuality_Value_Balanced;               // 0.58
	if (scale > 0.625f) mode = NVSDK_NGX_PerfQuality_Value_MaxQuality;            // 0.667
	// UltraQuality is not supported; anything between Quality (0.667) and native uses Quality with the
	// requested (larger) input resolution, and only a 1:1 resolution uses DLAA.
	if (scale > 0.99f) mode = NVSDK_NGX_PerfQuality_Value_DLAA;                   // 1.0
	create.Feature.InPerfQualityValue = mode;
	// Motion vectors are rendered at the render resolution: without MVLowRes DLSS expects display resolution vectors
	int flags = NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;
	if (hdr) flags |= NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;
	create.InFeatureCreateFlags = flags;
	NVSDK_NGX_Parameter* params = nullptr;
	if (NVSDK_NGX_FAILED(NVSDK_NGX_VULKAN_AllocateParameters(&params))) return 1;
	NVSDK_NGX_Result r = NGX_VULKAN_CREATE_DLSS_EXT(cmd, 1, 1, &g_feature, params, &create);
	ngx_log("create DLSS feature", r);
	NVSDK_NGX_VULKAN_DestroyParameters(params);
	return NVSDK_NGX_FAILED(r);
}

static NVSDK_NGX_Resource_VK make_resource(const dlss_image_t& img, bool read_write) {
	VkImageSubresourceRange range = {img.aspect, 0, 1, 0, 1};
	return NVSDK_NGX_Create_ImageView_Resource_VK(img.view, img.image, range, img.format, img.width, img.height, read_write);
}

extern "C" int dlss_evaluate(VkCommandBuffer cmd, const dlss_eval_t* e) {
	if (!g_feature) return 1;
	NVSDK_NGX_Resource_VK color = make_resource(e->color, false);
	NVSDK_NGX_Resource_VK depth = make_resource(e->depth, false);
	NVSDK_NGX_Resource_VK mv = make_resource(e->motion_vectors, false);
	NVSDK_NGX_Resource_VK out = make_resource(e->output, true);
	NVSDK_NGX_VK_DLSS_Eval_Params eval = {};
	eval.Feature.pInColor = &color;
	eval.Feature.pInOutput = &out;
	eval.pInDepth = &depth;
	eval.pInMotionVectors = &mv;
	eval.InJitterOffsetX = e->jitter_x;
	eval.InJitterOffsetY = e->jitter_y;
	eval.InRenderSubrectDimensions = {e->color.width, e->color.height};
	eval.InReset = e->reset;
	eval.InMVScaleX = e->mv_scale_x;
	eval.InMVScaleY = e->mv_scale_y;
	NVSDK_NGX_Parameter* params = nullptr;
	if (NVSDK_NGX_FAILED(NVSDK_NGX_VULKAN_AllocateParameters(&params))) return 1;
	NVSDK_NGX_Result r = NGX_VULKAN_EVALUATE_DLSS_EXT(cmd, g_feature, params, &eval);
	ngx_log("evaluate DLSS", r);
	NVSDK_NGX_VULKAN_DestroyParameters(params);
	return NVSDK_NGX_FAILED(r);
}

extern "C" void dlss_release_feature(void) {
	if (g_feature) { NVSDK_NGX_VULKAN_ReleaseFeature(g_feature); g_feature = nullptr; }
}

extern "C" void dlss_shutdown(VkDevice device) {
	if (g_feature) { NVSDK_NGX_VULKAN_ReleaseFeature(g_feature); g_feature = nullptr; }
	if (g_params) { NVSDK_NGX_VULKAN_DestroyParameters(g_params); g_params = nullptr; }
	NVSDK_NGX_VULKAN_Shutdown1(device);
}
