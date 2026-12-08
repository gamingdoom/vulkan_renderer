#include "dlss.h"
#include "nvsdk_ngx_vk.h"
#include "nvsdk_ngx_helpers_vk.h"
#include <stdio.h>
#include <string>
#include <string.h>

static NVSDK_NGX_Parameter* g_params = nullptr;
static NVSDK_NGX_Handle* g_feature = nullptr;
static uint32_t g_feature_dims[4] = {};

static void ngx_log(const char* what, NVSDK_NGX_Result result) {
	if (NVSDK_NGX_FAILED(result)) {
		printf("DLSS: %s failed (0x%08x).\n", what, (unsigned) result);
	}
}

extern "C" int dlss_get_required_extensions(uint32_t* instance_count, const char*** instance_exts, uint32_t* device_count, const char*** device_exts) {
	NVSDK_NGX_Result result = NVSDK_NGX_VULKAN_RequiredExtensions(instance_count, instance_exts, device_count, device_exts);
	ngx_log("NVSDK_NGX_VULKAN_RequiredExtensions", result);
	return NVSDK_NGX_FAILED(result);
}

extern "C" int dlss_init(VkInstance instance, VkPhysicalDevice physical_device, VkDevice device, const char* feature_lib_dir) {
	static std::wstring lib_dir_w;
	lib_dir_w.assign(feature_lib_dir, feature_lib_dir + strlen(feature_lib_dir));
	static const wchar_t* paths[1];
	paths[0] = lib_dir_w.c_str();
	NVSDK_NGX_FeatureCommonInfo common_info = {};
	common_info.PathListInfo.Path = paths;
	common_info.PathListInfo.Length = 1;
	NVSDK_NGX_Result result = NVSDK_NGX_VULKAN_Init_with_ProjectID("8a0b7f3e-6a4e-4a53-9a0e-0c0a0a5a2f01", NVSDK_NGX_ENGINE_TYPE_CUSTOM, "1.0",
		L"/tmp", instance, physical_device, device, nullptr, nullptr, &common_info);
	ngx_log("NVSDK_NGX_VULKAN_Init_with_ProjectID", result);
	if (NVSDK_NGX_FAILED(result)) {
		return 1;
	}
	result = NVSDK_NGX_VULKAN_GetCapabilityParameters(&g_params);
	ngx_log("GetCapabilityParameters", result);
	if (NVSDK_NGX_FAILED(result)) {
		return 1;
	}
	int available = 0;
	int needs_update = 0;
	NVSDK_NGX_Parameter_GetI(g_params, NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver, &needs_update);
	NVSDK_NGX_Parameter_GetI(g_params, NVSDK_NGX_Parameter_SuperSampling_Available, &available);
	if (!available) {
		printf("DLSS super sampling is not available (needs updated driver: %d).\n", needs_update);
		return 1;
	}
	return 0;
}

extern "C" int dlss_ensure_feature(VkCommandBuffer cmd, uint32_t render_width, uint32_t render_height, uint32_t output_width, uint32_t output_height, float scale, int hdr) {
	if (g_feature) {
		return 0;
	}
	NVSDK_NGX_DLSS_Create_Params create_params = {};
	create_params.Feature.InWidth = render_width;
	create_params.Feature.InHeight = render_height;
	create_params.Feature.InTargetWidth = output_width;
	create_params.Feature.InTargetHeight = output_height;
	// Pick the DLSS mode whose nominal per-axis scale is closest to the requested one
	// MaxPerf is 0.50, Balanced is 0.58, MaxQuality is 0.667 and DLAA is 1.0
	NVSDK_NGX_PerfQuality_Value mode = NVSDK_NGX_PerfQuality_Value_MaxPerf;
	if (scale > 0.54f) {
		mode = NVSDK_NGX_PerfQuality_Value_Balanced;
	}
	if (scale > 0.625f) {
		mode = NVSDK_NGX_PerfQuality_Value_MaxQuality;
	}
	// UltraQuality is not supported. Anything between Quality (0.667) and native uses Quality with the requested (larger)
	// input resolution, and only a 1:1 resolution uses DLAA.
	if (scale > 0.99f) {
		mode = NVSDK_NGX_PerfQuality_Value_DLAA;
	}
	create_params.Feature.InPerfQualityValue = mode;
	// Motion vectors are rendered at the render resolution. Without MVLowRes DLSS expects display resolution vectors.
	int flags = NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;
	if (hdr) {
		flags |= NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;
	}
	create_params.InFeatureCreateFlags = flags;
	NVSDK_NGX_Parameter* params = nullptr;
	if (NVSDK_NGX_FAILED(NVSDK_NGX_VULKAN_AllocateParameters(&params))) {
		return 1;
	}
	// DLSS_PRESET=J|K|L|M pins the DLSS render preset (the model) for every mode; unset = the driver's default per mode
	if (const char* preset_name = getenv("DLSS_PRESET")) {
		unsigned int preset = NVSDK_NGX_DLSS_Hint_Render_Preset_Default;
		switch (preset_name[0]) {
			case 'J': preset = NVSDK_NGX_DLSS_Hint_Render_Preset_J; break;
			case 'K': preset = NVSDK_NGX_DLSS_Hint_Render_Preset_K; break;
			case 'L': preset = NVSDK_NGX_DLSS_Hint_Render_Preset_L; break;
			case 'M': preset = NVSDK_NGX_DLSS_Hint_Render_Preset_M; break;
			default: break;
		}
		NVSDK_NGX_Parameter_SetUI(params, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA, preset);
		NVSDK_NGX_Parameter_SetUI(params, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality, preset);
		NVSDK_NGX_Parameter_SetUI(params, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced, preset);
		NVSDK_NGX_Parameter_SetUI(params, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance, preset);
		NVSDK_NGX_Parameter_SetUI(params, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance, preset);
	}
	NVSDK_NGX_Result result = NGX_VULKAN_CREATE_DLSS_EXT(cmd, 1, 1, &g_feature, params, &create_params);
	ngx_log("create DLSS feature", result);
	NVSDK_NGX_VULKAN_DestroyParameters(params);
	return NVSDK_NGX_FAILED(result);
}

static NVSDK_NGX_Resource_VK make_resource(const dlss_image_t& image, bool read_write) {
	VkImageSubresourceRange range = {image.aspect, 0, 1, 0, 1};
	return NVSDK_NGX_Create_ImageView_Resource_VK(image.view, image.image, range, image.format, image.width, image.height, read_write);
}

extern "C" int dlss_evaluate(VkCommandBuffer cmd, const dlss_eval_t* eval_info) {
	if (!g_feature) {
		return 1;
	}
	NVSDK_NGX_Resource_VK color = make_resource(eval_info->color, false);
	NVSDK_NGX_Resource_VK depth = make_resource(eval_info->depth, false);
	NVSDK_NGX_Resource_VK motion_vectors = make_resource(eval_info->motion_vectors, false);
	NVSDK_NGX_Resource_VK output = make_resource(eval_info->output, true);
	NVSDK_NGX_VK_DLSS_Eval_Params eval_params = {};
	eval_params.Feature.pInColor = &color;
	eval_params.Feature.pInOutput = &output;
	eval_params.pInDepth = &depth;
	eval_params.pInMotionVectors = &motion_vectors;
	eval_params.InJitterOffsetX = eval_info->jitter_x;
	eval_params.InJitterOffsetY = eval_info->jitter_y;
	eval_params.InRenderSubrectDimensions = {eval_info->color.width, eval_info->color.height};
	eval_params.InReset = eval_info->reset;
	eval_params.InMVScaleX = eval_info->mv_scale_x;
	eval_params.InMVScaleY = eval_info->mv_scale_y;
	NVSDK_NGX_Parameter* params = nullptr;
	if (NVSDK_NGX_FAILED(NVSDK_NGX_VULKAN_AllocateParameters(&params))) {
		return 1;
	}
	NVSDK_NGX_Result result = NGX_VULKAN_EVALUATE_DLSS_EXT(cmd, g_feature, params, &eval_params);
	ngx_log("evaluate DLSS", result);
	NVSDK_NGX_VULKAN_DestroyParameters(params);
	return NVSDK_NGX_FAILED(result);
}

extern "C" void dlss_release_feature(void) {
	if (g_feature) {
		NVSDK_NGX_VULKAN_ReleaseFeature(g_feature);
		g_feature = nullptr;
	}
}

extern "C" void dlss_shutdown(VkDevice device) {
	if (g_feature) {
		NVSDK_NGX_VULKAN_ReleaseFeature(g_feature);
		g_feature = nullptr;
	}
	if (g_params) {
		NVSDK_NGX_VULKAN_DestroyParameters(g_params);
		g_params = nullptr;
	}
	NVSDK_NGX_VULKAN_Shutdown1(device);
}
