#pragma once
// Thin C interface to NVIDIA DLSS super resolution (NGX). Implemented in dlss.cpp.
#include <vulkan/vulkan.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

//! True if the DLSS upscaler baseline was requested through UPSCALER=dlss
static inline int dlss_requested(void) {
	const char* upscaler = getenv("UPSCALER");
	return upscaler && strcmp(upscaler, "dlss") == 0;
}

//! True for any half-resolution upscaling mode: UPSCALER=dlss or UPSCALER=bilinear
//! (the same half-resolution jittered render, but upscaled with plain bilinear filtering)
static inline int upscaler_requested(void) {
	const char* upscaler = getenv("UPSCALER");
	return upscaler && (strcmp(upscaler, "dlss") == 0 || strcmp(upscaler, "bilinear") == 0);
}

//! True if content-adaptive variable rate shading was requested through VRS=1 (a shading rate image is derived from the
//! luminance contrast of the previous frame, as in NVIDIA adaptive shading)
static inline int vrs_requested(void) {
	const char* vrs = getenv("VRS");
	return vrs && atoi(vrs) != 0;
}

#ifdef __cplusplus
extern "C" {
#endif

typedef struct dlss_image_s {
	VkImage image;
	VkImageView view;
	VkFormat format;
	VkImageAspectFlags aspect;
	uint32_t width;
	uint32_t height;
} dlss_image_t;

typedef struct dlss_eval_s {
	dlss_image_t color;
	dlss_image_t depth;
	dlss_image_t motion_vectors;
	dlss_image_t output;
	//! Sub-pixel jitter applied to the projection in render-resolution pixels
	float jitter_x;
	float jitter_y;
	//! Scale applied to motion vectors to convert them to render-resolution pixels
	float mv_scale_x;
	float mv_scale_y;
	int reset;
	int depth_inverted;
} dlss_eval_t;

//! Retrieves the Vulkan extensions NGX requires. The returned arrays are owned by NGX.
int dlss_get_required_extensions(uint32_t* instance_count, const char*** instance_exts, uint32_t* device_count, const char*** device_exts);
//! Initializes NGX. feature_lib_dir is searched for libnvidia-ngx-dlss.so.
int dlss_init(VkInstance instance, VkPhysicalDevice physical_device, VkDevice device, const char* feature_lib_dir);
//! Creates the DLSS feature (once) for the given resolutions. Records into cmd.
int dlss_ensure_feature(VkCommandBuffer cmd, uint32_t render_width, uint32_t render_height, uint32_t output_width, uint32_t output_height, float scale, int hdr);
//! Records the DLSS upscaling pass into cmd.
int dlss_evaluate(VkCommandBuffer cmd, const dlss_eval_t* eval);
//! Releases the DLSS feature so that it is recreated for new resolutions (after a resize)
void dlss_release_feature(void);
void dlss_shutdown(VkDevice device);

#ifdef __cplusplus
}
#endif
