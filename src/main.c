//  Copyright (C) 2021, Christoph Peters, Karlsruhe Institute of Technology
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
//
//  This program is distributed in the hope that it will be useful,
//  but WITHOUT ANY WARRANTY; without even the implied warranty of
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//  GNU General Public License for more details.
//
//  You should have received a copy of the GNU General Public License
//  along with this program.  If not, see <https://www.gnu.org/licenses/>.


#include "main.h"
#include "math_utilities.h"
#include "string_utilities.h"
#include "frame_timer.h"
#include "user_interface.h"
#include "textures.h"
#include "dlss.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <stdlib.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <time.h>


/*! GLFW callbacks do not support passing a user-defined pointer. Thus, we have
	a single static, global pointer to the running application to give them access
	to whatever they need.*/
static application_t* g_glfw_application = NULL;

const char* const g_scene_paths[][4] = {
	{"Cornell box", "data/cornell_box.vks", "data/cornell_box_textures", "data/quicksaves/cornell_box.save"},
	{"MIS plane", "data/mis_plane.vks", "data/mis_plane_textures", "data/quicksaves/mis_plane.save"},
	{"Roughness planes", "data/roughness_planes.vks", "data/roughness_planes_textures", "data/quicksaves/roughness_planes.save"},
	{"Shadowed plane", "data/shadowed_plane.vks", "data/shadowed_plane_textures", "data/quicksaves/shadowed_plane.save"},
	{"Arcade", "data/Arcade.vks", "data/Arcade_textures", "data/quicksaves/Arcade.save"},
	{"Living room", "data/living_room.vks", "data/living_room_textures", "data/quicksaves/living_room.save"},
	{"Attic", "data/attic.vks", "data/attic_textures", "data/quicksaves/attic.save"},
	{"Bistro inside", "data/Bistro_inside.vks", "data/Bistro_textures", "data/quicksaves/Bistro_inside.save"},
	{"Bistro outside", "data/Bistro_outside.vks", "data/Bistro_textures", "data/quicksaves/Bistro_outside.save"},
};


//! DLSS baseline state. Enabled by UPSCALER=dlss; the scene is then rendered
//! at half resolution with jitter and motion vectors and upscaled with NGX.
static VkBool32 g_dlss = VK_FALSE;
static VkExtent2D g_render_extent = {0, 0};
static float g_render_scale = 0.5f;
//! Feed DLSS linear HDR color (exposure applied, no encoding) instead of encoded LDR. UPSCALER_LDR=1 disables.
static VkBool32 g_hdr = VK_FALSE;
//! Content-adaptive variable rate shading (VRS=1): the shading subpass reads a shading rate attachment that a compute pass
//! derives from the luminance contrast of the previous frame
static VkBool32 g_vrs = VK_FALSE;
static VkExtent2D g_vrs_texel = {16, 16};
static VkBool32 g_vrs_rate_initialized = VK_FALSE;
static float g_previous_unjittered_world_to_projection[4][4];
static VkBool32 g_have_previous_matrix = VK_FALSE;
static uint32_t g_dlss_frame = 0;
//! Added to the frame index when choosing the jitter phase (JITTER_OFFSET), so that reference renders with different
//! offsets sample different sub-pixel positions
static uint32_t g_jitter_offset = 0;
//! JITTER_FIXED=k: use Halton phase k for every frame (one sub-pixel position per run; averaging runs gives an AA image)
static int g_jitter_fixed = -1;
//! JITTER_PLAIN=1: apply the Halton jitter in the normal (non-upscaler) render path, e.g. so that CCR runs on a jittered render
//! with the normal render pass and linear colors. Combined with JITTER_FIXED / ACCUM_JITTER it provides anti-aliasing by averaging.
static VkBool32 g_jitter_plain = VK_FALSE;
static float g_dlss_jitter[2] = {0.0f, 0.0f};
static int g_dlss_mv_sign = 1;
static int g_dlss_jitter_sign_x = -1;
static int g_dlss_jitter_sign_y = 1;
static int g_dlss_depth_inverted = 0;

//! Halton low-discrepancy sequence
static float halton(uint32_t index, uint32_t base) {
	float fraction = 1.0f;
	float result = 0.0f;
	while (index > 0) {
		fraction /= (float) base;
		result += fraction * (float) (index % base);
		index /= base;
	}
	return result;
}

/*! Writes the camera and lights of the given scene into its associated
	quicksave file.*/
void quick_save(scene_specification_t* scene) {
	FILE* file = fopen(scene->quick_save_path, "wb");
	if (!file) {
		printf("Quick save failed. Please check path and permissions: %s\n", scene->quick_save_path);
		return;
	}
	fwrite(&scene->camera, sizeof(scene->camera), 1, file);
	uint32_t legacy_count = 0;
	fwrite(&legacy_count, sizeof(uint32_t), 1, file);
	fwrite(&scene->polygonal_light_count, sizeof(uint32_t), 1, file);
	for (uint32_t i = 0; i != scene->polygonal_light_count; ++i) {
		polygonal_light_t* light = &scene->polygonal_lights[i];
		fwrite(light, POLYGONAL_LIGHT_QUICKSAVE_SIZE, 1, file);
		size_t path_size = 0;
		if (light->texture_file_path) {
			path_size = strlen(light->texture_file_path) + 1;
			fwrite(&path_size, sizeof(path_size), 1, file);
			fwrite(light->texture_file_path, sizeof(char), path_size, file);
		}
		else
			fwrite(&path_size, sizeof(path_size), 1, file);
		// Write NULL pointers for backward compatibility
		float* null_pointers[2] = {NULL, NULL};
		fwrite(null_pointers, sizeof(float*), 2, file);
		fwrite(light->vertices_plane_space, sizeof(float), 4 * light->vertex_count, file);
	}
	fclose(file);
}

/*! Loads camera and light sources from the quicksave file specified for the
	given scene and writes them into the scene specification. If the number or
	texturing of lights changes, booleans in the given updates structure (if
	any) are set accordingly.*/
void quick_load(scene_specification_t* scene, application_updates_t* updates) {
	FILE* file = fopen(scene->quick_save_path, "rb");
	if (!file) {
		printf("Failed to load a quick save. Please check path and permissions: %s\n", scene->quick_save_path);
		return;
	}
	// Load the camera
	fread(&scene->camera, sizeof(scene->camera), 1, file);
	// Legacy
	uint32_t legacy_count;
	fread(&legacy_count, sizeof(uint32_t), 1, file);
	// Load polygonal lights
	uint32_t old_polygonal_light_count = scene->polygonal_light_count;
	polygonal_light_t* old_polygonal_lights = scene->polygonal_lights;
	scene->polygonal_light_count = 0;
	fread(&scene->polygonal_light_count, sizeof(uint32_t), 1, file);
	VkBool32 vertex_count_changed = VK_FALSE;
	scene->polygonal_lights = malloc(sizeof(polygonal_light_t) * scene->polygonal_light_count);
	for (uint32_t i = 0; i != scene->polygonal_light_count; ++i) {
		polygonal_light_t* light = &scene->polygonal_lights[i];
		fread(light, POLYGONAL_LIGHT_QUICKSAVE_SIZE, 1, file);
		if (i < old_polygonal_light_count && light->vertex_count != old_polygonal_lights[i].vertex_count)
			vertex_count_changed = VK_TRUE;
		// Quick fix for legacy files
		if (light->scaling_y <= 0.0f) light->scaling_y = light->scaling_x;
		// Read the texture file path (if any)
		size_t path_size = 0;
		fread(&path_size, sizeof(path_size), 1, file);
		light->texture_file_path = NULL;
		if (path_size) {
			light->texture_file_path = malloc(sizeof(char) * path_size);
			fread(light->texture_file_path, sizeof(char), path_size, file);
			if (i < old_polygonal_light_count && old_polygonal_lights[i].texture_file_path != NULL && strcmp(light->texture_file_path, old_polygonal_lights[i].texture_file_path) != 0)
				updates->update_light_textures = VK_TRUE;
		}
		// Read NULL pointers for backward compatibility
		fread(&light->vertices_plane_space, sizeof(float*), 2, file);
		light->fan_areas = NULL;
		// Allocate and read vertex locations
		set_polygonal_light_vertex_count(light, light->vertex_count);
		fread(light->vertices_plane_space, sizeof(float), 4 * light->vertex_count, file);
	}
	for (uint32_t i = 0; i != old_polygonal_light_count; ++i)
		destroy_polygonal_light(&old_polygonal_lights[i]);
	free(old_polygonal_lights);
	fclose(file);
	if (updates)
		updates->update_light_count |= old_polygonal_light_count != scene->polygonal_light_count || vertex_count_changed;
}


//! Fills the given object with a complete specification of the default scene
void specify_default_scene(scene_specification_t* scene) {
	uint32_t scene_index = scene_attic;
	// SCENE=living_room (or another scene name, lowercase with underscores) selects a different scene for scripted runs; its
	// quick save provides the camera and lights
	const char* scene_name = getenv("SCENE");
	if (scene_name && strcmp(scene_name, "attic") != 0) {
		static const struct { const char* name; uint32_t index; } scene_names[] = {
			{"cornell_box", scene_cornell_box}, {"mis_plane", scene_mis_plane}, {"roughness_planes", scene_roughness_planes},
			{"shadowed_plane", scene_shadowed_plane}, {"arcade", scene_arcade}, {"living_room", scene_living_room},
			{"bistro_inside", scene_bistro_inside}, {"bistro_outside", scene_bistro_outside},
		};
		for (uint32_t i = 0; i != COUNT_OF(scene_names); ++i) {
			if (strcmp(scene_name, scene_names[i].name) == 0) {
				scene_index = scene_names[i].index;
			}
		}
	}
	scene->file_path = copy_string(g_scene_paths[scene_index][1]);
	scene->texture_path = copy_string(g_scene_paths[scene_index][2]);
	scene->quick_save_path = copy_string(g_scene_paths[scene_index][3]);
	first_person_camera_t camera = {
		.near = 0.05f, .far = 1.0e3f,
		.vertical_fov = 0.33f * M_PI_F,
		.rotation_x = 0.43f * M_PI_F,
		.rotation_z = 1.3f * M_PI_F,
		.position_world_space = {-3.0f, -2.0f, 1.65f},
		.speed = 2.0f
	};
	scene->camera = camera;
	// Create a polygonal light
	scene->polygonal_light_count = 1;
	polygonal_light_t default_light;
	memset(&default_light, 0, sizeof(default_light));
	default_light.rotation_angles[0] = 0.5f * M_PI_F;
	default_light.scaling_x = default_light.scaling_y = 1.0f;
	default_light.radiant_flux[0] = default_light.radiant_flux[1] = default_light.radiant_flux[2] = 1.0f;
	set_polygonal_light_vertex_count(&default_light, 4);
	default_light.vertices_plane_space[0 * 4 + 0] = 0.0f;
	default_light.vertices_plane_space[0 * 4 + 1] = 0.0f;
	default_light.vertices_plane_space[1 * 4 + 0] = 1.0f;
	default_light.vertices_plane_space[1 * 4 + 1] = 0.0f;
	default_light.vertices_plane_space[2 * 4 + 0] = 1.0f;
	default_light.vertices_plane_space[2 * 4 + 1] = 1.0f;
	default_light.vertices_plane_space[3 * 4 + 0] = 0.0f;
	default_light.vertices_plane_space[3 * 4 + 1] = 1.0f;
	scene->polygonal_lights = malloc(sizeof(default_light));
	scene->polygonal_lights[0] = default_light;
	// Try to quick load. Upon success, it will override the defaults above.
	quick_load(scene, NULL);
}


//! \return The minimal number of vertices in a single polygonal light (3 if
//!		there are no polygonal lights)
uint32_t get_min_polygonal_light_vertex_count(const scene_specification_t* scene_specification) {
	if (!scene_specification->polygonal_light_count) return 3;
	uint32_t minimum = 0x7FFFFFFF;
	for (uint32_t i = 0; i != scene_specification->polygonal_light_count; ++i)
		if (minimum > scene_specification->polygonal_lights[i].vertex_count)
			minimum = scene_specification->polygonal_lights[i].vertex_count;
	return minimum;
}

//! \return The maximal number of vertices in a single polygonal light (3 if
//!		there are no polygonal lights)
uint32_t get_max_polygonal_light_vertex_count(const scene_specification_t* scene_specification) {
	uint32_t maximum = 3;
	for (uint32_t i = 0; i != scene_specification->polygonal_light_count; ++i)
		if (maximum < scene_specification->polygonal_lights[i].vertex_count)
			maximum = scene_specification->polygonal_lights[i].vertex_count;
	return maximum;
}

//! \return The maximal number of vertices in a polygon for a polygonal light
//!		that may occur after clipping
uint32_t get_max_polygon_vertex_count(const scene_specification_t* scene_specification, const render_settings_t* render_settings) {
	uint32_t max_polygonal_light_vertex_count = get_max_polygonal_light_vertex_count(scene_specification);
	sampling_strategies_t sampling_strategies = render_settings->sampling_strategies;
	switch (render_settings->polygon_sampling_technique) {
	case sample_polygon_clipped_solid_angle:
	case sample_polygon_bilinear_cosine_warp_clipping_hart:
	case sample_polygon_biquadratic_cosine_warp_clipping_hart:
	case sample_polygon_projected_solid_angle_arvo:
	case sample_polygon_projected_solid_angle:
	case sample_polygon_projected_solid_angle_biased:
		// Each time the polygon is clipped, that may create another vertex
		return max_polygonal_light_vertex_count + 1;
	case sample_polygon_baseline:
	case sample_polygon_area_turk:
	case sample_polygon_rectangle_solid_angle_urena:
	case sample_polygon_solid_angle_arvo:
	case sample_polygon_solid_angle:
	case sample_polygon_bilinear_cosine_warp_hart:
	case sample_polygon_biquadratic_cosine_warp_hart:
	default:
		return max_polygonal_light_vertex_count;
	}
}


//! Frees memory and zeros
void destroy_scene_specification(scene_specification_t* scene) {
	free(scene->file_path);
	free(scene->texture_path);
	free(scene->quick_save_path);
	for (uint32_t i = 0; i != scene->polygonal_light_count; ++i)
		destroy_polygonal_light(&scene->polygonal_lights[i]);
	free(scene->polygonal_lights);
	memset(scene, 0, sizeof(*scene));
}


//! Sets render settings to default values
void specify_default_render_settings(render_settings_t* settings) {
	settings->exposure_factor = 8.0f;
	settings->roughness_factor = 1.0f;
	settings->sample_count = 64;
	settings->sampling_strategies = sampling_strategies_diffuse_specular_mis;
	settings->mis_heuristic = mis_heuristic_optimal_clamped;
	settings->mis_visibility_estimate = 0.5f;
	settings->polygon_sampling_technique = sample_polygon_projected_solid_angle;
	settings->error_display = error_display_none;
	settings->error_min_exponent = -7.0f;
	// This setting will be disabled if the device is unable to trace rays
	settings->trace_shadow_rays = VK_TRUE;
	settings->show_polygonal_lights = VK_TRUE;
	settings->noise_type = noise_type_ahmed;
	settings->animate_noise = VK_FALSE;
	settings->v_sync = VK_TRUE;
	settings->show_gui = VK_TRUE;
}


//! Frees objects and zeros
static void destroy_hdr_resolve(const device_t* device);
static void destroy_vrs_analysis(const device_t* device);
void destroy_render_targets(render_targets_t* render_targets, const device_t* device) {
	destroy_hdr_resolve(device);
	destroy_vrs_analysis(device);
	if (dlss_requested()) {
		dlss_release_feature();
	}
	destroy_images(&render_targets->targets_allocation, device);
	memset(render_targets, 0, sizeof(*render_targets));
}

//! The UNORM counterpart of an sRGB format. DLSS works on the encoded (display
//! referred) values, so its inputs and outputs are UNORM and raw copied into
//! the (possibly sRGB) swapchain image.
static VkFormat unorm_counterpart(VkFormat format) {
	if (format == VK_FORMAT_R8G8B8A8_SRGB) {
		return VK_FORMAT_R8G8B8A8_UNORM;
	}
	if (format == VK_FORMAT_B8G8R8A8_SRGB) {
		return VK_FORMAT_B8G8R8A8_UNORM;
	}
	return format;
}

//! Creates render targets and associated objects
int create_render_targets(render_targets_t* targets, const device_t* device, const swapchain_t* swapchain) {
	memset(targets, 0, sizeof(*targets));
	// Render resolution: half the output resolution (rounded up) with DLSS
	g_render_extent = swapchain->extent;
	if (g_dlss) {
		g_render_extent.width = (uint32_t) ceilf(swapchain->extent.width * g_render_scale);
		g_render_extent.height = (uint32_t) ceilf(swapchain->extent.height * g_render_scale);
		if (g_render_extent.width > swapchain->extent.width) {
			g_render_extent.width = swapchain->extent.width;
		}
		if (g_render_extent.height > swapchain->extent.height) {
			g_render_extent.height = swapchain->extent.height;
		}
	}
	VkExtent3D render_extent_3d = {g_render_extent.width, g_render_extent.height, 1};
	VkExtent3D vrs_rate_extent_3d = {1, 1, 1};
	VkExtent3D vrs_color_extent_3d = {1, 1, 1};
	if (g_vrs) {
		VkPhysicalDeviceFragmentShadingRatePropertiesKHR shading_rate_properties = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR,
		};
		VkPhysicalDeviceProperties2 device_properties = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
			.pNext = &shading_rate_properties,
		};
		vkGetPhysicalDeviceProperties2(device->physical_device, &device_properties);
		g_vrs_texel = shading_rate_properties.minFragmentShadingRateAttachmentTexelSize;
		vrs_rate_extent_3d = (VkExtent3D){(g_render_extent.width + g_vrs_texel.width - 1) / g_vrs_texel.width,
			(g_render_extent.height + g_vrs_texel.height - 1) / g_vrs_texel.height, 1};
		vrs_color_extent_3d = (VkExtent3D){swapchain->extent.width, swapchain->extent.height, 1};
		g_vrs_rate_initialized = VK_FALSE;
	}
	VkExtent3D upscaled_extent_3d = g_dlss ? (VkExtent3D){swapchain->extent.width, swapchain->extent.height, 1} : (VkExtent3D){1, 1, 1};
	VkExtent3D dlss_render_extent_3d = g_dlss ? render_extent_3d : (VkExtent3D){1, 1, 1};
	VkFormat color_format = VK_FORMAT_R8G8B8A8_UNORM;
	if (swapchain->format == VK_FORMAT_A2R10G10B10_UNORM_PACK32 || swapchain->format == VK_FORMAT_A2B10G10R10_UNORM_PACK32)
		color_format = VK_FORMAT_A2R10G10B10_UNORM_PACK32;
	image_request_t image_requests[] = {
		{// depth buffer
			.image_info = {
				.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
				.imageType = VK_IMAGE_TYPE_2D,
				.format = VK_FORMAT_D32_SFLOAT,
				.extent = render_extent_3d,
				.mipLevels = 1, .arrayLayers = 1, .samples = 1,
				.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
			},
			.view_info = {
				.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
				.viewType = VK_IMAGE_VIEW_TYPE_2D,
				.subresourceRange = {
					.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT
				}
			}
		},
		{// visibility buffer
			.image_info = {
				.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
				.imageType = VK_IMAGE_TYPE_2D,
				.format = VK_FORMAT_R32_UINT,
				.extent = render_extent_3d,
				.mipLevels = 1, .arrayLayers = 1, .samples = 1,
				.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT
			},
			.view_info = {
				.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
				.viewType = VK_IMAGE_VIEW_TYPE_2D,
				.subresourceRange = {
					.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT
				}
			}
		},
		{// motion vectors (DLSS only; 1x1 otherwise)
			.image_info = {
				.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
				.imageType = VK_IMAGE_TYPE_2D,
				.format = VK_FORMAT_R16G16_SFLOAT,
				.extent = dlss_render_extent_3d,
				.mipLevels = 1, .arrayLayers = 1, .samples = 1,
				.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
			},
			.view_info = {
				.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
				.viewType = VK_IMAGE_VIEW_TYPE_2D,
				.subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT}
			}
		},
		{// low resolution color (DLSS only; 1x1 otherwise)
			.image_info = {
				.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
				.imageType = VK_IMAGE_TYPE_2D,
				.format = g_hdr ? VK_FORMAT_R16G16B16A16_SFLOAT : unorm_counterpart(swapchain->format),
				.extent = dlss_render_extent_3d,
				.mipLevels = 1, .arrayLayers = 1, .samples = 1,
				.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
			},
			.view_info = {
				.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
				.viewType = VK_IMAGE_VIEW_TYPE_2D,
				.subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT}
			}
		},
		{// upscaled output (DLSS only; 1x1 otherwise)
			.image_info = {
				.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
				.imageType = VK_IMAGE_TYPE_2D,
				.format = unorm_counterpart(swapchain->format),
				.extent = upscaled_extent_3d,
				.mipLevels = 1, .arrayLayers = 1, .samples = 1,
				.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
			},
			.view_info = {
				.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
				.viewType = VK_IMAGE_VIEW_TYPE_2D,
				.subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT}
			}
		},
		{// HDR output of DLSS (DLSS only; 1x1 otherwise)
			.image_info = {
				.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
				.imageType = VK_IMAGE_TYPE_2D,
				.format = VK_FORMAT_R16G16B16A16_SFLOAT,
				.extent = upscaled_extent_3d,
				.mipLevels = 1, .arrayLayers = 1, .samples = 1,
				.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
			},
			.view_info = {
				.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
				.viewType = VK_IMAGE_VIEW_TYPE_2D,
				.subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT}
			}
		},
		{// shading rate image (VRS only; 1x1 otherwise)
			.image_info = {
				.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
				.imageType = VK_IMAGE_TYPE_2D,
				.format = VK_FORMAT_R8_UINT,
				.extent = vrs_rate_extent_3d,
				.mipLevels = 1, .arrayLayers = 1, .samples = 1,
				.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
					| (g_vrs ? VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR : 0)
			},
			.view_info = {
				.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
				.viewType = VK_IMAGE_VIEW_TYPE_2D,
				.subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT}
			}
		},
		{// previous frame for the shading rate analysis (VRS only; 1x1 otherwise)
			.image_info = {
				.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
				.imageType = VK_IMAGE_TYPE_2D,
				.format = unorm_counterpart(swapchain->format),
				.extent = vrs_color_extent_3d,
				.mipLevels = 1, .arrayLayers = 1, .samples = 1,
				.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
			},
			.view_info = {
				.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
				.viewType = VK_IMAGE_VIEW_TYPE_2D,
				.subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT}
			}
		},
	};
	targets->target_count = COUNT_OF(image_requests);
	targets->duplicate_count = swapchain->image_count;
	// Duplicate the requests per swapchain image
	image_request_t* all_requests = malloc(sizeof(image_requests) * targets->duplicate_count);
	for (uint32_t i = 0; i != targets->duplicate_count; ++i) {
		memcpy(all_requests + i * targets->target_count, image_requests, sizeof(image_requests));
	}
	if (create_images(&targets->targets_allocation, device, all_requests,
		targets->target_count * targets->duplicate_count, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))
	{
		printf("Failed to create render targets.\n");
		free(all_requests);
		destroy_render_targets(targets, device);
		return 1;
	}
	free(all_requests);
	targets->targets = (void*) targets->targets_allocation.images;
	return 0;
}


//! Frees objects and zeros
void destroy_constant_buffers(constant_buffers_t* constant_buffers, const device_t* device) {
	if (constant_buffers->data)
		vkUnmapMemory(device->device, constant_buffers->buffers.memory);
	destroy_buffers(&constant_buffers->buffers, device);
	memset(constant_buffers, 0, sizeof(*constant_buffers));
}

//! Allocates constant buffers and maps their memory
int create_constant_buffers(constant_buffers_t* constant_buffers, const device_t* device, const swapchain_t* swapchain, const scene_specification_t* scene_specification, const render_settings_t* render_settings) {
	memset(constant_buffers, 0, sizeof(*constant_buffers));
	// Compute the total size for the constant buffer
	size_t size = sizeof(per_frame_constants_t);
	size_t polygonal_light_size = POLYGONAL_LIGHT_FIXED_CONSTANT_BUFFER_SIZE + sizeof(float) * (12 * get_max_polygonal_light_vertex_count(scene_specification) - 8);
	size += scene_specification->polygonal_light_count * polygonal_light_size;
	if (scene_specification->polygonal_light_count == 0) size += polygonal_light_size;
	// Create one constant buffer per swapchain image
	VkBufferCreateInfo constant_buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
	};
	VkBufferCreateInfo* constant_buffer_infos = malloc(sizeof(VkBufferCreateInfo) * swapchain->image_count);
	for (uint32_t i = 0; i != swapchain->image_count; ++i)
		constant_buffer_infos[i] = constant_buffer_info;
	if (create_aligned_buffers(&constant_buffers->buffers, device, constant_buffer_infos, swapchain->image_count, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, device->physical_device_properties.limits.nonCoherentAtomSize)) {
		printf("Failed to create constant buffers.\n");
		free(constant_buffer_infos);
		destroy_constant_buffers(constant_buffers, device);
		return 1;
	}
	free(constant_buffer_infos);
	// Map the complete memory
    if (vkMapMemory(device->device, constant_buffers->buffers.memory, 0, constant_buffers->buffers.size, 0, &constant_buffers->data)) {
		printf("Failed to map constant buffers.\n");
		destroy_constant_buffers(constant_buffers, device);
		return 1;
	}
	return 0;
}


//! Frees objects and zeros
void destroy_light_textures(images_t* light_textures, const device_t* device) {
	destroy_images(light_textures, device);
}

//! Loads the textures for all polygonal light sources (avoiding duplication)
//! and sets texture indices in the polygonal lights accordingly. Pass NULL for
//! light_textures, if you only want to update indices.
int create_and_assign_light_textures(images_t* light_textures, const device_t* device, scene_specification_t* scene_specification) {
	// Create a list of all file paths, using a default for empty or invalid
	// entries and removing duplicates
	char default_path[] = "data/white.vkt";
	const char** unique_paths = malloc(sizeof(char*) * (scene_specification->polygonal_light_count + 1));
	uint32_t unique_count = 0;
	for (uint32_t i = 0; i != scene_specification->polygonal_light_count; ++i) {
		const char* new_path = scene_specification->polygonal_lights[i].texture_file_path;
		if (!new_path || strlen(new_path) == 0)
			new_path = default_path;
		else {
			// Check if the file exists and resort to the default if it does
			// not
			FILE* file = fopen(new_path, "rb");
			if (file)
				fclose(file);
			else {
				printf("The light texture at path %s does not exist. Using a white texture instead.\n", new_path);
				new_path = default_path;
			}
		}
		// Check if the new path is identical to an existing one
		scene_specification->polygonal_lights[i].texture_index = unique_count;
		for (uint32_t j = 0; j != unique_count; ++j)
			if (strcmp(new_path, unique_paths[j]) == 0)
				// Reuse the existing one
				scene_specification->polygonal_lights[i].texture_index = j;
		// Otherwise allocate a new one
		if (scene_specification->polygonal_lights[i].texture_index == unique_count) {
			unique_paths[unique_count] = new_path;
			++unique_count;
		}
	}
	if (!light_textures) {
		free(unique_paths);
		return 0;
	}
	// Empty descriptor arrays cause some trouble
	if (unique_count == 0) {
		unique_count = 1;
		unique_paths[0] = default_path;
	}
	// Try to load the textures
	int result = load_2d_textures(light_textures, device, unique_count, unique_paths, VK_IMAGE_USAGE_SAMPLED_BIT);
	free(unique_paths);
	return result;
}


//! Frees objects and zeros
void destroy_geometry_pass(geometry_pass_t* pass, const device_t* device) {
	destroy_pipeline_with_bindings(&pass->pipeline, device);
	destroy_shader(&pass->vertex_shader, device);
	destroy_shader(&pass->fragment_shader, device);
	memset(pass, 0, sizeof(*pass));
}

//! Creates Vulkan objects for the geometry pass
int create_geometry_pass(geometry_pass_t* pass, const device_t* device, const swapchain_t* swapchain,
	const scene_t* scene, const constant_buffers_t* constant_buffers, const render_targets_t* render_targets, const render_pass_t* render_pass)
{
	memset(pass, 0, sizeof(*pass));
	pipeline_with_bindings_t* pipeline = &pass->pipeline;
	// Create a pipeline layout for the geometry pass
	VkDescriptorSetLayoutBinding layout_binding = {
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	};
	descriptor_set_request_t set_request = {
		.stage_flags = VK_SHADER_STAGE_VERTEX_BIT,
		.min_descriptor_count = 1,
		.binding_count = 1,
		.bindings = &layout_binding,
	};
	if (create_descriptor_sets(pipeline, device, &set_request, swapchain->image_count)) {
		printf("Failed to create a descriptor set for the geometry pass.\n");
		destroy_geometry_pass(pass, device);
		return 1;
	}
	// Write to the descriptor set
	VkDescriptorBufferInfo descriptor_buffer_info = {.offset = 0};
	VkWriteDescriptorSet descriptor_set_write = {
		.dstBinding = 0, .pBufferInfo = &descriptor_buffer_info
	};
	complete_descriptor_set_write(1, &descriptor_set_write, &set_request);
	for (uint32_t i = 0; i != swapchain->image_count; ++i) {
		descriptor_buffer_info.buffer = constant_buffers->buffers.buffers[i].buffer;
		descriptor_buffer_info.range = constant_buffers->buffers.buffers[i].size;
		descriptor_set_write.dstSet = pipeline->descriptor_sets[i];
		vkUpdateDescriptorSets(device->device, 1, &descriptor_set_write, 0, NULL);
	}

	// Compile a vertex and fragment shader
	char* geometry_defines[3] = {NULL, NULL, NULL};
	uint32_t geometry_define_count = 0;
	if (g_dlss) {
		geometry_defines[geometry_define_count++] = copy_string("WRITE_MOTION_VECTORS");
		geometry_defines[geometry_define_count++] = format_uint("VIEWPORT_WIDTH=%u", g_render_extent.width);
		geometry_defines[geometry_define_count++] = format_uint("VIEWPORT_HEIGHT=%u", g_render_extent.height);
	}
	shader_request_t vertex_shader_request = {
		.shader_file_path = "src/shaders/visibility_pass.vert.glsl",
		.include_path = "src/shaders",
		.entry_point = "main",
		.stage = VK_SHADER_STAGE_VERTEX_BIT,
		.define_count = geometry_define_count, .defines = geometry_defines
	};
	shader_request_t fragment_shader_request = {
		.shader_file_path = "src/shaders/visibility_pass.frag.glsl",
		.include_path = "src/shaders",
		.entry_point = "main",
		.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
		.define_count = geometry_define_count, .defines = geometry_defines
	};
	if (compile_glsl_shader_with_second_chance(&pass->vertex_shader, device, &vertex_shader_request)) {
		printf("Failed to compile the vertex shader for the geometry pass.\n");
		destroy_geometry_pass(pass, device);
		return 1;
	}
	if (compile_glsl_shader_with_second_chance(&pass->fragment_shader, device, &fragment_shader_request)) {
		printf("Failed to compile the fragment shader for the geometry pass.\n");
		destroy_geometry_pass(pass, device);
		return 1;
	}
	
	// Define the graphics pipeline state
	VkVertexInputBindingDescription vertex_binding = {.binding = 0, .stride = sizeof(uint32_t) * 2};
	VkVertexInputAttributeDescription vertex_attribute = {.location = 0, .binding = 0, .format = VK_FORMAT_R32G32_UINT, .offset = 0};
	VkPipelineVertexInputStateCreateInfo vertex_input_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = 1,
		.pVertexAttributeDescriptions = &vertex_attribute
	};
	VkPipelineInputAssemblyStateCreateInfo input_assembly_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.primitiveRestartEnable = VK_FALSE,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
	};
	VkPipelineRasterizationStateCreateInfo raster_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};
	VkPipelineColorBlendAttachmentState blend_attachment_state = {
		.alphaBlendOp = VK_BLEND_OP_ADD,
		.colorBlendOp = VK_BLEND_OP_ADD,
		.srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
		.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
		.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
		.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT
	};
	VkPipelineColorBlendAttachmentState blend_attachment_states[2] = {blend_attachment_state, blend_attachment_state};
	VkPipelineColorBlendStateCreateInfo blend_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = g_dlss ? 2 : 1,
		.pAttachments = blend_attachment_states,
		.logicOp = VK_LOGIC_OP_NO_OP,
		.blendConstants = {1.0f, 1.0f, 1.0f, 1.0f}
	};
	VkViewport viewport = {
		.x = 0.0f, .y = 0.0f,
		.width = (float)g_render_extent.width, .height = (float)g_render_extent.height,
		.minDepth = 0.0f, .maxDepth = 1.0f
	};
	VkRect2D scissor = {.extent = g_render_extent};
	VkPipelineViewportStateCreateInfo viewport_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
		.pScissors = &scissor,
		.pViewports = &viewport
	};
	VkPipelineDepthStencilStateCreateInfo depth_stencil_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS
	};
	VkPipelineMultisampleStateCreateInfo multi_sample_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT
	};
	VkPipelineShaderStageCreateInfo shader_stages[2] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = pass->vertex_shader.module,
			.pName = "main"
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = pass->fragment_shader.module,
			.pName = "main"
		}
	};
	VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.layout = pipeline->pipeline_layout,
		.pVertexInputState = &vertex_input_info,
		.pInputAssemblyState = &input_assembly_info,
		.pRasterizationState = &raster_info,
		.pColorBlendState = &blend_info,
		.pTessellationState = NULL,
		.pMultisampleState = &multi_sample_info,
		.pDynamicState = NULL,
		.pViewportState = &viewport_info,
		.pDepthStencilState = &depth_stencil_info,
		.stageCount = 2,
		.pStages = shader_stages,
		.renderPass = render_pass->render_pass,
		.subpass = 0
	};
	if (vkCreateGraphicsPipelines(device->device, NULL, 1, &pipeline_info, NULL, &pass->pipeline.pipeline)) {
		printf("Failed to create a graphics pipeline for the geometry pass.\n");
		destroy_geometry_pass(pass, device);
		return 1;
	}
	return 0;
}


//! Frees objects and zeros
void destroy_shading_pass(shading_pass_t* pass, const device_t* device) {
	destroy_pipeline_with_bindings(&pass->pipeline, device);
	destroy_shader(&pass->vertex_shader, device);
	destroy_shader(&pass->fragment_shader, device);
	if (pass->light_texture_sampler)
		vkDestroySampler(device->device, pass->light_texture_sampler, NULL);
	memset(pass, 0, sizeof(*pass));
}

//! Creates Vulkan objects for the shading pass
int create_shading_pass(shading_pass_t* pass, application_t* app)
{
	memset(pass, 0, sizeof(*pass));
	// Get lots of short-hands
	const device_t* device = &app->device;
	const swapchain_t* swapchain = &app->swapchain;
	const scene_t* scene = &app->scene;
	const constant_buffers_t* constant_buffers = &app->constant_buffers;
	const render_targets_t* render_targets = &app->render_targets;
	const noise_table_t* noise_table = &app->noise_table;
	const ltc_table_t* ltc_table = &app->ltc_table;
	pipeline_with_bindings_t* pipeline = &pass->pipeline;
	// Are we tracing rays?
	pass->use_ray_tracing = app->render_settings.trace_shadow_rays && app->device.ray_tracing_supported;
	// Create a sampler for light textures
	VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
		.anisotropyEnable = VK_FALSE, .maxAnisotropy = 1,
		.minLod = 0.0f, .maxLod = 3.4e38f,
		// This is the way to go for theta-phi parametrizations
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
	};
	if (vkCreateSampler(device->device, &sampler_info, NULL, &pass->light_texture_sampler)) {
		printf("Failed to create a sampler for light textures in the shading pass.\n");
		destroy_shading_pass(pass, device);
		return 1;
	}
	// Create descriptor sets for the shading pass
	uint32_t light_texture_count = app->light_textures.image_count;
	VkDescriptorSetLayoutBinding layout_bindings[] = {
		{ .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER },
		{ .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER },
		{ .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER },
		{ .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER },
		{ .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT },
		{ .binding = 5},
		{ .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE },
		{ .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 2 },
		{ .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = light_texture_count },
		{ .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR },
	};
	get_materials_descriptor_layout(&layout_bindings[5], 5, &scene->materials);
	uint32_t binding_count = COUNT_OF(layout_bindings) - (pass->use_ray_tracing ? 0 : 1);
	descriptor_set_request_t set_request = {
		.stage_flags = VK_SHADER_STAGE_FRAGMENT_BIT,
		.min_descriptor_count = 1,
		.binding_count = binding_count,
		.bindings = layout_bindings,
	};
	if (create_descriptor_sets(pipeline, device, &set_request, app->swapchain.image_count)) {
		printf("Failed to allocate descriptor sets for the shading pass.\n");
		destroy_shading_pass(pass, device);
		return 1;
	}
	// Write to the descriptor sets
	VkDescriptorBufferInfo constant_buffer_info = {.offset = 0};
	VkDescriptorImageInfo visibility_buffer_info = {
		.imageLayout = VK_IMAGE_LAYOUT_GENERAL
	};
	VkDescriptorImageInfo render_target_info = {
		.imageLayout = VK_IMAGE_LAYOUT_GENERAL
	};
	VkDescriptorImageInfo noise_info = {
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		.imageView = noise_table->noise_array.images[0].view
	};
	VkDescriptorImageInfo ltc_table_infos[2] = {
		{
			.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			.imageView = ltc_table->texture_arrays.images[0].view,
			.sampler = ltc_table->sampler
		},
		{
			.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			.imageView = ltc_table->texture_arrays.images[1].view,
			.sampler = ltc_table->sampler
		}
	};
	VkWriteDescriptorSet descriptor_set_writes[COUNT_OF(layout_bindings)] = {
		{ .dstBinding = 0, .pBufferInfo = &constant_buffer_info },
		{ .dstBinding = 4, .pImageInfo = &visibility_buffer_info },
		{ .dstBinding = 6, .pImageInfo = &noise_info },
		{ .dstBinding = 7, .pImageInfo = ltc_table_infos },
		{ .dstBinding = 8 },
		{ .dstBinding = 5 },
	};
	VkDescriptorImageInfo* light_texture_writes = malloc(sizeof(VkDescriptorImageInfo) * light_texture_count);
	for (uint32_t i = 0; i != light_texture_count; ++i) {
		light_texture_writes[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		light_texture_writes[i].imageView = app->light_textures.images[i].view;
		light_texture_writes[i].sampler = pass->light_texture_sampler;
	}
	descriptor_set_writes[4].pImageInfo = light_texture_writes;
	uint32_t material_write_index = 5;
	descriptor_set_writes[material_write_index].pImageInfo = get_materials_descriptor_infos(&descriptor_set_writes[material_write_index].descriptorCount, &scene->materials);
	for (uint32_t i = 0; i != mesh_buffer_count; ++i) {
		VkWriteDescriptorSet write = {
			.dstBinding = i + 1, .pTexelBufferView = &scene->mesh.buffer_views[i]
		};
		descriptor_set_writes[material_write_index + 1 + i] = write;
	}
	VkWriteDescriptorSetAccelerationStructureKHR acceleration_structure_info = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
		.accelerationStructureCount = 1,
		.pAccelerationStructures = &app->scene.acceleration_structure.top_level
	};
	VkWriteDescriptorSet acceleration_structure_write = {
		.dstBinding = 9, .pNext = &acceleration_structure_info
	};
	descriptor_set_writes[material_write_index + 1 + mesh_buffer_count] = acceleration_structure_write;
	complete_descriptor_set_write(binding_count, descriptor_set_writes, &set_request);
	for (uint32_t i = 0; i != swapchain->image_count; ++i) {
		constant_buffer_info.buffer = constant_buffers->buffers.buffers[i].buffer;
		constant_buffer_info.range = constant_buffers->buffers.buffers[i].size;
		visibility_buffer_info.imageView = render_targets->targets[i].visibility_buffer.view;
		for (uint32_t j = 0; j != COUNT_OF(descriptor_set_writes); ++j)
			descriptor_set_writes[j].dstSet = pipeline->descriptor_sets[i];
		vkUpdateDescriptorSets(device->device, binding_count, descriptor_set_writes, 0, NULL);
	}
	free(light_texture_writes);
	free((void*) descriptor_set_writes[material_write_index].pImageInfo);

	// Prepare defines for the shader
	sampling_strategies_t sampling_strategies = app->render_settings.sampling_strategies;
	mis_heuristic_t mis_heuristic = app->render_settings.mis_heuristic;
	sample_polygon_technique_t polygon_technique = app->render_settings.polygon_sampling_technique;
	error_display_t error_display = app->render_settings.error_display;
	VkBool32 output_linear_rgb = (swapchain->format == VK_FORMAT_R8G8B8A8_SRGB || swapchain->format == VK_FORMAT_B8G8R8A8_SRGB) && !g_dlss;
	uint32_t min_polygonal_light_vertex_count = get_min_polygonal_light_vertex_count(&app->scene_specification);
	uint32_t max_polygonal_light_vertex_count = get_max_polygonal_light_vertex_count(&app->scene_specification);
	uint32_t max_polygon_vertex_count = get_max_polygon_vertex_count(&app->scene_specification, &app->render_settings);
	uint32_t error_index = 0;
	VkBool32 error_display_diffuse = VK_FALSE;
	VkBool32 error_display_specular = VK_FALSE;
	switch (error_display) {
	case error_display_diffuse_backward:
		error_display_diffuse = VK_TRUE;  error_index = 0;  break;
	case error_display_specular_backward:
		error_display_specular = VK_TRUE;  error_index = 0;  break;
	case error_display_diffuse_backward_scaled:
		error_display_diffuse = VK_TRUE;  error_index = 1;  break;
	case error_display_specular_backward_scaled:
		error_display_specular = VK_TRUE;  error_index = 1;  break;
	case error_display_diffuse_forward:
		error_display_diffuse = VK_TRUE;  error_index = 2;  break;
	case error_display_specular_forward:
		error_display_specular = VK_TRUE;  error_index = 2;  break;
	default:
		break;
	};
	char* defines[] = {
		format_uint("MATERIAL_COUNT=%u", (uint32_t) scene->materials.material_count),
		format_uint("POLYGONAL_LIGHT_COUNT=%u", app->scene_specification.polygonal_light_count),
		format_uint("POLYGONAL_LIGHT_ARRAY_SIZE=%u", (app->scene_specification.polygonal_light_count > 0) ? app->scene_specification.polygonal_light_count : 1),
		format_uint("POLYGONAL_LIGHT_COUNT_CLAMPED=%u", (app->scene_specification.polygonal_light_count < 33) ? app->scene_specification.polygonal_light_count : 33),
		format_uint("LIGHT_TEXTURE_COUNT=%u", app->light_textures.image_count),
		format_uint("MIN_POLYGON_VERTEX_COUNT_BEFORE_CLIPPING=%u", min_polygonal_light_vertex_count),
		format_uint("MAX_POLYGONAL_LIGHT_VERTEX_COUNT=%u", max_polygonal_light_vertex_count),
		format_uint("MAX_POLYGON_VERTEX_COUNT=%u", max_polygon_vertex_count),
		format_uint("SAMPLE_COUNT=%u", app->render_settings.sample_count),
		format_uint("SAMPLE_COUNT_CLAMPED=%u", (app->render_settings.sample_count < 33) ? app->render_settings.sample_count : 33),
		format_uint("TRACE_SHADOW_RAYS=%u", pass->use_ray_tracing),
		format_uint("SHOW_POLYGONAL_LIGHTS=%u", app->render_settings.show_polygonal_lights),
		format_uint("SAMPLING_STRATEGIES_DIFFUSE_ONLY=%u", sampling_strategies == sampling_strategies_diffuse_only),
		format_uint("SAMPLING_STRATEGIES_DIFFUSE_GGX_MIS=%u", sampling_strategies == sampling_strategies_diffuse_ggx_mis),
		format_uint("SAMPLING_STRATEGIES_DIFFUSE_SPECULAR_SEPARATELY=%u", sampling_strategies == sampling_strategies_diffuse_specular_separately),
		format_uint("SAMPLING_STRATEGIES_DIFFUSE_SPECULAR_MIS=%u", sampling_strategies == sampling_strategies_diffuse_specular_mis),
		format_uint("SAMPLING_STRATEGIES_DIFFUSE_SPECULAR_RANDOM=%u", sampling_strategies == sampling_strategies_diffuse_specular_random),
		format_uint("MIS_HEURISTIC_BALANCE=%u", mis_heuristic == mis_heuristic_balance),
		format_uint("MIS_HEURISTIC_POWER=%u", mis_heuristic == mis_heuristic_power),
		format_uint("MIS_HEURISTIC_WEIGHTED=%u", mis_heuristic == mis_heuristic_weighted),
		format_uint("MIS_HEURISTIC_OPTIMAL_CLAMPED=%u", mis_heuristic == mis_heuristic_optimal_clamped),
		format_uint("MIS_HEURISTIC_OPTIMAL=%u", mis_heuristic == mis_heuristic_optimal),
		format_uint("SAMPLE_POLYGON_BASELINE=%u", polygon_technique == sample_polygon_baseline),
		format_uint("SAMPLE_POLYGON_AREA_TURK=%u", polygon_technique == sample_polygon_area_turk),
		format_uint("SAMPLE_POLYGON_SOLID_ANGLE_ARVO=%u", polygon_technique == sample_polygon_solid_angle_arvo),
		format_uint("SAMPLE_POLYGON_RECTANGLE_SOLID_ANGLE_URENA=%u", polygon_technique == sample_polygon_rectangle_solid_angle_urena),
		format_uint("SAMPLE_POLYGON_SOLID_ANGLE=%u", polygon_technique == sample_polygon_solid_angle),
		format_uint("SAMPLE_POLYGON_CLIPPED_SOLID_ANGLE=%u", polygon_technique == sample_polygon_clipped_solid_angle),
		format_uint("SAMPLE_POLYGON_BILINEAR_COSINE_WARP_HART=%u", polygon_technique == sample_polygon_bilinear_cosine_warp_hart),
		format_uint("SAMPLE_POLYGON_BILINEAR_COSINE_WARP_CLIPPING_HART=%u", polygon_technique == sample_polygon_bilinear_cosine_warp_clipping_hart),
		format_uint("SAMPLE_POLYGON_BIQUADRATIC_COSINE_WARP_HART=%u", polygon_technique == sample_polygon_biquadratic_cosine_warp_hart),
		format_uint("SAMPLE_POLYGON_BIQUADRATIC_COSINE_WARP_CLIPPING_HART=%u", polygon_technique == sample_polygon_biquadratic_cosine_warp_clipping_hart),
		format_uint("SAMPLE_POLYGON_PROJECTED_SOLID_ANGLE_ARVO=%u", polygon_technique == sample_polygon_projected_solid_angle_arvo),
		format_uint("SAMPLE_POLYGON_PROJECTED_SOLID_ANGLE=%u", polygon_technique == sample_polygon_projected_solid_angle || polygon_technique == sample_polygon_projected_solid_angle_biased),
		copy_string((polygon_technique == sample_polygon_projected_solid_angle_biased) ? "USE_BIASED_PROJECTED_SOLID_ANGLE_SAMPLING" : "DONT_USE_BIASED_PROJECTED_SOLID_ANGLE_SAMPLING"),
		format_uint("ERROR_DISPLAY_DIFFUSE=%u", error_display_diffuse),
		format_uint("ERROR_DISPLAY_SPECULAR=%u", error_display_specular),
		format_uint("ERROR_INDEX=%u", error_index),
		format_uint("OUTPUT_LINEAR_RGB=%u", output_linear_rgb),
		format_uint("OUTPUT_HDR=%u", g_hdr ? 1u : 0u),
		format_float("TEXTURE_DERIV_SCALE=%f", (dlss_requested() && !getenv("DLSS_NO_LOD_BIAS")) ? g_render_scale : 1.0f),
	};
	// Compile a fragment shader
	shader_request_t fragment_shader_request = {
		.shader_file_path = "src/shaders/shading_pass.frag.glsl",
		.include_path = "src/shaders",
		.entry_point = "main",
		.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
		.define_count = COUNT_OF(defines),
		.defines = defines
	};
	int compile_result = compile_glsl_shader_with_second_chance(&pass->fragment_shader, device, &fragment_shader_request);
	for (uint32_t i = 0; i != COUNT_OF(defines); ++i)
		free(defines[i]);
	if (compile_result) {
		printf("Failed to compile the fragment shader for the shading pass.\n");
		destroy_shading_pass(pass, device);
		return 1;
	}
	// Compile a vertex shader
	shader_request_t vertex_shader_request = {
		.shader_file_path = "src/shaders/shading_pass.vert.glsl",
		.include_path = "src/shaders",
		.entry_point = "main",
		.stage = VK_SHADER_STAGE_VERTEX_BIT
	};
	if (compile_glsl_shader_with_second_chance(&pass->vertex_shader, device, &vertex_shader_request)) {
		printf("Failed to compile the vertex shader for the shading pass.\n");
		destroy_shading_pass(pass, device);
		return 1;
	}

	// Define the graphics pipeline state
	VkVertexInputBindingDescription vertex_binding = { .binding = 0, .stride = sizeof(int8_t) * 2 };
	VkVertexInputAttributeDescription vertex_attribute = { .location = 0, .binding = 0, .format = VK_FORMAT_R8G8_SINT };
	VkPipelineVertexInputStateCreateInfo vertex_input_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = 1, .pVertexAttributeDescriptions = &vertex_attribute,
	};
	VkPipelineInputAssemblyStateCreateInfo input_assembly_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.primitiveRestartEnable = VK_FALSE,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
	};
	VkPipelineRasterizationStateCreateInfo raster_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.lineWidth = 1.0f,
	};
	VkPipelineColorBlendAttachmentState blend_attachment_state = {
		.blendEnable = VK_FALSE,
		.alphaBlendOp = VK_BLEND_OP_ADD,
		.colorBlendOp = VK_BLEND_OP_ADD,
		.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
		.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
		.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
		.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT
	};
	VkPipelineColorBlendStateCreateInfo blend_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1, .pAttachments = &blend_attachment_state,
		.logicOp = VK_LOGIC_OP_NO_OP,
		.blendConstants = {1.0f, 1.0f, 1.0f, 1.0f}
	};
	VkViewport viewport = {
		.x = 0.0f, .y = 0.0f,
		.width = (float) g_render_extent.width, .height = (float) g_render_extent.height,
		.minDepth = 0.0f, .maxDepth = 1.0f
	};
	VkRect2D scissor = {.extent = g_render_extent};
	VkPipelineViewportStateCreateInfo viewport_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1, .pViewports = &viewport,
		.scissorCount = 1, .pScissors = &scissor,
	};
	VkPipelineDepthStencilStateCreateInfo depth_stencil_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_FALSE, .depthWriteEnable = VK_FALSE
	};
	VkPipelineMultisampleStateCreateInfo multi_sample_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT
	};
	VkPipelineShaderStageCreateInfo shader_stages[2] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = pass->vertex_shader.module,
			.pName = "main"
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = pass->fragment_shader.module,
			.pName = "main"
		}
	};
	// With a shading rate attachment the rate comes from the attachment only
	VkPipelineFragmentShadingRateStateCreateInfoKHR shading_rate_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR,
		.fragmentSize = {1, 1},
		.combinerOps = {VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR},
	};
	VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.pNext = g_vrs ? &shading_rate_state : NULL,
		.layout = pipeline->pipeline_layout,
		.pVertexInputState = &vertex_input_info,
		.pInputAssemblyState = &input_assembly_info,
		.pRasterizationState = &raster_info,
		.pColorBlendState = &blend_info,
		.pTessellationState = NULL,
		.pMultisampleState = &multi_sample_info,
		.pDynamicState = NULL,
		.pViewportState = &viewport_info,
		.pDepthStencilState = &depth_stencil_info,
		.stageCount = 2, .pStages = shader_stages,
		.renderPass = app->render_pass.render_pass,
		.subpass = 1
	};
	if (vkCreateGraphicsPipelines(device->device, NULL, 1, &pipeline_info, NULL, &pipeline->pipeline)) {
		printf("Failed to create a graphics pipeline for the shading pass.\n");
		destroy_shading_pass(pass, device);
		return 1;
	}
	return 0;
}


//! Frees objects and zeros
void destroy_interface_pass(interface_pass_t* pass, const device_t* device) {
	for (uint32_t i = 0; i != pass->frame_count; ++i)
		if (pass->frames) free(pass->frames[i].draws);
	free(pass->frames);
	destroy_buffers(&pass->geometry_allocation, device);
	destroy_images(&pass->texture, device);
	destroy_pipeline_with_bindings(&pass->pipeline, device);
	destroy_shader(&pass->vertex_shader, device);
	destroy_shader(&pass->fragment_shader, device);
	if (pass->sampler) vkDestroySampler(device->device, pass->sampler, NULL);
	memset(pass, 0, sizeof(*pass));
}

//! Creates the pass for rendering a user interface
int create_interface_pass(interface_pass_t* pass, const device_t* device, imgui_handle_t imgui, const swapchain_t* swapchain, const render_targets_t* render_targets, const render_pass_t* render_pass) {
	memset(pass, 0, sizeof(*pass));
	// Create geometry buffers and map memory
	uint32_t imgui_quad_count = 0xFFFF;
	VkBufferCreateInfo geometry_infos[] = {
		{ // 0 - Imgui vertices
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = sizeof(imgui_vertex_t) * 4 * imgui_quad_count,
			.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
		},
		{ // 1 - Imgui indices
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = sizeof(uint16_t) * 6 * imgui_quad_count,
			.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT
		}
	};
	pass->frame_count = swapchain->image_count;
	uint32_t geometry_count = COUNT_OF(geometry_infos) * pass->frame_count;
	VkBufferCreateInfo* duplicate_geometry_infos = malloc(sizeof(VkBufferCreateInfo) * geometry_count);
	for (uint32_t i = 0; i != geometry_count; ++i)
		duplicate_geometry_infos[i] = geometry_infos[i % COUNT_OF(geometry_infos)];
	if (create_aligned_buffers(&pass->geometry_allocation, device, duplicate_geometry_infos, geometry_count, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, device->physical_device_properties.limits.nonCoherentAtomSize)) {
		printf("Failed to create geometry buffers for the interface pass.\n");
		destroy_interface_pass(pass, device);
		free(duplicate_geometry_infos);
		return 1;
	}
	free(duplicate_geometry_infos);
	pass->geometries = (void*) pass->geometry_allocation.buffers;
	if (vkMapMemory(device->device, pass->geometry_allocation.memory, 0, pass->geometry_allocation.size, 0, &pass->geometry_data)) {
		printf("Failed to map geometry buffers for the interface pass.\n");
		destroy_interface_pass(pass, device);
		return 1;
	}
	// Prepare the object used to query drawing commands
	pass->frames = malloc(sizeof(imgui_frame_t) * pass->frame_count);
	memset(pass->frames, 0, sizeof(imgui_frame_t) * pass->frame_count);
	for (uint32_t i = 0; i != pass->frame_count; ++i) {
		pass->frames[i].draws_size = 1000;
		pass->frames[i].draws = malloc(sizeof(imgui_draw_t) * pass->frames[i].draws_size);
		pass->frames[i].vertices = (imgui_vertex_t*) (((uint8_t*) pass->geometry_data) + pass->geometries[i].vertices.offset);
		pass->frames[i].indices = (uint16_t*) (((uint8_t*) pass->geometry_data) + pass->geometries[i].indices.offset);
		pass->frames[i].vertices_size = 4 * imgui_quad_count;
		pass->frames[i].indices_size = 6 * imgui_quad_count;
	}

	// Compile vertex and fragment shaders for imgui
	VkBool32 output_linear_rgb = swapchain->format == VK_FORMAT_R8G8B8A8_SRGB || swapchain->format == VK_FORMAT_B8G8R8A8_SRGB;
	char* fragment_defines[2] = {
		"OUTPUT_LINEAR_RGB=0",
		"OUTPUT_LINEAR_RGB=1"
	};
	char* gui_defines[] = {
		copy_string(fragment_defines[output_linear_rgb ? 1 : 0]),
		format_uint("VIEWPORT_WIDTH=%u", swapchain->extent.width),
		format_uint("VIEWPORT_HEIGHT=%u", swapchain->extent.height),
	};
	shader_request_t gui_vertex_request = {
		.shader_file_path = "src/shaders/imgui.vert.glsl",
		.include_path = "src/shaders",
		.entry_point = "main",
		.stage = VK_SHADER_STAGE_VERTEX_BIT,
		.define_count = COUNT_OF(gui_defines), .defines = gui_defines
	};
	shader_request_t gui_fragment_request = {
		.shader_file_path = "src/shaders/imgui.frag.glsl",
		.include_path = "src/shaders",
		.entry_point = "main",
		.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
		.define_count = COUNT_OF(gui_defines), .defines = gui_defines
	};
	if (compile_glsl_shader_with_second_chance(&pass->vertex_shader, device, &gui_vertex_request)
		|| compile_glsl_shader_with_second_chance(&pass->fragment_shader, device, &gui_fragment_request))
	{
		printf("Failed to compile shaders for the GUI rendering.\n");
		destroy_interface_pass(pass, device);
		for (uint32_t i = 0; i != COUNT_OF(gui_defines); ++i)
			free(gui_defines[i]);
		return 1;
	}
	for (uint32_t i = 0; i != COUNT_OF(gui_defines); ++i)
		free(gui_defines[i]);
	// Create a sampler for the font texture of imgui
	VkSamplerCreateInfo gui_sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
	};
	if (vkCreateSampler(device->device, &gui_sampler_info, NULL, &pass->sampler)) {
		printf("Failed to create a sampler for rendering the GUI.\n");
		destroy_interface_pass(pass, device);
		return 1;
	}

	// Create the image with fonts for imgui
	VkExtent2D gui_texture_extent;
	get_imgui_image(NULL, &gui_texture_extent.width, &gui_texture_extent.height, imgui);
	VkBufferCreateInfo gui_staging_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = sizeof(uint8_t) * gui_texture_extent.width * gui_texture_extent.height,
		.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT
	};
	buffers_t gui_staging_buffer;
	uint8_t* gui_staging_data;
	if (create_buffers(&gui_staging_buffer, device, &gui_staging_info, 1, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
		|| vkMapMemory(device->device, gui_staging_buffer.memory, 0, gui_staging_buffer.size, 0, (void**) &gui_staging_data))
	{
		printf("Failed to create and map a staging buffer for the the GUI.\n");
		destroy_buffers(&gui_staging_buffer, device);
		destroy_interface_pass(pass, device);
		return 1;
	}
	get_imgui_image(gui_staging_data, NULL, NULL, imgui);
	vkUnmapMemory(device->device, gui_staging_buffer.memory);
	image_request_t gui_texture_request = {
		.image_info = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
			.imageType = VK_IMAGE_TYPE_2D,
			.format = VK_FORMAT_R8_UNORM,
			.extent = {gui_texture_extent.width, gui_texture_extent.height, 1},
			.mipLevels = 1, .arrayLayers = 1,
			.samples = VK_SAMPLE_COUNT_1_BIT,
			.tiling = VK_IMAGE_TILING_OPTIMAL,
			.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
		},
		.view_info = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
			.viewType = VK_IMAGE_VIEW_TYPE_2D,
			.subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT}
		}
	};
	VkBufferImageCopy gui_texture_region = {
		.imageExtent = gui_texture_request.image_info.extent,
		.imageSubresource = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.layerCount = 1
		}
	};
	if (create_images(&pass->texture, device, &gui_texture_request, 1, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
		|| copy_buffers_to_images(device, 1, &gui_staging_buffer.buffers[0].buffer, &pass->texture.images[0].image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, &gui_texture_region))
	{
		printf("Failed to create and fill the GUI texture.\n");
		destroy_buffers(&gui_staging_buffer, device);
		destroy_interface_pass(pass, device);
		return 1;
	}
	destroy_buffers(&gui_staging_buffer, device);

	// Create the pipeline with descriptor set for GUI rendering
	pipeline_with_bindings_t* pipeline = &pass->pipeline;
	// Begin by allocating descriptor sets
	VkDescriptorSetLayoutBinding sampler_binding = {
		.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
	};
	descriptor_set_request_t set_request = {
		.stage_flags = VK_SHADER_STAGE_FRAGMENT_BIT,
		.min_descriptor_count = 1,
		.binding_count = 1,
		.bindings = &sampler_binding,
	};
	if (create_descriptor_sets(pipeline, device, &set_request, swapchain->image_count)) {
		printf("Failed to allocate descriptor sets for the interface pass.\n");
		destroy_interface_pass(pass, device);
		return 1;
	}
	// Write to the descriptor set
	VkDescriptorImageInfo gui_descriptor_image_info = {
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		.imageView = pass->texture.images[0].view,
		.sampler = pass->sampler
	};
	VkWriteDescriptorSet descriptor_set_write = { .pImageInfo = &gui_descriptor_image_info  };
	complete_descriptor_set_write(1, &descriptor_set_write, &set_request);
	for (uint32_t j = 0; j != swapchain->image_count; ++j) {
		descriptor_set_write.dstSet = pipeline->descriptor_sets[j];
		vkUpdateDescriptorSets(device->device, 1, &descriptor_set_write, 0, NULL);
	}
	// Define the graphics pipeline state
	VkVertexInputBindingDescription gui_vertex_bindings[] = {
		{.binding = 0, .stride = sizeof(imgui_vertex_t)}
	};
	VkVertexInputAttributeDescription gui_vertex_attributes[] = {
		{.location = 0, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT, .offset = 0},
		{.location = 1, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT, .offset = sizeof(float) * 2},
		{.location = 2, .binding = 0, .format = VK_FORMAT_R8G8B8A8_UNORM, .offset = sizeof(float) * 4},
	};
	VkPipelineVertexInputStateCreateInfo vertex_input_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = COUNT_OF(gui_vertex_bindings), .pVertexBindingDescriptions = gui_vertex_bindings,
		.vertexAttributeDescriptionCount = COUNT_OF(gui_vertex_attributes),	.pVertexAttributeDescriptions = gui_vertex_attributes,
	};
	VkPipelineInputAssemblyStateCreateInfo input_assembly_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.primitiveRestartEnable = VK_FALSE,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
	};
	VkPipelineRasterizationStateCreateInfo raster_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.lineWidth = 1.0f,
	};
	VkPipelineColorBlendAttachmentState blend_attachment_state = {
		.blendEnable = VK_TRUE,
		.alphaBlendOp = VK_BLEND_OP_ADD,
		.colorBlendOp = VK_BLEND_OP_ADD,
		.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
		.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
		.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
		.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT
	};
	VkPipelineColorBlendStateCreateInfo blend_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1, .pAttachments = &blend_attachment_state,
		.logicOp = VK_LOGIC_OP_NO_OP,
		.blendConstants = {1.0f, 1.0f, 1.0f, 1.0f}
	};
	VkViewport viewport = {
		.x = 0.0f, .y = 0.0f,
		.width = (float) swapchain->extent.width, .height = (float) swapchain->extent.height,
		.minDepth = 0.0f, .maxDepth = 1.0f
	};
	VkRect2D scissor = {.extent = swapchain->extent};
	VkPipelineViewportStateCreateInfo viewport_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1, .pViewports = &viewport,
		.scissorCount = 1, .pScissors = &scissor,
	};
	VkPipelineDepthStencilStateCreateInfo depth_stencil_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_FALSE, .depthWriteEnable = VK_FALSE
	};
	VkPipelineMultisampleStateCreateInfo multi_sample_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT
	};
	VkPipelineShaderStageCreateInfo shader_stages[2] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = pass->vertex_shader.module,
			.pName = "main"
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = pass->fragment_shader.module,
			.pName = "main"
		}
	};
	VkDynamicState dynamic_scissor_state = VK_DYNAMIC_STATE_SCISSOR;
	VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 1, .pDynamicStates = &dynamic_scissor_state
	};
	VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.layout = pipeline->pipeline_layout,
		.pVertexInputState = &vertex_input_info,
		.pInputAssemblyState = &input_assembly_info,
		.pRasterizationState = &raster_info,
		.pColorBlendState = &blend_info,
		.pTessellationState = NULL,
		.pMultisampleState = &multi_sample_info,
		.pDynamicState = NULL,
		.pViewportState = &viewport_info,
		.pDepthStencilState = &depth_stencil_info,
		.pDynamicState = &dynamic_state,
		.stageCount = 2, .pStages = shader_stages,
		.renderPass = render_pass->render_pass,
		.subpass = 2,
	};
	if (vkCreateGraphicsPipelines(device->device, NULL, 1, &pipeline_info, NULL, &pipeline->pipeline)) {
		printf("Failed to create a graphics pipeline for the transfer pass.\n");
		destroy_interface_pass(pass, device);
		return 1;
	}
	return 0;
}


//! Frees objects and zeros
void destroy_render_pass(render_pass_t* pass, const device_t* device) {
	for (uint32_t i = 0; i != pass->framebuffer_count; ++i)
		if (pass->framebuffers[i])
			vkDestroyFramebuffer(device->device, pass->framebuffers[i], NULL);
	free(pass->framebuffers);
	if (pass->render_pass) vkDestroyRenderPass(device->device, pass->render_pass, NULL);
	memset(pass, 0, sizeof(*pass));
}


//! Creates the render pass that renders a complete frame

//! Variant of create_render_pass() for content-adaptive variable rate shading. The shading subpass additionally reads a
//! shading rate attachment, which needs the extensible render pass creation (version 2)
static int create_render_pass_vrs(render_pass_t* pass, const device_t* device, const swapchain_t* swapchain, const render_targets_t* render_targets) {
	VkAttachmentDescription2 attachments[] = {
		{ // 0 - Depth buffer
			.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
			.format = render_targets->targets[0].depth_buffer.image_info.format,
			.samples = VK_SAMPLE_COUNT_1_BIT,
			.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
		},
		{ // 1 - Visibility buffer
			.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
			.format = render_targets->targets[0].visibility_buffer.image_info.format,
			.samples = VK_SAMPLE_COUNT_1_BIT,
			.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
			.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_GENERAL
		},
		{ // 2 - Swapchain image
			.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
			.format = swapchain->format,
			.samples = VK_SAMPLE_COUNT_1_BIT,
			.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
			.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
		},
		{ // 3 - Shading rate image
			.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
			.format = VK_FORMAT_R8_UINT,
			.samples = VK_SAMPLE_COUNT_1_BIT,
			.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.initialLayout = VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
			.finalLayout = VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR
		},
	};
	VkAttachmentReference2 depth_reference = {.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, .attachment = 0,
		.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT};
	VkAttachmentReference2 visibility_output_reference = {.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, .attachment = 1,
		.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT};
	VkAttachmentReference2 visibility_input_reference = {.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, .attachment = 1,
		.layout = VK_IMAGE_LAYOUT_GENERAL, .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT};
	VkAttachmentReference2 swapchain_output_reference = {.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, .attachment = 2,
		.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT};
	VkAttachmentReference2 shading_rate_reference = {.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, .attachment = 3,
		.layout = VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR, .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT};
	VkFragmentShadingRateAttachmentInfoKHR shading_rate_info = {
		.sType = VK_STRUCTURE_TYPE_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR,
		.pFragmentShadingRateAttachment = &shading_rate_reference,
		.shadingRateAttachmentTexelSize = g_vrs_texel,
	};
	VkSubpassDescription2 subpasses[] = {
		{ // 0 - visibility pass
			.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2,
			.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
			.pDepthStencilAttachment = &depth_reference,
			.colorAttachmentCount = 1, .pColorAttachments = &visibility_output_reference,
		},
		{ // 1 - shading pass
			.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2,
			.pNext = &shading_rate_info,
			.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
			.inputAttachmentCount = 1, .pInputAttachments = &visibility_input_reference,
			.colorAttachmentCount = 1, .pColorAttachments = &swapchain_output_reference,
		},
		{ // 2 - interface pass
			.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2,
			.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
			.colorAttachmentCount = 1, .pColorAttachments = &swapchain_output_reference,
		},
	};
	VkSubpassDependency2 dependencies[] = {
		{
			.sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2,
			.srcSubpass = VK_SUBPASS_EXTERNAL, .dstSubpass = 1,
			.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
			.srcAccessMask = 0, .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
		},
		{
			.sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2,
			.srcSubpass = 0, .dstSubpass = 1,
			.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
			.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, .dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
		},
		{
			.sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2,
			.srcSubpass = 1, .dstSubpass = 2,
			.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
			.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
		},
	};
	VkRenderPassCreateInfo2 renderpass_info = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2,
		.attachmentCount = COUNT_OF(attachments), .pAttachments = attachments,
		.subpassCount = COUNT_OF(subpasses), .pSubpasses = subpasses,
		.dependencyCount = COUNT_OF(dependencies), .pDependencies = dependencies
	};
	if (vkCreateRenderPass2(device->device, &renderpass_info, NULL, &pass->render_pass)) {
		printf("Failed to create a render pass with a shading rate attachment.\n");
		destroy_render_pass(pass, device);
		return 1;
	}
	VkImageView framebuffer_attachments[4];
	VkFramebufferCreateInfo framebuffer_info = {
		.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
		.renderPass = pass->render_pass,
		.attachmentCount = COUNT_OF(framebuffer_attachments), .pAttachments = framebuffer_attachments,
		.width = g_render_extent.width, .height = g_render_extent.height, .layers = 1
	};
	pass->framebuffer_count = swapchain->image_count;
	pass->framebuffers = malloc(sizeof(VkFramebuffer) * pass->framebuffer_count);
	memset(pass->framebuffers, 0, sizeof(VkFramebuffer) * pass->framebuffer_count);
	for (uint32_t i = 0; i != pass->framebuffer_count; ++i) {
		framebuffer_attachments[0] = render_targets->targets[i].depth_buffer.view;
		framebuffer_attachments[1] = render_targets->targets[i].visibility_buffer.view;
		framebuffer_attachments[2] = swapchain->image_views[i];
		// One shading rate image serves all frames
		framebuffer_attachments[3] = render_targets->targets[0].vrs_rate.view;
		if (vkCreateFramebuffer(device->device, &framebuffer_info, NULL, &pass->framebuffers[i])) {
			printf("Failed to create a framebuffer for the main render pass.\n");
			destroy_render_pass(pass, device);
			return 1;
		}
	}
	return 0;
}

int create_render_pass(render_pass_t* pass, const device_t* device, const swapchain_t* swapchain, const render_targets_t* render_targets) {
	memset(pass, 0, sizeof(*pass));
	if (g_vrs) {
		return create_render_pass_vrs(pass, device, swapchain, render_targets);
	}
	// Create the render pass
	VkAttachmentDescription attachments[] = {
		{ // 0 - Depth buffer
			.format = render_targets->targets[0].depth_buffer.image_info.format,
			.samples = VK_SAMPLE_COUNT_1_BIT,
			.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
			.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
			.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
		},
		{ // 1 - Visibility buffer
			.format = render_targets->targets[0].visibility_buffer.image_info.format,
			.samples = VK_SAMPLE_COUNT_1_BIT,
			.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
			.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
			.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
			.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.finalLayout = VK_IMAGE_LAYOUT_GENERAL
		},
		{ // 2 - Swapchain image (or low resolution color for DLSS)
			.format = g_dlss ? (g_hdr ? VK_FORMAT_R16G16B16A16_SFLOAT : unorm_counterpart(swapchain->format)) : swapchain->format,
			.samples = VK_SAMPLE_COUNT_1_BIT,
			.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
			.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
			.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
			.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.finalLayout = g_dlss ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
		},
		{ // 3 - Motion vectors (DLSS only)
			.format = VK_FORMAT_R16G16_SFLOAT,
			.samples = VK_SAMPLE_COUNT_1_BIT,
			.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
			.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
			.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
			.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.finalLayout = VK_IMAGE_LAYOUT_GENERAL
		},
	};
	VkAttachmentReference depth_reference = {.attachment = 0, .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
	VkAttachmentReference visibility_output_reference = {.attachment = 1, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
	VkAttachmentReference visibility_input_reference = {.attachment = 1, .layout = VK_IMAGE_LAYOUT_GENERAL};
	VkAttachmentReference swapchain_output_reference = {.attachment = 2, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
	VkAttachmentReference visibility_pass_outputs[2] = {visibility_output_reference, {.attachment = 3, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
	VkSubpassDescription subpasses[] = {
		{ // 0 - visibility pass
			.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
			.pDepthStencilAttachment = &depth_reference,
			.colorAttachmentCount = g_dlss ? 2 : 1, .pColorAttachments = visibility_pass_outputs,
		},
		{ // 1 - shading pass
			.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
			.inputAttachmentCount = 1, .pInputAttachments = &visibility_input_reference,
			.colorAttachmentCount = 1, .pColorAttachments = &swapchain_output_reference,
		},
		{ // 2 - interface pass
			.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
			.inputAttachmentCount = 0,
			.colorAttachmentCount = 1, .pColorAttachments = &swapchain_output_reference,
		},
	};
	VkSubpassDependency dependencies[] = {
		{ // Swapchain image has been acquired
			.srcSubpass = VK_SUBPASS_EXTERNAL,
			.dstSubpass = 1,
			.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
			.srcAccessMask = 0,
			.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
		},
		{ // Visibility buffer has been drawn
			.srcSubpass = 0,
			.dstSubpass = 1,
			.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
			.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
			.dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
		},
		{ // The shading pass has finished drawing
			.srcSubpass = 1,
			.dstSubpass = 2,
			.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
			.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
			.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
		},
	};
	VkRenderPassCreateInfo renderpass_info = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
		.attachmentCount = g_dlss ? COUNT_OF(attachments) : COUNT_OF(attachments) - 1, .pAttachments = attachments,
		.subpassCount = COUNT_OF(subpasses), .pSubpasses = subpasses,
		.dependencyCount = COUNT_OF(dependencies), .pDependencies = dependencies
	};
	if (vkCreateRenderPass(device->device, &renderpass_info, NULL, &pass->render_pass)) {
		printf("Failed to create a render pass for the geometry pass.\n");
		destroy_render_pass(pass, device);
		return 1;
	}

	// Create one framebuffer per swapchain image
	VkImageView framebuffer_attachments[4];
	VkFramebufferCreateInfo framebuffer_info = {
		.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
		.renderPass = pass->render_pass,
		.attachmentCount = g_dlss ? COUNT_OF(framebuffer_attachments) : COUNT_OF(framebuffer_attachments) - 1,
		.pAttachments = framebuffer_attachments,
		.width = g_render_extent.width,
		.height = g_render_extent.height,
		.layers = 1
	};
	pass->framebuffer_count = swapchain->image_count;
	pass->framebuffers = malloc(sizeof(VkFramebuffer) * pass->framebuffer_count);
	memset(pass->framebuffers, 0, sizeof(VkFramebuffer) * pass->framebuffer_count);
	for (uint32_t i = 0; i != pass->framebuffer_count; ++i) {
		framebuffer_attachments[0] = render_targets->targets[i].depth_buffer.view;
		framebuffer_attachments[1] = render_targets->targets[i].visibility_buffer.view;
		framebuffer_attachments[2] = g_dlss ? render_targets->targets[i].low_res_color.view : swapchain->image_views[i];
		framebuffer_attachments[3] = render_targets->targets[i].motion_vectors.view;
		if (vkCreateFramebuffer(device->device, &framebuffer_info, NULL, &pass->framebuffers[i])) {
			printf("Failed to create a framebuffer for the main render pass.\n");
			destroy_render_pass(pass, device);
			return 1;
		}
	}
	return 0;
}


/*! Adds commands for rendering the imgui user interface to the given command
	buffer, which is currently being recorded.
	\return 0 on success.*/
int render_gui(VkCommandBuffer cmd, application_t* app, uint32_t swapchain_index) {
	interface_pass_t* pass = &app->interface_pass;
	if (get_imgui_frame(&pass->frames[swapchain_index], app->imgui))
		return 1;
	VkMappedMemoryRange gui_ranges[] = {
		{
			.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
			.memory = pass->geometry_allocation.memory,
			.offset = pass->geometries[swapchain_index].buffers[0].offset,
			.size = get_mapped_memory_range_size(&app->device, &pass->geometry_allocation, 2 * swapchain_index + 0),
		},
		{
			.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
			.memory = pass->geometry_allocation.memory,
			.offset = pass->geometries[swapchain_index].buffers[1].offset,
			.size = get_mapped_memory_range_size(&app->device, &pass->geometry_allocation, 2 * swapchain_index + 1),
		},
	};
	vkFlushMappedMemoryRanges(app->device.device, COUNT_OF(gui_ranges), gui_ranges);
	// Record all draw calls
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pass->pipeline.pipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, 
		app->interface_pass.pipeline.pipeline_layout, 0, 1, &pass->pipeline.descriptor_sets[swapchain_index], 0, NULL);
	vkCmdBindIndexBuffer(cmd, pass->geometries[swapchain_index].indices.buffer, 0, VK_INDEX_TYPE_UINT16);
	const VkDeviceSize offsets[1] = {0};
	vkCmdBindVertexBuffers(cmd, 0, 1, &pass->geometries[swapchain_index].vertices.buffer, offsets);
	for (uint32_t i = 0; i != pass->frames[swapchain_index].draw_count; ++i) {
		const imgui_draw_t* draw = &pass->frames[swapchain_index].draws[i];
		VkRect2D scissor = {
			.offset = {draw->scissor_x, draw->scissor_y},
			.extent = {draw->scissor_width, draw->scissor_height}
		};
		vkCmdSetScissor(cmd, 0, 1, &scissor);
		vkCmdDrawIndexed(cmd, (uint32_t) draw->triangle_count, 1, (uint32_t) draw->index_offset, 0, 0);
	}
	return 0;
}



//! GPU timing (GPU_TIMING=1): timestamps at the start and end of each frame's command buffer
static VkQueryPool g_timestamp_pool = VK_NULL_HANDLE;
static uint32_t g_timestamp_pool_size = 0;
static VkBool32 g_timestamp_valid[16];
static double g_gpu_ms[65536];
static uint32_t g_gpu_ms_count = 0;
static uint32_t g_gpu_frame_of_ms[65536];
static uint32_t g_timestamp_frame[16];
static uint32_t g_record_counter = 0;
static double g_timestamp_period_ns = 1.0;

static VkBool32 gpu_timing_enabled(void) {
	static int enabled = -1;
	if (enabled < 0) {
		const char* gpu_timing_env = getenv("GPU_TIMING");
		enabled = gpu_timing_env && atoi(gpu_timing_env) != 0;
	}
	return enabled ? VK_TRUE : VK_FALSE;
}

//! Reads the timestamps previously written for the given swapchain image
static void collect_gpu_timing(const device_t* device, uint32_t swapchain_index) {
	if (!g_timestamp_pool || swapchain_index >= 16 || !g_timestamp_valid[swapchain_index]) {
		return;
	}
	uint64_t timestamps[2];
	if (vkGetQueryPoolResults(device->device, g_timestamp_pool, 2 * swapchain_index, 2, sizeof(timestamps), timestamps, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS
		&& g_gpu_ms_count < COUNT_OF(g_gpu_ms))
	{
		g_gpu_frame_of_ms[g_gpu_ms_count] = g_timestamp_frame[swapchain_index];
		g_gpu_ms[g_gpu_ms_count++] = (double) (timestamps[1] - timestamps[0]) * g_timestamp_period_ns * 1.0e-6;
	}
	g_timestamp_valid[swapchain_index] = VK_FALSE;
}

static int compare_doubles(const void* a, const void* b) {
	double first = *(const double*) a;
	double second = *(const double*) b;
	return (first > second) - (first < second);
}

//! Prints the median GPU frame time over all recorded frames, ignoring the first few
static void print_gpu_timing(void) {
	if (!gpu_timing_enabled() || g_gpu_ms_count < 8) {
		return;
	}
	// Optional per-frame log (frame index, GPU ms) before sorting
	if (getenv("GPU_TIMING_LOG")) {
		FILE* log_file = fopen(getenv("GPU_TIMING_LOG"), "w");
		if (log_file) {
			fprintf(log_file, "frame,gpu_ms\n");
			for (uint32_t i = 0; i != g_gpu_ms_count; ++i) {
				fprintf(log_file, "%u,%.5f\n", g_gpu_frame_of_ms[i], g_gpu_ms[i]);
			}
			fclose(log_file);
		}
	}
	uint32_t skip = 5;
	double* first_timing = g_gpu_ms + skip;
	uint32_t timing_count = g_gpu_ms_count - skip;
	qsort(first_timing, timing_count, sizeof(double), compare_doubles);
	printf("GPU_MS %.4f\n", first_timing[timing_count / 2]);
}


//! Compute pass that converts the linear HDR DLSS output to display values (clamp + sRGB encoding)
static pipeline_with_bindings_t g_hdr_resolve = {0};
static shader_t g_hdr_resolve_shader = {0};
static VkBool32 g_hdr_resolve_ready = VK_FALSE;

static void destroy_hdr_resolve(const device_t* device) {
	if (!g_hdr_resolve_ready) {
		return;
	}
	destroy_pipeline_with_bindings(&g_hdr_resolve, device);
	destroy_shader(&g_hdr_resolve_shader, device);
	g_hdr_resolve_ready = VK_FALSE;
}

static int create_hdr_resolve(const device_t* device, const render_targets_t* render_targets) {
	if (g_hdr_resolve_ready) {
		return 0;
	}
	VkDescriptorSetLayoutBinding bindings[2] = {
		{.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
		{.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
	};
	descriptor_set_request_t request = {
		.stage_flags = VK_SHADER_STAGE_COMPUTE_BIT, .min_descriptor_count = 1,
		.binding_count = 2, .bindings = bindings,
	};
	if (create_descriptor_sets(&g_hdr_resolve, device, &request, render_targets->duplicate_count)) {
		return 1;
	}
	shader_request_t shader_request = {
		.shader_file_path = "src/shaders/hdr_to_display.comp.glsl",
		.include_path = "src/shaders", .entry_point = "main", .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	};
	if (compile_glsl_shader_with_second_chance(&g_hdr_resolve_shader, device, &shader_request)) {
		return 1;
	}
	VkComputePipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = g_hdr_resolve_shader.module, .pName = "main",
		},
		.layout = g_hdr_resolve.pipeline_layout,
	};
	if (vkCreateComputePipelines(device->device, NULL, 1, &pipeline_info, NULL, &g_hdr_resolve.pipeline)) {
		return 1;
	}
	for (uint32_t i = 0; i != render_targets->duplicate_count; ++i) {
		VkDescriptorImageInfo infos[2] = {
			{.imageView = render_targets->targets[i].hdr_output.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
			{.imageView = render_targets->targets[i].upscaled_color.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
		};
		VkWriteDescriptorSet writes[2] = {
			{.dstBinding = 0, .pImageInfo = &infos[0]},
			{.dstBinding = 1, .pImageInfo = &infos[1]},
		};
		complete_descriptor_set_write(2, writes, &request);
		for (uint32_t j = 0; j != 2; ++j) {
			writes[j].dstSet = g_hdr_resolve.descriptor_sets[i];
		}
		vkUpdateDescriptorSets(device->device, 2, writes, 0, NULL);
	}
	g_hdr_resolve_ready = VK_TRUE;
	return 0;
}


//! Content-adaptive variable rate shading: a compute pass analyzes the previous frame and writes the shading rate image
//! that the shading subpass of the next frame reads
static pipeline_with_bindings_t g_vrs_analysis = {0};
static shader_t g_vrs_analysis_shader = {0};
static buffers_t g_vrs_statistics_allocation = {0};
typedef struct vrs_statistics_s {
	uint32_t invocation_units;
	uint32_t tile_count;
	float fine_threshold;
	float medium_threshold;
} vrs_statistics_t;
static volatile vrs_statistics_t* g_vrs_statistics = NULL;
static VkBool32 g_vrs_analysis_ready = VK_FALSE;

static void destroy_vrs_analysis(const device_t* device) {
	if (!g_vrs_analysis_ready) {
		return;
	}
	vkUnmapMemory(device->device, g_vrs_statistics_allocation.memory);
	destroy_buffers(&g_vrs_statistics_allocation, device);
	destroy_pipeline_with_bindings(&g_vrs_analysis, device);
	destroy_shader(&g_vrs_analysis_shader, device);
	g_vrs_statistics = NULL;
	g_vrs_analysis_ready = VK_FALSE;
}

static int create_vrs_analysis(const device_t* device, const render_targets_t* render_targets) {
	if (g_vrs_analysis_ready) {
		return 0;
	}
	// Statistics (and the thresholds) in host visible memory
	VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = sizeof(vrs_statistics_t), .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	};
	if (create_buffers(&g_vrs_statistics_allocation, device, &buffer_info, 1, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
		return 1;
	}
	void* mapped = NULL;
	if (vkMapMemory(device->device, g_vrs_statistics_allocation.memory, 0, VK_WHOLE_SIZE, 0, &mapped)) {
		return 1;
	}
	g_vrs_statistics = (volatile vrs_statistics_t*) ((uint8_t*) mapped + g_vrs_statistics_allocation.buffers[0].offset);
	g_vrs_statistics->invocation_units = 0;
	g_vrs_statistics->tile_count = 0;
	g_vrs_statistics->fine_threshold = getenv("VRS_FINE") ? (float) atof(getenv("VRS_FINE")) : 0.05f;
	g_vrs_statistics->medium_threshold = getenv("VRS_MEDIUM") ? (float) atof(getenv("VRS_MEDIUM")) : 0.015f;
	VkDescriptorSetLayoutBinding bindings[3] = {
		{.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
		{.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
		{.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
	};
	descriptor_set_request_t request = {
		.stage_flags = VK_SHADER_STAGE_COMPUTE_BIT, .min_descriptor_count = 1,
		.binding_count = 3, .bindings = bindings,
	};
	if (create_descriptor_sets(&g_vrs_analysis, device, &request, 1)) {
		return 1;
	}
	shader_request_t shader_request = {
		.shader_file_path = "src/shaders/vrs_analyze.comp.glsl",
		.include_path = "src/shaders", .entry_point = "main", .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	};
	if (compile_glsl_shader_with_second_chance(&g_vrs_analysis_shader, device, &shader_request)) {
		return 1;
	}
	VkComputePipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = g_vrs_analysis_shader.module, .pName = "main",
		},
		.layout = g_vrs_analysis.pipeline_layout,
	};
	if (vkCreateComputePipelines(device->device, NULL, 1, &pipeline_info, NULL, &g_vrs_analysis.pipeline)) {
		return 1;
	}
	VkDescriptorImageInfo image_infos[2] = {
		{.imageView = render_targets->targets[0].vrs_color.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
		{.imageView = render_targets->targets[0].vrs_rate.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
	};
	VkDescriptorBufferInfo buffer_descriptor = {
		.buffer = g_vrs_statistics_allocation.buffers[0].buffer, .offset = 0, .range = sizeof(vrs_statistics_t),
	};
	VkWriteDescriptorSet writes[3] = {
		{.dstBinding = 0, .pImageInfo = &image_infos[0]},
		{.dstBinding = 1, .pImageInfo = &image_infos[1]},
		{.dstBinding = 2, .pBufferInfo = &buffer_descriptor},
	};
	complete_descriptor_set_write(3, writes, &request);
	for (uint32_t i = 0; i != 3; ++i) {
		writes[i].dstSet = g_vrs_analysis.descriptor_sets[0];
	}
	vkUpdateDescriptorSets(device->device, 3, writes, 0, NULL);
	g_vrs_analysis_ready = VK_TRUE;
	return 0;
}

//! Before the render pass: the shading rate image becomes readable for the shading subpass (and is cleared to full rate in
//! the very first frame)
static void record_vrs_begin(VkCommandBuffer cmd, const application_t* app) {
	VkImage rate_image = app->render_targets.targets[0].vrs_rate.image;
	VkImageSubresourceRange color_range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
	if (!g_vrs_rate_initialized) {
		VkImageMemoryBarrier to_clear = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = 0, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = rate_image, .subresourceRange = color_range
		};
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &to_clear);
		VkClearColorValue full_rate = {.uint32 = {0, 0, 0, 0}};
		vkCmdClearColorImage(cmd, rate_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &full_rate, 1, &color_range);
		VkImageMemoryBarrier to_general = to_clear;
		to_general.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		to_general.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
		to_general.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		to_general.newLayout = VK_IMAGE_LAYOUT_GENERAL;
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &to_general);
		g_vrs_rate_initialized = VK_TRUE;
	}
	VkImageMemoryBarrier to_attachment = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR,
		.oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = rate_image, .subresourceRange = color_range
	};
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR, 0, 0, NULL, 0, NULL, 1, &to_attachment);
}

//! After the render pass: copies the finished frame and derives the shading rates for the next frame from it
static int record_vrs_end(VkCommandBuffer cmd, application_t* app, uint32_t swapchain_index) {
	if (create_vrs_analysis(&app->device, &app->render_targets)) {
		printf("Failed to set up the shading rate analysis.\n");
		return 1;
	}
	image_t* rate = &app->render_targets.targets[0].vrs_rate;
	image_t* previous = &app->render_targets.targets[0].vrs_color;
	VkImage swapchain_image = app->swapchain.images[swapchain_index];
	VkImageSubresourceRange color_range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
	VkImageMemoryBarrier copy_barriers[2] = {
		{
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = swapchain_image, .subresourceRange = color_range
		},
		{
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = 0, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = previous->image, .subresourceRange = color_range
		},
	};
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 2, copy_barriers);
	VkImageCopy copy_region = {
		.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
		.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
		.extent = {app->swapchain.extent.width, app->swapchain.extent.height, 1},
	};
	vkCmdCopyImage(cmd, swapchain_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, previous->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);
	VkImageMemoryBarrier after_copy[3] = {
		{
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT, .dstAccessMask = 0,
			.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = swapchain_image, .subresourceRange = color_range
		},
		{
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = previous->image, .subresourceRange = color_range
		},
		{
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR, .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = rate->image, .subresourceRange = color_range
		},
	};
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR,
		VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL, 0, NULL, 3, after_copy);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_vrs_analysis.pipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_vrs_analysis.pipeline_layout, 0, 1, &g_vrs_analysis.descriptor_sets[0], 0, NULL);
	vkCmdDispatch(cmd, rate->image_info.extent.width, rate->image_info.extent.height, 1);
	return 0;
}

//! Appends the fraction of shader invocations relative to full rate shading in the last rendered frame to the file
//! VRS_LOG (frame index, fraction); called after waiting for the GPU
static void log_vrs_statistics(uint32_t frame) {
	static uint32_t previous_units = 0;
	static uint32_t previous_tiles = 0;
	const char* path = getenv("VRS_LOG");
	if (!path || !g_vrs_statistics) {
		return;
	}
	uint32_t units = g_vrs_statistics->invocation_units;
	uint32_t tiles = g_vrs_statistics->tile_count;
	if (tiles > previous_tiles) {
		FILE* file = fopen(path, frame == 0 ? "w" : "a");
		if (file) {
			if (frame == 0) {
				fprintf(file, "frame,shaded_share\n");
			}
			fprintf(file, "%u,%.5f\n", frame, (double) (units - previous_units) / (256.0 * (double) (tiles - previous_tiles)));
			fclose(file);
		}
	}
	previous_units = units;
	previous_tiles = tiles;
}

//! Records the DLSS upscaling pass and copies its result to the swapchain image
int record_dlss_commands(VkCommandBuffer cmd, application_t* app, uint32_t swapchain_index) {
	const render_targets_t* render_targets = &app->render_targets;
	image_t* depth = &render_targets->targets[swapchain_index].depth_buffer;
	image_t* mv = &render_targets->targets[swapchain_index].motion_vectors;
	image_t* color = &render_targets->targets[swapchain_index].low_res_color;
	image_t* output = &render_targets->targets[swapchain_index].upscaled_color;
	image_t* hdr = &render_targets->targets[swapchain_index].hdr_output;
	VkImage swapchain_image = app->swapchain.images[swapchain_index];
	VkImageSubresourceRange color_range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
	VkImageSubresourceRange depth_range = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
	// Depth to a readable layout, output to general
	VkImageMemoryBarrier barriers[2] = {
		{
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
			.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
			.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = depth->image, .subresourceRange = depth_range
		},
		{
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = 0,
			.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.newLayout = VK_IMAGE_LAYOUT_GENERAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = g_hdr ? hdr->image : output->image, .subresourceRange = color_range
		},
	};
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
		VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 2, barriers);
	if (!dlss_requested()) {
		// Bilinear baseline: blit the low resolution color straight into the swapchain image
		VkImageMemoryBarrier blit_barriers[3] = {
			{
				.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
				.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
				.oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.image = color->image, .subresourceRange = color_range
			},
			{
				.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
				.srcAccessMask = 0, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
				.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.image = swapchain_image, .subresourceRange = color_range
			},
			{
				.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
				.srcAccessMask = 0, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
				.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.image = output->image, .subresourceRange = color_range
			},
		};
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 3, blit_barriers);
		VkImageBlit bilinear_blit = {
			.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
			.srcOffsets = {{0, 0, 0}, {(int32_t) g_render_extent.width, (int32_t) g_render_extent.height, 1}},
			.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
			.dstOffsets = {{0, 0, 0}, {(int32_t) app->swapchain.extent.width, (int32_t) app->swapchain.extent.height, 1}},
		};
		// Blit UNORM to UNORM (encoded values stay encoded), then raw copy into the swapchain image
		vkCmdBlitImage(cmd, color->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, output->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bilinear_blit, VK_FILTER_LINEAR);
		VkImageMemoryBarrier to_copy[2] = {
			{
				.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
				.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
				.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.image = output->image, .subresourceRange = color_range
			},
			blit_barriers[1],
		};
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, to_copy);
		VkImageCopy raw_copy = {
			.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
			.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
			.extent = {app->swapchain.extent.width, app->swapchain.extent.height, 1},
		};
		vkCmdCopyImage(cmd, output->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, swapchain_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &raw_copy);
		VkImageMemoryBarrier present = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = 0,
			.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = swapchain_image, .subresourceRange = color_range
		};
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL, 0, NULL, 1, &present);
		return 0;
	}
	if (dlss_ensure_feature(cmd, g_render_extent.width, g_render_extent.height, app->swapchain.extent.width, app->swapchain.extent.height, g_render_scale, g_hdr))
		return 1;
	dlss_eval_t eval = {
		.color = {color->image, color->view, color->image_info.format, VK_IMAGE_ASPECT_COLOR_BIT, g_render_extent.width, g_render_extent.height},
		.depth = {depth->image, depth->view, depth->image_info.format, VK_IMAGE_ASPECT_DEPTH_BIT, g_render_extent.width, g_render_extent.height},
		.motion_vectors = {mv->image, mv->view, mv->image_info.format, VK_IMAGE_ASPECT_COLOR_BIT, g_render_extent.width, g_render_extent.height},
		.output = g_hdr ? (dlss_image_t){hdr->image, hdr->view, hdr->image_info.format, VK_IMAGE_ASPECT_COLOR_BIT, app->swapchain.extent.width, app->swapchain.extent.height}
		               : (dlss_image_t){output->image, output->view, output->image_info.format, VK_IMAGE_ASPECT_COLOR_BIT, app->swapchain.extent.width, app->swapchain.extent.height},
		.jitter_x = g_dlss_jitter[0], .jitter_y = g_dlss_jitter[1],
		.mv_scale_x = (float) g_dlss_mv_sign, .mv_scale_y = (float) g_dlss_mv_sign,
		.reset = g_dlss_frame == 0,
		.depth_inverted = g_dlss_depth_inverted,
	};
	if (dlss_evaluate(cmd, &eval)) {
		return 1;
	}
	if (g_hdr) {
		// Convert the HDR result to display values in the upscaled color image
		if (create_hdr_resolve(&app->device, render_targets)) {
			return 1;
		}
		VkImageMemoryBarrier hdr_barriers[2] = {
			{
				.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
				.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
				.oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
				.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.image = hdr->image, .subresourceRange = color_range
			},
			{
				.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
				.srcAccessMask = 0, .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
				.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
				.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				.image = output->image, .subresourceRange = color_range
			},
		};
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 0, NULL, 2, hdr_barriers);
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_hdr_resolve.pipeline);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_hdr_resolve.pipeline_layout, 0, 1, &g_hdr_resolve.descriptor_sets[swapchain_index], 0, NULL);
		vkCmdDispatch(cmd, (app->swapchain.extent.width + 15) / 16, (app->swapchain.extent.height + 15) / 16, 1);
	}
	// Copy the upscaled image into the swapchain image
	VkImageMemoryBarrier copy_barriers[2] = {
		{
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = output->image, .subresourceRange = color_range
		},
		{
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = 0, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = swapchain_image, .subresourceRange = color_range
		},
	};
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 2, copy_barriers);
	// Raw copy: UNORM and sRGB variants of a format are copy-compatible
	VkImageCopy copy_region = {
		.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
		.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
		.extent = {app->swapchain.extent.width, app->swapchain.extent.height, 1},
	};
	vkCmdCopyImage(cmd, output->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, swapchain_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);
	VkImageMemoryBarrier present_barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = 0,
		.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = swapchain_image, .subresourceRange = color_range
	};
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL, 0, NULL, 1, &present_barrier);
	return 0;
}

/*! This function records commands for rendering a frame to the given swapchain
	image into the given command buffer
	\return 0 on success.*/
int record_render_frame_commands(VkCommandBuffer cmd, application_t* app, uint32_t swapchain_index) {
	const device_t* device = &app->device;
	// Start recording commands
	VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	if (vkBeginCommandBuffer(cmd, &begin_info)) {
		printf("Failed to begin using a command buffer for rendering the scene.\n");
		return 1;
	}
	if (gpu_timing_enabled() && swapchain_index < 16) {
		if (!g_timestamp_pool) {
			VkPhysicalDeviceProperties properties;
			vkGetPhysicalDeviceProperties(device->physical_device, &properties);
			g_timestamp_period_ns = properties.limits.timestampPeriod;
			g_timestamp_pool_size = 2 * 16;
			VkQueryPoolCreateInfo query_pool_info = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = g_timestamp_pool_size};
			vkCreateQueryPool(device->device, &query_pool_info, NULL, &g_timestamp_pool);
		}
		vkCmdResetQueryPool(cmd, g_timestamp_pool, 2 * swapchain_index, 2);
		vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_timestamp_pool, 2 * swapchain_index);
		g_timestamp_frame[swapchain_index] = g_record_counter++;
	}
	// Begin the render pass that renders the whole frame
	VkClearValue clear_values[] = {
		{.depthStencil = {.depth = 1.0f}},
		{.color = {.uint32 = {0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF}}},
		{.color = {.uint32 = {0, 0, 0, 0}}},
		{.color = {.float32 = {0, 0, 0, 0}}},
	};
	VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = app->render_pass.render_pass,
		.framebuffer = app->render_pass.framebuffers[swapchain_index],
		.renderArea.offset = {0, 0},
		.renderArea.extent = g_render_extent,
		.clearValueCount = g_dlss ? COUNT_OF(clear_values) : COUNT_OF(clear_values) - 1, .pClearValues = clear_values
	};
	if (g_vrs) {
		record_vrs_begin(cmd, app);
	}
	vkCmdBeginRenderPass(cmd, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);
	// Render the scene to the visibility buffer
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, app->geometry_pass.pipeline.pipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, 
		app->geometry_pass.pipeline.pipeline_layout, 0, 1, &app->geometry_pass.pipeline.descriptor_sets[swapchain_index], 0, NULL);
	const VkDeviceSize offsets[1] = {0};
	vkCmdBindVertexBuffers(cmd, 0, 1, &app->scene.mesh.positions.buffer, offsets);
	vkCmdDraw(cmd, (uint32_t)app->scene.mesh.triangle_count * 3, 1, 0, 0);
	// Run the shading pass
	vkCmdNextSubpass(cmd, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, app->shading_pass.pipeline.pipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
		app->shading_pass.pipeline.pipeline_layout, 0, 1, &app->shading_pass.pipeline.descriptor_sets[swapchain_index], 0, NULL);
	vkCmdBindVertexBuffers(cmd, 0, 1, &app->scene.mesh.triangle.buffer, offsets);
	vkCmdDraw(cmd, 3, 1, 0, 0);
	// Run the interface pass
	vkCmdNextSubpass(cmd, VK_SUBPASS_CONTENTS_INLINE);
	if (app->render_settings.show_gui && !app->screenshot.path_hdr) {
		if (render_gui(cmd, app, swapchain_index)) {
			printf("Failed to render the user interface.\n");
			return 1;
		}
	}
	// The frame is rendered completely
	vkCmdEndRenderPass(cmd);
	if (g_vrs && record_vrs_end(cmd, app, swapchain_index)) {
		return 1;
	}
	if (g_dlss && record_dlss_commands(cmd, app, swapchain_index)) {
		printf("Failed to record DLSS commands.\n");
		return 1;
	}

	if (gpu_timing_enabled() && g_timestamp_pool && swapchain_index < 16) {
		vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_timestamp_pool, 2 * swapchain_index + 1);
		g_timestamp_valid[swapchain_index] = VK_TRUE;
	}
	// Finish recording
	if (vkEndCommandBuffer(cmd)) {
		printf("Failed to end using a command buffer for rendering the scene.\n");
		return 1;
	}
	return 0;
}


//! Frees objects and zeros
void destroy_frame_sync(frame_sync_t* sync, const device_t* device) {
	if (sync->image_acquired) vkDestroySemaphore(device->device, sync->image_acquired, NULL);
	if (sync->in_flight) vkDestroyFence(device->device, sync->in_flight, NULL);
	memset(sync, 0, sizeof(*sync));
}

//! Creates synchronization objects for rendering a single frame
//! \return 0 on success.
int create_frame_sync(frame_sync_t* sync, const device_t* device) {
	memset(sync, 0, sizeof(*sync));
	VkSemaphoreCreateInfo semaphore_info = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
	if (vkCreateSemaphore(device->device, &semaphore_info, NULL, &sync->image_acquired)) {
		printf("Failed to create a semaphore.\n");
		destroy_frame_sync(sync, device);
		return 1;
	}
	VkFenceCreateInfo fence_info = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT };
	if (vkCreateFence(device->device, &fence_info, NULL, &sync->in_flight)) {
		printf("Failed to create a fence.\n");
		destroy_frame_sync(sync, device);
		return 1;
	}
	return 0;
}


//! Frees objects and zeros
void destroy_frame_queue(frame_queue_t* queue, const device_t* device) {
	for (uint32_t i = 0; i != queue->frame_count; ++i) {
		if (queue->workloads) {
			frame_workload_t* workload = &queue->workloads[i];
			if (workload->command_buffer)
				vkFreeCommandBuffers(device->device, device->command_pool, 1, &workload->command_buffer);
			if (workload->render_finished)
				vkDestroySemaphore(device->device, workload->render_finished, NULL);
		}
	}
	for (uint32_t i = 0; i != queue->sync_count; ++i) {
		if (queue->syncs)
			destroy_frame_sync(&queue->syncs[i], device);
	}
	free(queue->workloads);
	free(queue->syncs);
	memset(queue, 0, sizeof(*queue));
}

//! Creates the frame queue, including both synchronization objects and
//! command buffers
int create_frame_queue(frame_queue_t* queue, const device_t* device, const swapchain_t* swapchain) {
	memset(queue, 0, sizeof(*queue));
	// Create synchronization objects
	queue->frame_count = swapchain->image_count;
	queue->sync_count = 1;
	if (getenv("FRAMES_IN_FLIGHT") && atoi(getenv("FRAMES_IN_FLIGHT")) > 0)
		queue->sync_count = (uint32_t) atoi(getenv("FRAMES_IN_FLIGHT"));
	queue->syncs = malloc(sizeof(frame_sync_t) * queue->sync_count);
	memset(queue->syncs, 0, sizeof(frame_sync_t) * queue->sync_count);
	for (uint32_t i = 0; i != queue->sync_count; ++i) {
		if (create_frame_sync(&queue->syncs[i], device)) {
			destroy_frame_queue(queue, device);
			return 1;
		}
	}
	// Allocate command buffers for rendering the scene to each of the swapchain
	// images
	VkCommandBufferAllocateInfo command_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = device->command_pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1
	};
	queue->workloads = malloc(sizeof(frame_workload_t) * queue->frame_count);
	memset(queue->workloads, 0, sizeof(frame_workload_t) * queue->frame_count);
	for (uint32_t i = 0; i != queue->frame_count; ++i) {
		if (vkAllocateCommandBuffers(device->device, &command_info, &queue->workloads[i].command_buffer)) {
			printf("Failed to allocate command buffers for rendering.\n");
			destroy_frame_queue(queue, device);
			return 1;
		}
		VkSemaphoreCreateInfo semaphore_info = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
		if (vkCreateSemaphore(device->device, &semaphore_info, NULL, &queue->workloads[i].render_finished)) {
			printf("Failed to create a semaphore.\n");
			destroy_frame_queue(queue, device);
			return 1;
		}
	}
	return 0;
}


//! Cleans up intermediate objects for taking a screenshot. The object is ready
//! to be reused for the next screenshot afterwards.
void destroy_screenshot(screenshot_t* screenshot, const device_t* device) {
	free(screenshot->path_png);
	free(screenshot->path_jpg);
	free(screenshot->path_hdr);
	destroy_images(&screenshot->staging, device);
	free(screenshot->ldr_copy);
	free(screenshot->hdr_copy);
	memset(screenshot, 0, sizeof(*screenshot));
}


/*! Sets output paths for a screenshot and thus kicks off taking a screenshot.
	Can be called any time, except when taking a screenshot is already in
	progress. If *.hdr is non-NULL, the others must be NULL.*/
void take_screenshot(screenshot_t* screenshot, const char* path_png, const char* path_jpg, const char* path_hdr) {
	if (path_hdr && (path_png || path_jpg)) {
		printf("Cannot mix LDR and HDR screenshots.\n");
		return;
	}
	if (screenshot->path_png || screenshot->path_jpg || screenshot->path_hdr) {
		printf("Cannot take another screenshot while a screenshot is already being taken.\n");
		return;
	}
	if(path_png) screenshot->path_png = copy_string(path_png);
	if(path_jpg) screenshot->path_jpg = copy_string(path_jpg);
	if(path_hdr) {
		screenshot->path_hdr = copy_string(path_hdr);
		screenshot->frame_bits = frame_bits_hdr_low;
	}
}


//! Helper for implement_screenshot(). Allocates staging memory and
//! intermediate buffers.
int create_screenshot_staging_buffers(screenshot_t* screenshot, const swapchain_t* swapchain, const device_t* device) {
	VkBool32 hdr_mode = (screenshot->path_hdr != NULL);
	// Create a staging image
	VkFormat source_format = swapchain->format;
	image_request_t staging_request = {
		.image_info = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
			.imageType = VK_IMAGE_TYPE_2D,
			.format = source_format,
			.extent = { swapchain->extent.width, swapchain->extent.height, 1 },
			.mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
			.tiling = VK_IMAGE_TILING_LINEAR,
			.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
		}
	};
	// Reading back through uncached (write-combined) host memory is extremely slow (~15 MB/s measured), so prefer
	// cached host memory and fall back to the old choice if no such memory type exists for the image
	if (create_images(&screenshot->staging, device, &staging_request, 1, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
		&& create_images(&screenshot->staging, device, &staging_request, 1, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
		printf("Failed to create a staging image for taking a screenshot.\n");
		return 1;
	}
	// Allocate buffers for stb to read from
	uint32_t pixel_count = swapchain->extent.width * swapchain->extent.height;
	screenshot->ldr_copy = malloc(sizeof(uint8_t) * 3 * pixel_count * (hdr_mode ? 2 : 1));
	if(hdr_mode)
		screenshot->hdr_copy = malloc(sizeof(float) * 3 * pixel_count);
	return 0;
}


//! Helper for implement_screenshot(). More precisely, it copies contents of
//! the swapchain image first to the staging image and then to the appropriate
//! part of the LDR buffer.
static double g_prof[4] = {0, 0, 0, 0};
static double prof_now(void) {
	struct timespec time;
	clock_gettime(CLOCK_MONOTONIC, &time);
	return time.tv_sec + 1e-9 * time.tv_nsec;
}

//! Fast frame dumps for scripted runs
//! PNG encoding is the bottleneck of dumped runs, so scripted runs use a low compression level (still lossless) and
//! encode on worker threads. ACCUM_SUBFRAMES=N renders N sub-frames (different noise seeds, optionally different jitter
//! phases) per output frame and writes only their average (computed in linear light), which replaces writing and
//! averaging N separate runs.
typedef struct png_job_s {
	char* path;
	uint8_t* data;
	int width;
	int height;
} png_job_t;
#define PNG_QUEUE_SIZE 8
static png_job_t g_png_queue[PNG_QUEUE_SIZE];
static int g_png_head = 0;
static int g_png_count = 0;
static int g_png_pending = 0;
static int g_png_threads_started = 0;
static pthread_mutex_t g_png_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_png_not_empty = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_png_not_full = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_png_idle = PTHREAD_COND_INITIALIZER;
static VkBool32 g_async_png = VK_FALSE;

static void* png_worker(void* unused) {
	(void) unused;
	for (;;) {
		pthread_mutex_lock(&g_png_mutex);
		while (g_png_count == 0) {
			pthread_cond_wait(&g_png_not_empty, &g_png_mutex);
		}
		png_job_t job = g_png_queue[g_png_head];
		g_png_head = (g_png_head + 1) % PNG_QUEUE_SIZE;
		--g_png_count;
		pthread_cond_signal(&g_png_not_full);
		pthread_mutex_unlock(&g_png_mutex);
		if (!stbi_write_png(job.path, job.width, job.height, 3, job.data, job.width * 3))
			printf("Failed to store a screenshot to the *.png file at %s.\n", job.path);
		free(job.path);
		free(job.data);
		pthread_mutex_lock(&g_png_mutex);
		if (--g_png_pending == 0) {
			pthread_cond_broadcast(&g_png_idle);
		}
		pthread_mutex_unlock(&g_png_mutex);
	}
	return NULL;
}

//! Queues a PNG for encoding on a worker thread; takes a copy of the pixels
static void write_png_async(const char* path, const uint8_t* rgb, int width, int height) {
	if (!g_png_threads_started) {
		for (int i = 0; i != 3; ++i) {
			pthread_t thread;
			pthread_create(&thread, NULL, png_worker, NULL);
			pthread_detach(thread);
		}
		g_png_threads_started = 1;
	}
	png_job_t job = {copy_string(path), malloc((size_t) width * height * 3), width, height};
	memcpy(job.data, rgb, (size_t) width * height * 3);
	pthread_mutex_lock(&g_png_mutex);
	while (g_png_count == PNG_QUEUE_SIZE) {
		pthread_cond_wait(&g_png_not_full, &g_png_mutex);
	}
	g_png_queue[(g_png_head + g_png_count) % PNG_QUEUE_SIZE] = job;
	++g_png_count;
	++g_png_pending;
	pthread_cond_signal(&g_png_not_empty);
	pthread_mutex_unlock(&g_png_mutex);
}

static void flush_png_writes(void) {
	pthread_mutex_lock(&g_png_mutex);
	while (g_png_pending != 0) {
		pthread_cond_wait(&g_png_idle, &g_png_mutex);
	}
	pthread_mutex_unlock(&g_png_mutex);
}

static uint32_t g_accum_subframes = 1;
static uint32_t g_accum_count = 0;
static float* g_accum = NULL;
static float g_srgb_to_linear[256];

static void accumulate_and_maybe_write(const char* path, const uint8_t* rgb, int width, int height) {
	size_t n = (size_t) width * height * 3;
	if (!g_accum) {
		g_accum = calloc(n, sizeof(float));
		for (int i = 0; i != 256; ++i) {
			float v = i / 255.0f;
			g_srgb_to_linear[i] = (v <= 0.04045f) ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f);
		}
	}
	for (size_t i = 0; i != n; ++i) {
		g_accum[i] += g_srgb_to_linear[rgb[i]];
	}
	if (++g_accum_count < g_accum_subframes) {
		return;
	}
	uint8_t* out = malloc(n);
	float inv = 1.0f / (float) g_accum_subframes;
	for (size_t i = 0; i != n; ++i) {
		float v = fminf(fmaxf(g_accum[i] * inv, 0.0f), 1.0f);
		v = (v <= 0.0031308f) ? 12.92f * v : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
		out[i] = (uint8_t) (v * 255.0f + 0.5f);
	}
	memset(g_accum, 0, n * sizeof(float));
	g_accum_count = 0;
	write_png_async(path, out, width, height);
	free(out);
}

int grab_screenshot_ldr(screenshot_t* screenshot, const swapchain_t* swapchain, const device_t* device, uint32_t swapchain_index) {
	// Wait for all rendering to finish
	if (vkDeviceWaitIdle(device->device)) {
		printf("Failed to wait for rendering to finish to take a screenshot.\n");
		return 1;
	}
	// Copy the swapchain image
	VkImage source_image = swapchain->images[swapchain_index];
	VkImageCopy region = {
		.srcSubresource = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.layerCount = 1
		},
		.dstSubresource = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.layerCount = 1
		},
		.extent = { swapchain->extent.width, swapchain->extent.height, 1 },
	};
	if (copy_images(device, 1, &source_image, &screenshot->staging.images[0].image, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &region)) {
		printf("Failed to copy the swapchain image to a staging image for taking a screenshot.\n");
		return 1;
	}
	// Map the memory of the staging image
	uint8_t* staging_data;
	if (vkMapMemory(device->device, screenshot->staging.memories[0], screenshot->staging.images[0].memory_offset,
		screenshot->staging.images[0].memory_size, 0, (void**) &staging_data))
	{
		printf("Failed to map the host memory holding the screenshot.\n");
		return 1;
	}
	// Figure out what to do with the source format
	VkBool32 source_10_bit_hdr = VK_FALSE;
	uint32_t channel_permutation[3] = { 0, 1, 2 };
	switch (swapchain->format) {
	case VK_FORMAT_B8G8R8A8_UNORM:
	case VK_FORMAT_B8G8R8A8_SRGB:
		channel_permutation[0] = 2;
		channel_permutation[2] = 0;
		break;
	case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
		source_10_bit_hdr = VK_TRUE;
		channel_permutation[0] = 2;
		channel_permutation[2] = 0;
		break;
	case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
		source_10_bit_hdr = VK_TRUE;
		break;
	default:
		break;
	};
	// Query the row pitch
	VkImageSubresource subresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT };
	VkSubresourceLayout subresource_layout;
	vkGetImageSubresourceLayout(device->device, screenshot->staging.images[0].image, &subresource, &subresource_layout);
	if (subresource_layout.rowPitch % 4) {
		printf("Unexpected row pitch. Failed to take a screenshot.\n");
		return 1;
	}
	VkDeviceSize pixel_row_pitch = subresource_layout.rowPitch / 4;
	// Convert to an appropriate format for stb
	VkExtent3D extent = region.extent;
	uint8_t* ldr_copy = screenshot->ldr_copy;
	if (screenshot->frame_bits == frame_bits_hdr_high)
		ldr_copy += 3 * extent.width * extent.height;
	int stride = extent.width * 3 * sizeof(uint8_t);
	if (!source_10_bit_hdr) {
		for (uint32_t y = 0; y != extent.height; ++y) {
			for (uint32_t x = 0; x != extent.width; ++x) {
				VkDeviceSize source_index = y * pixel_row_pitch + x;
				VkDeviceSize index = y * extent.width + x;
				ldr_copy[index * 3 + channel_permutation[0]] = staging_data[source_index * 4 + 0];
				ldr_copy[index * 3 + channel_permutation[1]] = staging_data[source_index * 4 + 1];
				ldr_copy[index * 3 + channel_permutation[2]] = staging_data[source_index * 4 + 2];
			}
		}
	}
	else {
		for (uint32_t y = 0; y != extent.height; ++y) {
			for (uint32_t x = 0; x != extent.width; ++x) {
				VkDeviceSize source_index = y * pixel_row_pitch + x;
				VkDeviceSize index = y * extent.width + x;
				uint32_t pixel = ((uint32_t*) staging_data)[source_index];
				uint32_t red = (pixel & 0x3FF) >> 2;
				uint32_t green = (pixel & 0xFFC00) >> 12;
				uint32_t blue = (pixel & 0x3FF00000) >> 22;
				ldr_copy[index * 3 + channel_permutation[0]] = (uint8_t) red;
				ldr_copy[index * 3 + channel_permutation[1]] = (uint8_t) green;
				ldr_copy[index * 3 + channel_permutation[2]] = (uint8_t) blue;
			}
		}
	}
	vkUnmapMemory(device->device, screenshot->staging.memories[0]);
	return 0;
}


//! Helper for implement_screenshot(). Takes two LDR screenshots and turns then
//! into a single HDR screenshot.
void combine_ldr_screenshots_into_hdr(screenshot_t* screenshot) {
	VkExtent3D extent = screenshot->staging.images->image_info.extent;
	uint32_t pixel_count = extent.width * extent.height;
	uint32_t entry_count = 3 * pixel_count;
	for (uint32_t i = 0; i != entry_count; ++i) {
		uint16_t low_bits = screenshot->ldr_copy[i];
		uint16_t high_bits = screenshot->ldr_copy[i + entry_count];
		uint16_t half_bits = low_bits | (high_bits << 8);
		screenshot->hdr_copy[i] = half_to_float(half_bits);
	}
}


/*! Invoked once per frame just after submitting all drawing commands. If
	requested, the swapchain image is copied to an LDR buffer and stored as a
	screenshot. HDR screenshots arise from the combination of two LDR
	screenshots. 10-bit HDR is converted to 8-bit LDR, the alpha chennel is
	removed.
	\return 0 on success. On failure, rendering can proceed normally.*/
int implement_screenshot(screenshot_t* screenshot, const swapchain_t* swapchain, const device_t* device, uint32_t swapchain_index) {
	VkBool32 hdr_mode = (screenshot->path_hdr != NULL);
	if (!screenshot->path_png && !screenshot->path_jpg && !hdr_mode)
		return 0;
	double t0 = prof_now();
	// If we are just getting started, allocate staging memory
	if (screenshot->frame_bits != frame_bits_hdr_high) {
		if (create_screenshot_staging_buffers(screenshot, swapchain, device)) {
			destroy_screenshot(screenshot, device);
			return 1;
		}
	}
	double t1 = prof_now();
	// Grab swapchain contents and convert to LDR
	if (grab_screenshot_ldr(screenshot, swapchain, device, swapchain_index)) {
		destroy_screenshot(screenshot, device);
		return 1;
	}
	double t2 = prof_now();
	g_prof[0] += t1 - t0; g_prof[1] += t2 - t1;
	// Store the image
	if (screenshot->path_png && g_accum_subframes > 1) {
		accumulate_and_maybe_write(screenshot->path_png, screenshot->ldr_copy, (int) swapchain->extent.width, (int) swapchain->extent.height);
	}
	else if (screenshot->path_png && g_async_png) {
		write_png_async(screenshot->path_png, screenshot->ldr_copy, (int) swapchain->extent.width, (int) swapchain->extent.height);
	}
	else if (screenshot->path_png) {
		int stride = swapchain->extent.width * 3 * sizeof(uint8_t);
		if (!stbi_write_png(screenshot->path_png, (int) swapchain->extent.width, (int) swapchain->extent.height, 3, screenshot->ldr_copy, stride)) {
			printf("Failed to store a screenshot to the *.png file at %s. Please check path and permissions.\n", screenshot->path_png);
			destroy_screenshot(screenshot, device);
			return 1;
		}
		printf("Wrote screenshot to %s.\n", screenshot->path_png);
	}
	if (screenshot->path_jpg) {
		if (!stbi_write_jpg(screenshot->path_jpg, (int) swapchain->extent.width, (int) swapchain->extent.height, 3, screenshot->ldr_copy, 70)) {
			printf("Failed to store a screenshot to the *.jpg file at %s. Please check path and permissions.\n", screenshot->path_jpg);
			destroy_screenshot(screenshot, device);
			return 1;
		}
		printf("Wrote screenshot to %s.\n", screenshot->path_jpg);
	}
	if (screenshot->path_hdr && screenshot->frame_bits == frame_bits_hdr_high) {
		// Combine both LDR frames into an HDR frame
		combine_ldr_screenshots_into_hdr(screenshot);
		// Store the screenshot
		if (!stbi_write_hdr(screenshot->path_hdr, (int) swapchain->extent.width, (int) swapchain->extent.height, 3, screenshot->hdr_copy)) {
			printf("Failed to store a screenshot to the *.hdr file at %s. Please check path and permissions.\n", screenshot->path_hdr);
			destroy_screenshot(screenshot, device);
			return 1;
		}
		printf("Wrote screenshot to %s.\n", screenshot->path_hdr);
	}
	g_prof[2] += prof_now() - t2;
	double t3 = prof_now();
	if (screenshot->frame_bits == frame_bits_hdr_low)
		// The screenshot will be completed in the next frame
		screenshot->frame_bits = frame_bits_hdr_high;
	else
		destroy_screenshot(screenshot, device);
	g_prof[3] += prof_now() - t3;
	return 0;
}


//! Destroys all objects associated with this application. Probably the last
//! thing you invoke before shutdown.
void destroy_application(application_t* app) {
	if(app->device.device)
		vkDeviceWaitIdle(app->device.device);
	if (dlss_requested() && app->device.device) {
		dlss_shutdown(app->device.device);
	}
	destroy_frame_queue(&app->frame_queue, &app->device);
	destroy_interface_pass(&app->interface_pass, &app->device);
	destroy_shading_pass(&app->shading_pass, &app->device);
	destroy_geometry_pass(&app->geometry_pass, &app->device);
	destroy_render_pass(&app->render_pass, &app->device);
	destroy_render_targets(&app->render_targets, &app->device);
	destroy_light_textures(&app->light_textures, &app->device);
	destroy_constant_buffers(&app->constant_buffers, &app->device);
	destroy_noise_table(&app->noise_table, &app->device);
	destroy_ltc_table(&app->ltc_table, &app->device);
	destroy_scene(&app->scene, &app->device);
	destroy_experiment_list(&app->experiment_list);
	destroy_scene_specification(&app->scene_specification);
	destroy_swapchain(&app->swapchain, &app->device);
	destroy_vulkan_device(&app->device);
	destroy_imgui(app->imgui);
}


//! Callback to respond to window size changes
void glfw_framebuffer_size_callback(GLFWwindow* window, int width, int height);


/*! Repeats all initialization procedures that need to be performed to
	implement the given update.
	\return 0 on success.*/
int update_application(application_t* app, const application_updates_t* update_in) {
	application_updates_t update = *update_in;
	// Perform a quick save if requested
	if (update.quick_save) quick_save(&app->scene_specification);
	// Check if a window resize is requested
	uint32_t width = (update.window_width != 0) ? update.window_width : app->swapchain.extent.width;
	uint32_t height = (update.window_height != 0) ? update.window_height : app->swapchain.extent.height;
	if (app->swapchain.extent.width != width || app->swapchain.extent.height != height) {
		glfwSetWindowSize(app->swapchain.window, (int) width, (int) height);
		update.recreate_swapchain = VK_TRUE;
	}
	// Return early, if there is nothing to update
	if (!update.startup && !update.recreate_swapchain && !update.reload_shaders
		&& !update.quick_load && !update.update_light_count && !update.update_light_textures
		&& !update.reload_scene && !update.change_shading && !update.regenerate_noise)
		return 0;
	// Perform a quick load
	if (update.quick_load)
		quick_load(&app->scene_specification, &update);
	// Flag objects that need to be rebuilt because something changed directly
	VkBool32 swapchain = update.recreate_swapchain;
	VkBool32 noise = update.startup | update.regenerate_noise;
	VkBool32 ltc_table = update.startup;
	VkBool32 scene = update.startup | update.reload_scene;
	VkBool32 render_targets = update.startup;
	VkBool32 render_pass = update.startup;
	VkBool32 constant_buffers = update.startup | update.update_light_count | update.change_shading;
	VkBool32 light_textures = update.startup | update.reload_scene | update.update_light_count | update.update_light_textures;
	VkBool32 geometry_pass = update.startup | update.reload_shaders;
	VkBool32 shading_pass = update.startup | update.change_shading | update.reload_shaders;
	VkBool32 interface_pass = update.startup | update.reload_shaders;
	VkBool32 frame_queue = update.startup;
	// Now propagate dependencies (as indicated by the parameter lists of
	// create functions)
	uint32_t max_dependency_path_length = 16;
	for (uint32_t i = 0; i != max_dependency_path_length; ++i) {
		render_targets |= swapchain;
		render_pass |= swapchain | render_targets;
		constant_buffers |= swapchain;
		geometry_pass |= swapchain | scene | constant_buffers | render_targets;
		shading_pass |= swapchain | noise | ltc_table | scene | render_targets | constant_buffers | light_textures | geometry_pass | shading_pass | interface_pass | frame_queue;
		interface_pass |= swapchain | render_targets;
		frame_queue |= swapchain;
	}
	// Tear down everything that needs to be reinitialized in reverse order
	vkDeviceWaitIdle(app->device.device);
	if (frame_queue) destroy_frame_queue(&app->frame_queue, &app->device);
	if (interface_pass) destroy_interface_pass(&app->interface_pass, &app->device);
	if (shading_pass) destroy_shading_pass(&app->shading_pass, &app->device);
	if (geometry_pass) destroy_geometry_pass(&app->geometry_pass, &app->device);
	if (light_textures) destroy_light_textures(&app->light_textures, &app->device);
	if (constant_buffers) destroy_constant_buffers(&app->constant_buffers, &app->device);
	if (render_pass) destroy_render_pass(&app->render_pass, &app->device);
	if (render_targets) destroy_render_targets(&app->render_targets, &app->device);
	if (scene) destroy_scene(&app->scene, &app->device);
	if (ltc_table) destroy_ltc_table(&app->ltc_table, &app->device);
	if (noise) destroy_noise_table(&app->noise_table, &app->device);
	// Attempt to recreate the swapchain and finish early if the window is
	// minimized
	if (swapchain) {
		int swapchain_result = create_or_resize_swapchain(&app->swapchain, &app->device, VK_TRUE, "", 0, 0, app->render_settings.v_sync);
		if (swapchain_result == 2)
			return 0;
		else if (swapchain_result) {
			printf("Swapchain resize failed.\n");
			return 1;
		}
	}
	// Rebuild everything else
	if (   (noise && load_noise_table(&app->noise_table, &app->device, get_default_noise_resolution(app->render_settings.noise_type), app->render_settings.noise_type))
		|| (ltc_table && load_ltc_table(&app->ltc_table, &app->device, "data/ggx_ltc_fit", 51))
		|| (scene && load_scene(&app->scene, &app->device, app->scene_specification.file_path, app->scene_specification.texture_path, VK_TRUE))
		|| (render_targets && create_render_targets(&app->render_targets, &app->device, &app->swapchain))
		|| (render_pass && create_render_pass(&app->render_pass, &app->device, &app->swapchain, &app->render_targets))
		|| (constant_buffers && create_constant_buffers(&app->constant_buffers, &app->device, &app->swapchain, &app->scene_specification, &app->render_settings))
		|| (light_textures && create_and_assign_light_textures(&app->light_textures, &app->device, &app->scene_specification))
		|| (geometry_pass && create_geometry_pass(&app->geometry_pass, &app->device, &app->swapchain, &app->scene, &app->constant_buffers, &app->render_targets, &app->render_pass))
		|| (shading_pass && create_shading_pass(&app->shading_pass, app))
		|| (interface_pass && create_interface_pass(&app->interface_pass, &app->device, app->imgui, &app->swapchain, &app->render_targets, &app->render_pass))
		|| (frame_queue && create_frame_queue(&app->frame_queue, &app->device, &app->swapchain)))
		return 1;
	return 0;
}


/*! Creates all objects needed by this application at start up. Once the
	function returns, everything is ready for rendering the first frame.
	\param experiment_index An index of an experiment in the experiment list
		that should be used for the initial configuration instead of the
		default configuration. An invalid index implies the default.
	\param v_sync_override Lets you force v-sync on or off.
	\return 0 on success.*/
int startup_application(application_t* app, int experiment_index, bool_override_t v_sync_override) {
	memset(app, 0, sizeof(*app));
	g_glfw_application = app;
	const char application_display_name[] = "Vulkan renderer";
	const char application_internal_name[] = "vulkan_renderer";
	// DLSS baseline requested?
	g_dlss = upscaler_requested() ? VK_TRUE : VK_FALSE;
	g_vrs = (vrs_requested() && !g_dlss) ? VK_TRUE : VK_FALSE;
	if (getenv("JITTER_OFFSET")) {
		g_jitter_offset = (uint32_t) atoi(getenv("JITTER_OFFSET"));
	}
	if (getenv("JITTER_FIXED")) {
		g_jitter_fixed = atoi(getenv("JITTER_FIXED"));
	}
	if (getenv("JITTER_PLAIN") && atoi(getenv("JITTER_PLAIN"))) {
		g_jitter_plain = VK_TRUE;
	}
	g_hdr = (dlss_requested() && !(getenv("UPSCALER_LDR") && atoi(getenv("UPSCALER_LDR")))) ? VK_TRUE : VK_FALSE;
	if (g_dlss) {
		const char* env_value;
		if ((env_value = getenv("DLSS_SCALE"))) {
			g_render_scale = (float) atof(env_value);
		}
		if (g_render_scale < 0.3f) {
			g_render_scale = 0.3f;
		}
		if (g_render_scale > 1.0f) {
			g_render_scale = 1.0f;
		}
		if ((env_value = getenv("DLSS_MV_SIGN"))) {
			g_dlss_mv_sign = atoi(env_value);
		}
		if ((env_value = getenv("DLSS_JITTER_SIGN_X"))) {
			g_dlss_jitter_sign_x = atoi(env_value);
		}
		if ((env_value = getenv("DLSS_JITTER_SIGN_Y"))) {
			g_dlss_jitter_sign_y = atoi(env_value);
		}
		if ((env_value = getenv("DLSS_DEPTH_INVERTED"))) {
			g_dlss_depth_inverted = atoi(env_value);
		}
	}
	// Create the device
	if (create_vulkan_device(&app->device, application_internal_name, 0, VK_TRUE)) {
		destroy_application(app);
		return 1;
	}
	if (dlss_requested() && dlss_init(app->device.instance, app->device.physical_device, app->device.device, DLSS_FEATURE_LIB_DIR)) {
		printf("Failed to initialize DLSS.\n");
		destroy_application(app);
		return 1;
	}
	// Define available experiments
	create_experiment_list(&app->experiment_list);
	// Specify the scene, settings and experiments
	if (experiment_index >= 0 && experiment_index < app->experiment_list.count) {
		const experiment_t* experiment = &app->experiment_list.experiments[experiment_index];
		// Set up the scene
		app->scene_specification.file_path = copy_string(g_scene_paths[experiment->scene_index][1]);
		app->scene_specification.texture_path = copy_string(g_scene_paths[experiment->scene_index][2]);
		const char* quicksave_path = experiment->quick_save_path;
		if (!quicksave_path) quicksave_path = g_scene_paths[experiment->scene_index][3];
		app->scene_specification.quick_save_path = copy_string(quicksave_path);
		quick_load(&app->scene_specification, NULL);
		// Set render settings
		app->render_settings = experiment->render_settings;
		if (v_sync_override != bool_override_none) app->render_settings.v_sync = v_sync_override;
	}
	else {
		specify_default_scene(&app->scene_specification);
		specify_default_render_settings(&app->render_settings);
	}
	// Experiment override of the number of shading samples per pixel (used for low-noise references)
	if (getenv("SAMPLE_COUNT") && atoi(getenv("SAMPLE_COUNT")) > 0) {
		app->render_settings.sample_count = (uint32_t) atoi(getenv("SAMPLE_COUNT"));
	}
	// Experiment override: TRACE_SHADOW_RAYS=0 turns the shadow rays off, leaving the shading pass as a pure rasterized (no ray queries) shading workload
	if (getenv("TRACE_SHADOW_RAYS")) {
		app->render_settings.trace_shadow_rays = atoi(getenv("TRACE_SHADOW_RAYS")) ? VK_TRUE : VK_FALSE;
	}
	app->render_settings.trace_shadow_rays &= app->device.ray_tracing_supported;
	// Create the swapchain
	if (create_or_resize_swapchain(&app->swapchain, &app->device, VK_FALSE, application_display_name, 1920, 1080, app->render_settings.v_sync)) {
		destroy_application(app);
		return 1;
	}
	glfwSetFramebufferSizeCallback(app->swapchain.window, &glfw_framebuffer_size_callback);
	// Prepare imgui for being used
	app->imgui = init_imgui(app->swapchain.window);
	
	// Load and create everything else
	application_updates_t update = { .startup = VK_TRUE };
	if (update_application(app, &update)) {
		destroy_application(app);
		return 1;
	}
	return 0;
}


//!	Checks if it is time to complete an experiment and to prepare the next one
//! and updates settings accordingly
void advance_experiments(screenshot_t* screenshot, application_updates_t* updates, experiment_list_t* list, scene_specification_t* scene, render_settings_t* render_settings) {
	++list->frame_index;
	if (list->next > list->count) {
		// Experiments are not running
		list->state = experiment_state_rendering;
		return;
	}
	if (list->state == experiment_state_new_experiment) {
		// Define when this experiment will end (offsets in seconds and in
		// frames)
		list->next_setup_time = glfwGetTime() + 1.0;
		list->next_setup_frame = list->frame_index + 110;
		list->state = experiment_state_rendering;
	}
	else if (list->state == experiment_state_screenshot_frame_1) {
		// We took a screenshot just now. Either we need to end all experiments
		if (list->next >= list->count) {
			list->state = experiment_state_rendering;
			list->experiment = NULL;
			list->next = list->count + 1;
			return;
		}
		// Or prepare the next one
		list->experiment = &list->experiments[list->next];
		// Adjust the resolution as needed
		updates->window_width = list->experiment->width;
		updates->window_height = list->experiment->height;
		// Prepare the new scene
		if (strcmp(scene->file_path, g_scene_paths[list->experiment->scene_index][1]) != 0) {
			scene->file_path = copy_string(g_scene_paths[list->experiment->scene_index][1]);
			scene->texture_path = copy_string(g_scene_paths[list->experiment->scene_index][2]);
			updates->reload_scene = VK_TRUE;
		}
		// Prepare camera and lights
		if (list->experiment->quick_save_path)
			scene->quick_save_path = copy_string(list->experiment->quick_save_path);
		else
			scene->quick_save_path = copy_string(g_scene_paths[list->experiment->scene_index][3]);
		updates->quick_load = VK_TRUE;
		// Ensure that render settings are applied properly
		if (render_settings->v_sync != list->experiment->render_settings.v_sync)
			updates->recreate_swapchain = VK_TRUE;
		if (render_settings->noise_type != list->experiment->render_settings.noise_type)
			updates->regenerate_noise = VK_TRUE;
		updates->change_shading = VK_TRUE;
		(*render_settings) = list->experiment->render_settings;
		// Proceed
		list->state = experiment_state_new_experiment;
		++list->next;
	}
	else if (list->state == experiment_state_screenshot_frame_0) {
		// Taking a screenshot may take two frames, so we have two states for
		// that
		list->state = experiment_state_screenshot_frame_1;
	}
	else if (list->state == experiment_state_rendering && list->next_setup_time <= glfwGetTime() && list->next_setup_frame <= list->frame_index) {
		// Take a screenshot for the current experiment (if any)
		if (list->experiment) {
			char* full_path = format_float(list->experiment->screenshot_path, get_frame_time() * 1.0e3f);
			if (list->experiment->use_hdr)
				take_screenshot(screenshot, NULL, NULL, full_path);
			else
				take_screenshot(screenshot, full_path, NULL, NULL);
			free(full_path);
		}
		// End the current experiment
		list->state = experiment_state_screenshot_frame_0;
	}
}


void glfw_framebuffer_size_callback(GLFWwindow* window, int width, int height) {
	application_t* app = g_glfw_application;
	swapchain_t* swapchain = app ? &app->swapchain : NULL;
	if (swapchain) {
	    // Query the new framebuffer size and do an early out if that is the
	    // swapchain size already
        int framebuffer_width = 0, framebuffer_height = 0;
        glfwGetFramebufferSize(swapchain->window, &framebuffer_width, &framebuffer_height);
        if (framebuffer_width == (int) swapchain->extent.width && framebuffer_height == (int) swapchain->extent.height)
            return;
        // Implement the update
		application_updates_t updates = {VK_FALSE};
		updates.recreate_swapchain = VK_TRUE;
		if (update_application(app, &updates)) {
			printf("Swapchain resize failed.\n");
			glfwSetWindowShouldClose(window, 1);
			return;
		}
	}
}


/*! Given a key code such as GLFW_KEY_F5, this function returns whether this
	key is currently pressed but was not pressed when this function was last
	invoked for this key (or this function was not invoked for this key 
	yet).*/
VkBool32 key_pressed(GLFWwindow* window, int key) {
	if (key < 0 || key >= GLFW_KEY_LAST)
		return VK_FALSE;
	static int key_state[GLFW_KEY_LAST + 1] = {GLFW_RELEASE};
	int current_state = glfwGetKey(window, key);
	VkBool32 result = (current_state == GLFW_PRESS && key_state[key] == GLFW_RELEASE);
	key_state[key] = current_state;
	return result;
}


/*! Implements user input and scene updates. Invoke this once per frame.
	\return 0 if the application should keep running, 1 if it needs to end.*/
int wait_for_frame_slot(application_t* app);

int handle_frame_input(application_t* app) {
	record_frame_time();
	// Define the user interface for the current frame
	application_updates_t updates = { VK_FALSE };
	specify_user_interface(&updates, app, get_frame_time());
	// Pressing escape ends the application
	GLFWwindow* window = app->swapchain.window;
	if (key_pressed(window, GLFW_KEY_ESCAPE)) {
		printf("Escape pressed. Shutting down.\n");
		return 1;
	}
	// Reload shaders on request
	if (key_pressed(window, GLFW_KEY_F5)) {
		printf("Reloading all shaders.\n");
		updates.reload_shaders = VK_TRUE;
	}
	// Quick save and quick load
	if (key_pressed(window, GLFW_KEY_F3)) {
		printf("Quick save.\n");
		updates.quick_save = VK_TRUE;
	}
	if (key_pressed(window, GLFW_KEY_F4)) {
		printf("Quick load.\n");
		updates.quick_load = VK_TRUE;
	}
	// Take a screenshot
	if (key_pressed(app->swapchain.window, GLFW_KEY_F10) || key_pressed(app->swapchain.window, GLFW_KEY_F12))
		take_screenshot(&app->screenshot, "data/screenshot.png", "data/screenshot.jpg", NULL);
	// Toggle the user interface
	app->render_settings.show_gui ^= key_pressed(window, GLFW_KEY_F1);
	// Toggle v-sync
	if (key_pressed(window, GLFW_KEY_F2)) {
		app->render_settings.v_sync ^= 1;
		updates.recreate_swapchain = VK_TRUE;
	}
	// If things went badly in the previous frame, we may want to resize the
	// swapchain
	if (app->frame_queue.recreate_swapchain) {
		app->frame_queue.recreate_swapchain = VK_FALSE;
		updates.recreate_swapchain = VK_TRUE;
	}
	// Cycle through experiments (if they are ongoing)
	advance_experiments(&app->screenshot, &updates, &app->experiment_list, &app->scene_specification, &app->render_settings);
	// Handle updates
	if (update_application(app, &updates)) {
		printf("Failed to apply changed settings. Shutting down.\n");
		return 1;
	}
	// Update the camera, once the frame slot is free so that the camera is sampled close to rendering
	if (wait_for_frame_slot(app)) {
		return 1;
	}
	control_camera(&app->scene_specification.camera, app->swapchain.window);
	return 0;
}


//! Writes constants matching the current state of the application to the given
//! memory location
void write_constants(void* data, application_t* app) {
	const scene_t* scene = &app->scene;
	const first_person_camera_t* camera = &app->scene_specification.camera;
	double cursor_position[2];
	glfwGetCursorPos(app->swapchain.window, &cursor_position[0], &cursor_position[1]);
	per_frame_constants_t constants = {
		.mesh_dequantization_factor = {scene->mesh.dequantization_factor[0], scene->mesh.dequantization_factor[1], scene->mesh.dequantization_factor[2]},
		.mesh_dequantization_summand = {scene->mesh.dequantization_summand[0], scene->mesh.dequantization_summand[1], scene->mesh.dequantization_summand[2]},
		.camera_position_world_space = {camera->position_world_space[0], camera->position_world_space[1], camera->position_world_space[2]},
		.mis_visibility_estimate = app->render_settings.mis_visibility_estimate,
		.viewport_size = g_render_extent,
		.cursor_position = { (int32_t) cursor_position[0], (int32_t) cursor_position[1] },
		.ltc_constants = app->ltc_table.constants,
		.error_factor = powf(10.0f, -app->render_settings.error_min_exponent),
		.exposure_factor = app->render_settings.exposure_factor,
		.roughness_factor = app->render_settings.roughness_factor,
		.frame_bits = app->screenshot.frame_bits,
	};
	set_noise_constants(constants.noise_resolution_mask, &constants.noise_texture_index_mask, constants.noise_random_numbers, &app->noise_table, app->render_settings.animate_noise && (app->screenshot.frame_bits == 0));
	get_world_to_projection_space(constants.world_to_projection_space, camera, get_aspect_ratio(&app->swapchain));
	// Unjittered and previous transforms for motion vectors; jitter for DLSS
	memcpy(constants.unjittered_world_to_projection_space, constants.world_to_projection_space, sizeof(constants.world_to_projection_space));
	if (g_have_previous_matrix) {
		memcpy(constants.previous_world_to_projection_space, g_previous_unjittered_world_to_projection, sizeof(constants.world_to_projection_space));
	}
	else {
		memcpy(constants.previous_world_to_projection_space, constants.world_to_projection_space, sizeof(constants.world_to_projection_space));
	}
	memcpy(g_previous_unjittered_world_to_projection, constants.world_to_projection_space, sizeof(constants.world_to_projection_space));
	g_have_previous_matrix = VK_TRUE;
	float jitter_ndc[2] = {0.0f, 0.0f};
	if ((g_dlss && (dlss_requested() || getenv("FORCE_JITTER"))) || g_jitter_plain) {
		// 8 * (upscale factor)^2 phases, centered on the pixel
		float jitter_scale = g_dlss ? g_render_scale : 1.0f;
		uint32_t phases = (uint32_t) ceilf(8.0f / (jitter_scale * jitter_scale));
		uint32_t phase = (g_jitter_fixed >= 0) ? (uint32_t) g_jitter_fixed + 1 : ((g_dlss_frame + g_jitter_offset) % phases) + 1;
		g_dlss_jitter[0] = (halton(phase, 2) - 0.5f) * (float) g_dlss_jitter_sign_x;
		g_dlss_jitter[1] = (halton(phase, 3) - 0.5f) * (float) g_dlss_jitter_sign_y;
		jitter_ndc[0] = 2.0f * g_dlss_jitter[0] / (float) g_render_extent.width;
		jitter_ndc[1] = 2.0f * g_dlss_jitter[1] / (float) g_render_extent.height;
		// Shift the projected position by the jitter: clip.xy += jitter * clip.w
		for (uint32_t k = 0; k != 4; ++k) {
			constants.world_to_projection_space[0][k] += jitter_ndc[0] * constants.world_to_projection_space[3][k];
			constants.world_to_projection_space[1][k] += jitter_ndc[1] * constants.world_to_projection_space[3][k];
		}
	}
	// Construct the transform that produces ray directions from pixel
	// coordinates
	float viewport_transform[4];
	viewport_transform[0] = 2.0f / g_render_extent.width;
	viewport_transform[1] = 2.0f / g_render_extent.height;
	// A jittered sample at pixel center p sees what the unjittered camera sees at p - jitter
	viewport_transform[2] = 0.5f * viewport_transform[0] - 1.0f - jitter_ndc[0];
	viewport_transform[3] = 0.5f * viewport_transform[1] - 1.0f - jitter_ndc[1];
	float projection_to_world_space_no_translation[4][4];
	float world_to_projection_space_no_translation[4][4];
	memcpy(world_to_projection_space_no_translation, constants.unjittered_world_to_projection_space, sizeof(world_to_projection_space_no_translation));
	world_to_projection_space_no_translation[0][3] = 0.0f;
	world_to_projection_space_no_translation[1][3] = 0.0f;
	world_to_projection_space_no_translation[2][3] = 0.0f;
	matrix_inverse(projection_to_world_space_no_translation, world_to_projection_space_no_translation);
	float pixel_to_ray_direction_projection_space[4][3] = {
		{viewport_transform[0], 0.0f,	viewport_transform[2]},
		{0.0f, viewport_transform[1],	viewport_transform[3]},
		{0.0f,					0.0f,	1.0f},
		{0.0f,					0.0f,	1.0f},
	};
	for (uint32_t i = 0; i != 3; ++i)
		for (uint32_t j = 0; j != 3; ++j)
			for (uint32_t k = 0; k != 4; ++k)
				constants.pixel_to_ray_direction_world_space[i][j] += projection_to_world_space_no_translation[i][k] * pixel_to_ray_direction_projection_space[k][j];
	memcpy(data, &constants, sizeof(constants));
	size_t offset = sizeof(per_frame_constants_t);
	// Write polygonal lights
	uint32_t max_vertex_count = get_max_polygonal_light_vertex_count(&app->scene_specification);
	for (uint32_t i = 0; i != app->scene_specification.polygonal_light_count; ++i) {
		polygonal_light_t* light = &app->scene_specification.polygonal_lights[i];
		// Ensure that redundant attributes (including the texture index) are
		// up to date
		update_polygonal_light(light);
		create_and_assign_light_textures(NULL, &app->device, &app->scene_specification);
		// Write fixed-size data
		memcpy(((char*) data) + offset, light, POLYGONAL_LIGHT_FIXED_CONSTANT_BUFFER_SIZE);
		offset += POLYGONAL_LIGHT_FIXED_CONSTANT_BUFFER_SIZE;
		// Write vertices
		float* vertex_data[2] = { light->vertices_plane_space, light->vertices_world_space };
		for (uint32_t j = 0; j != 2; ++j) {
			memcpy(((char*) data) + offset, vertex_data[j], sizeof(float) * 4 * light->vertex_count);
			if (light->vertex_count < max_vertex_count)
				// Repeat the first vertex
				memcpy(((char*) data) + offset + sizeof(float) * 4 * light->vertex_count, vertex_data[j], sizeof(float) * 4);
			offset += sizeof(float) * 4 * max_vertex_count;
		}
		// Write fan areas, repeating the last entry at the end
		memcpy(((char*) data) + offset, light->fan_areas, sizeof(float) * 4 * (light->vertex_count - 2));
		offset += sizeof(float) * 4 * (light->vertex_count - 2);
		for (uint32_t i = light->vertex_count; i != max_vertex_count; ++i) {
			memcpy(((char*) data) + offset, light->fan_areas + sizeof(float) * 4 * (light->vertex_count - 3), sizeof(float) * 4);
			offset += sizeof(float) * 4;
		}
	}
}


/*! Renders a frame for the current state of the scene.
	\note This function mostly takes care of synchronization and submits
		previously created command buffers for rendering.
	\see record_render_frame_commands()
	\return 0 if the application should keep running, 1 if something went
		terribly wrong and it has to end.*/
//! Per-frame CPU timeline (FRAME_LOG=path): entry (the camera was sampled just before), after acquire, after the fence wait and after
//! present, in seconds of CLOCK_MONOTONIC.
static FILE* g_frame_log = NULL;
static int g_frame_log_checked = 0;
static double frame_log_now(void) {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double) ts.tv_sec + 1.0e-9 * (double) ts.tv_nsec;
}

//! Waits for a fence without resetting it. \return 0 on success.
static int wait_fence(application_t* app, VkFence fence) {
	VkResult fence_result;
	do {
		fence_result = vkWaitForFences(app->device.device, 1, &fence, VK_TRUE, 100000000);
	} while (fence_result == VK_TIMEOUT);
	if (fence_result != VK_SUCCESS) {
		printf("Failed to wait for rendering of a frame to finish.\n");
		return 1;
	}
	return 0;
}

/*! Waits until the synchronization objects that the next render_frame() uses are no longer used by a frame in flight. Called before
	the camera is updated, so that the camera is sampled as late as possible (with FRAMES_IN_FLIGHT=1, right before the frame is
	rendered). \return 0 on success.*/
int wait_for_frame_slot(application_t* app) {
	frame_queue_t* queue = &app->frame_queue;
	if (!queue->syncs) {
		return 0;
	}
	return wait_fence(app, queue->syncs[(queue->sync_index + 1) % queue->sync_count].in_flight);
}

int render_frame(application_t* app) {
	if (!g_frame_log_checked) {
		g_frame_log_checked = 1;
		if (getenv("FRAME_LOG")) {
			g_frame_log = fopen(getenv("FRAME_LOG"), "w");
			if (g_frame_log) fprintf(g_frame_log, "frame,t_entry,t_acquired,t_fence,t_recorded,t_submitted,t_present,image\n");
		}
	}
	double t_entry = frame_log_now();
	// Get synchronization objects and wait until the frame that used them last has finished (the slot was already waited for by
	// wait_for_frame_slot() before the camera was updated, then this wait returns immediately)
	frame_queue_t* queue = &app->frame_queue;
	if (wait_for_frame_slot(app)) {
		return 1;
	}
	queue->sync_index = (queue->sync_index + 1) % queue->sync_count;
	frame_sync_t* sync = &queue->syncs[queue->sync_index];
	// Acquire the next swapchain image. The semaphore is unused: the submission that waited for it has finished.
	uint32_t swapchain_index;
	if (vkAcquireNextImageKHR(app->device.device, app->swapchain.swapchain, UINT64_MAX, sync->image_acquired, NULL, &swapchain_index)) {
		printf("Failed to acquire the next image from the swapchain.\n");
		return 1;
	}
	double t_acquired = frame_log_now();
	frame_workload_t* workload = &queue->workloads[swapchain_index];
	// Perform GPU-CPU synchronization to be sure that resources that we are
	// going to overwrite now are no longer used for rendering
	if (workload->used && workload->last_fence != sync->in_flight) {
		if (wait_fence(app, workload->last_fence)) {
			return 1;
		}
	}
	if (vkResetFences(app->device.device, 1, &sync->in_flight)) {
		printf("Failed to reset a fence for reuse in upcoming frames.\n");
		return 1;
	}
	workload->last_fence = sync->in_flight;
	double t_fence = frame_log_now();
	if (gpu_timing_enabled() && workload->used) {
		collect_gpu_timing(&app->device, swapchain_index);
	}
	workload->used = VK_TRUE;
	// Update the constant buffer
	write_constants((char*) app->constant_buffers.data + app->constant_buffers.buffers.buffers[swapchain_index].offset, app);
	VkMappedMemoryRange constant_range = {
		.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
		.memory = app->constant_buffers.buffers.memory,
		.size = get_mapped_memory_range_size(&app->device, &app->constant_buffers.buffers, swapchain_index),
		.offset = app->constant_buffers.buffers.buffers[swapchain_index].offset
	};
	vkFlushMappedMemoryRanges(app->device.device, 1, &constant_range);
	// Record the command buffer for rendering
	if (record_render_frame_commands(workload->command_buffer, app, swapchain_index)) {
		printf("Failed to record a command buffer for rendering the scene.\n");
		return 1;
	}
	double t_recorded = frame_log_now();
	// Queue the command buffer for rendering
	VkPipelineStageFlags destination_stage_masks[] = {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT};
	VkSubmitInfo render_submit_info = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &workload->command_buffer,
		.waitSemaphoreCount = 1,
		.pWaitSemaphores = &sync->image_acquired,
		.pWaitDstStageMask = destination_stage_masks,
		.signalSemaphoreCount = 1,
		.pSignalSemaphores = &workload->render_finished,
	};
	if (vkQueueSubmit(app->device.queue, 1, &render_submit_info, sync->in_flight)) {
		printf("Failed to submit the command buffer for rendering a frame to the queue.\n");
		return 1;
	}
	double t_submitted = frame_log_now();
	// Take a screenshot if requested
	implement_screenshot(&app->screenshot, &app->swapchain, &app->device, swapchain_index);
	// Present the image in the window
	VkPresentInfoKHR present_info = {
		.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
		.swapchainCount = 1,
		.pSwapchains = &app->swapchain.swapchain,
		.pImageIndices = &swapchain_index,
		.waitSemaphoreCount = 1,
		.pWaitSemaphores = &workload->render_finished,
	};
	VkResult present_result;
	if (present_result = vkQueuePresentKHR(app->device.queue, &present_info)) {
		printf("Failed to present the rendered frame to the window. Error code %d. Attempting a swapchain resize.\n", present_result);
		app->frame_queue.recreate_swapchain = VK_TRUE;
	}
	if (g_frame_log) {
		fprintf(g_frame_log, "%u,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%u\n", g_dlss_frame, t_entry, t_acquired, t_fence, t_recorded, t_submitted, frame_log_now(), swapchain_index);
	}
	++g_dlss_frame;
	return 0;
}


//! State for deterministic, scripted benchmarking. Controlled by environment
//! variables RENDER_FRAMES (exit after exactly N frames), CAMERA_PATH
//! (slow_translate, fast_pan, stop_and_go, back_strafe, fast_strafe or mixed) and DUMP_FRAMES_DIR
//! (write every frame losslessly to frame_%05d.png there). The camera pose is
//! a pure function of the frame index.
typedef struct scripted_run_s {
	int active;
	uint32_t frame;
	uint32_t max_frames;
	uint32_t seed;
	//! Sub-frames averaged into each output frame (ACCUM_SUBFRAMES)
	uint32_t sub;
	uint32_t subframes;
	//! With ACCUM_JITTER=1, sub-frame s uses Halton phase (frame + 5 (s + 1)) % phases
	int accum_jitter;
	char path_name[32];
	char dump_dir[1024];
	first_person_camera_t base;
} scripted_run_t;

//! Distance in meters moved after the given number of frames of a segment
static float scripted_distance(const char* name, uint32_t frame_in_segment) {
	const float slow_speed = 0.01f;
	if (strcmp(name, "stop_and_go") == 0) {
		return slow_speed * 5.0f * ((frame_in_segment / 60) * 30 + (frame_in_segment % 60 < 30 ? frame_in_segment % 60 : 30));
	}
	return slow_speed * (float) frame_in_segment;
}

//! Sets the camera for the given frame index relative to the base pose
static void scripted_camera(first_person_camera_t* camera, const scripted_run_t* run, uint32_t frame) {
	*camera = run->base;
	const char* name = run->path_name;
	float distance = 0.0f;
	float lateral = 0.0f;
	float pan = 0.0f;
	if (strcmp(name, "slow_translate") == 0 || strcmp(name, "stop_and_go") == 0) {
		distance = scripted_distance(name, frame);
	}
	else if (strcmp(name, "fast_pan") == 0) {
		pan = 0.03f * (float) frame;
	}
	else if (strcmp(name, "fast_strafe") == 0) {
		// Strafe left and right quickly (large parallax between the window mullions and the background)
		lateral = 1.2f * sinf(0.25f * (float) frame);
	}
	else if (strcmp(name, "back_strafe") == 0) {
		// Walk backwards while strafing left and right (exposes view dependent reflections on the floor)
		distance = 0.025f * (float) frame;
		lateral = 0.6f * sinf(0.12f * (float) frame);
	}
	else if (strcmp(name, "mixed") == 0) {
		// 200-frame segments: slow translate, fast pan, stop-and-go, repeating
		uint32_t segment = frame / 200;
		uint32_t frame_in_segment = frame % 200;
		for (uint32_t i = 0; i < segment; ++i) {
			if (i % 3 == 0) {
				distance += scripted_distance("slow_translate", 200);
			}
			else if (i % 3 == 1) {
				pan += 0.03f * 200.0f;
			}
			else {
				distance += scripted_distance("stop_and_go", 200);
			}
		}
		if (segment % 3 == 0) {
			distance += scripted_distance("slow_translate", frame_in_segment);
		}
		else if (segment % 3 == 1) {
			pan += 0.03f * (float) frame_in_segment;
		}
		else {
			distance += scripted_distance("stop_and_go", frame_in_segment);
		}
	}
	// PATH_SCALE shortens the translation distance for small scenes (the stop-and-go path moves 4 m, which leaves the living room)
	if (getenv("PATH_SCALE")) {
		distance *= (float) atof(getenv("PATH_SCALE"));
	}
	// Translate along the camera's horizontal forward direction at frame 0
	float base_rotation_z = run->base.rotation_z;
	if (getenv("PATH_SCALE")) {
		lateral *= (float) atof(getenv("PATH_SCALE"));
	}
	camera->position_world_space[0] += distance * -sinf(base_rotation_z) + lateral * cosf(base_rotation_z);
	camera->position_world_space[1] += distance * cosf(base_rotation_z) + lateral * sinf(base_rotation_z);
	camera->rotation_z += pan;
}


int main(int argc, char** argv) {
	// Parse settings, e.g. which experiment should be shown
	int experiment = -1;
	bool_override_t v_sync_override = bool_override_none;
	bool_override_t gui_override = bool_override_none;
	for (int i = 1; i < argc; ++i) {
		const char* arg = argv[i];
		if (arg[0] == '-' && arg[1] == 'e') sscanf(arg + 2, "%d", &experiment);
		if (strcmp(arg, "-no_v_sync") == 0) v_sync_override = bool_override_false;
		if (strcmp(arg, "-v_sync") == 0) v_sync_override = bool_override_true;
		if (strcmp(arg, "-no_gui") == 0) gui_override = bool_override_false;
		if (strcmp(arg, "-gui") == 0) gui_override = bool_override_true;
	}
	// Start the application
	application_t app;
	if (startup_application(&app, experiment, v_sync_override)) {
		printf("Application startup has failed.\n");
		return 1;
	}
	if (gui_override != bool_override_none) app.render_settings.show_gui = gui_override;
	scripted_run_t run = {0};
	const char* env_frames = getenv("RENDER_FRAMES");
	if (env_frames && atoi(env_frames) > 0) {
		run.active = 1;
		run.max_frames = (uint32_t) atoi(env_frames);
		const char* cp = getenv("CAMERA_PATH");
		snprintf(run.path_name, sizeof(run.path_name), "%s", cp ? cp : "mixed");
		const char* dd = getenv("DUMP_FRAMES_DIR");
		snprintf(run.dump_dir, sizeof(run.dump_dir), "%s", dd ? dd : "");
		const char* ns = getenv("NOISE_SEED");
		run.seed = ns ? (uint32_t) atoi(ns) : 0;
		// Animate the noise so that it is a deterministic function of NOISE_SEED and the frame index (as in
		// real-time applications). With static noise, all methods would share one fixed screen-space pattern, which
		// favors methods that render on the same pixel grid as the reference. NOISE_ANIMATE=0 restores static noise.
		const char* noise_animate = getenv("NOISE_ANIMATE");
		app.render_settings.animate_noise = (noise_animate && atoi(noise_animate) == 0) ? VK_FALSE : VK_TRUE;
		run.base = app.scene_specification.camera;
		run.base.rotate_camera = 0;
		// Fast dumps: low (still lossless) PNG compression, encoded on worker threads
		stbi_write_png_compression_level = 1;
		g_async_png = VK_TRUE;
		run.subframes = getenv("ACCUM_SUBFRAMES") ? (uint32_t) atoi(getenv("ACCUM_SUBFRAMES")) : 1;
		if (run.subframes < 1) {
			run.subframes = 1;
		}
		g_accum_subframes = run.subframes;
		run.accum_jitter = getenv("ACCUM_JITTER") ? atoi(getenv("ACCUM_JITTER")) : 0;
	}
	// Main loop
	while (!glfwWindowShouldClose(app.swapchain.window)) {
		glfwPollEvents();
		// Check whether the window is minimized
		if (app.swapchain.swapchain) {
			if (handle_frame_input(&app)) break;
			if (run.active) {
				if (run.frame >= run.max_frames) {
					break;
				}
				scripted_camera(&app.scene_specification.camera, &run, run.frame);
				// Fixed noise seed: noise is a pure function of NOISE_SEED and the frame index, identical across methods.
				// With ACCUM_SUBFRAMES, sub-frame s uses the seed a separate run with NOISE_SEED = seed + 1000 (s + 1) would.
				app.noise_table.random_seed = run.seed + run.frame + (run.subframes > 1 ? 1000u * (run.sub + 1u) : 0u);
				if (run.subframes > 1 && run.accum_jitter) {
					uint32_t phases = (uint32_t) ceilf(8.0f / (g_render_scale * g_render_scale));
					if (!g_dlss) {
						phases = 8;
					}
					g_jitter_fixed = (int) ((run.frame + 5u * (run.sub + 1u)) % phases);
				}
				if (run.dump_dir[0]) {
					char png_path[1100];
					snprintf(png_path, sizeof(png_path), "%s/frame_%05u.png", run.dump_dir, run.frame);
					take_screenshot(&app.screenshot, png_path, NULL, NULL);
				}
			}
			if (render_frame(&app)) break;
			if (run.active && g_vrs && getenv("VRS_LOG")) {
				vkDeviceWaitIdle(app.device.device);
				log_vrs_statistics(run.frame);
			}
			if (run.active && ++run.sub >= run.subframes) {
				run.sub = 0;
				++run.frame;
			}
		}
	}
	flush_png_writes();
	if (getenv("SCREENSHOT_PROFILE")) {
		printf("screenshot time (s): create staging %.2f, grab+convert %.2f, store/accumulate %.2f, destroy %.2f\n", g_prof[0], g_prof[1], g_prof[2], g_prof[3]);
	}
	print_gpu_timing();
	// Clean up
	destroy_application(&app);
	return 0;
}
