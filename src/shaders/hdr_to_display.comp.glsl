#version 460

// Converts the linear HDR output of DLSS (exposure already applied) to the display-referred sRGB-encoded
// image that all other methods produce: clamp, then linear -> sRGB, matching the shading pass.
layout (local_size_x = 16, local_size_y = 16) in;
layout (binding = 0, rgba16f) uniform readonly image2D g_hdr;
layout (binding = 1, rgba8) uniform writeonly image2D g_ldr;

float to_srgb(float linear_value) {
	linear_value = clamp(linear_value, 0.0f, 1.0f);
	return (linear_value <= 0.0031308f) ? (12.92f * linear_value) : (1.055f * pow(linear_value, 1.0f / 2.4f) - 0.055f);
}

void main() {
	ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pixel, imageSize(g_ldr)))) {
		return;
	}
	vec3 hdr_color = imageLoad(g_hdr, pixel).rgb;
	imageStore(g_ldr, pixel, vec4(to_srgb(hdr_color.r), to_srgb(hdr_color.g), to_srgb(hdr_color.b), 1.0f));
}
