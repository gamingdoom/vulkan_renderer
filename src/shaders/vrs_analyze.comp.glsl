#version 460
#extension GL_EXT_samplerless_texture_functions : require

// Content-adaptive shading rate selection. One workgroup per 16x16 shading rate tile analyzes the previous frame in the
// tile and a margin of 8 pixels around it (so that details just outside of the tile still ask for fine shading, as the
// camera keeps moving). The luminance of the display-referred (encoded) image is averaged over 4x4 pixel blocks, which
// suppresses the per-pixel noise of the stochastic shading, and the spread of the block means decides the rate:
//   spread > fine_threshold   -> 1x1 (full rate)
//   spread > medium_threshold -> 2x2
//   otherwise                 -> 4x4
layout (local_size_x = 16, local_size_y = 16) in;
layout (binding = 0) uniform texture2D g_previous_frame;
layout (binding = 1, r8ui) uniform writeonly uimage2D g_rates;
layout (binding = 2) buffer Statistics {
	// Cumulative number of shader invocations in units of 1/256 of a 16x16 tile, over all frames
	uint invocation_units;
	uint tile_count;
	float fine_threshold;
	float medium_threshold;
} g_statistics;

shared float g_luminance_2x2[16][16];
shared float g_block_means[8][8];

float luminance_at(ivec2 pixel, ivec2 size) {
	pixel = clamp(pixel, ivec2(0), size - 1);
	vec3 color = texelFetch(g_previous_frame, pixel, 0).rgb;
	return dot(color, vec3(0.2126f, 0.7152f, 0.0722f));
}

void main() {
	ivec2 size = textureSize(g_previous_frame, 0);
	ivec2 tile = ivec2(gl_WorkGroupID.xy);
	ivec2 thread = ivec2(gl_LocalInvocationID.xy);
	// The 32x32 pixel region around the tile; each thread averages a 2x2 group
	ivec2 base = tile * 16 - 8 + thread * 2;
	float sum = luminance_at(base, size) + luminance_at(base + ivec2(1, 0), size)
		+ luminance_at(base + ivec2(0, 1), size) + luminance_at(base + ivec2(1, 1), size);
	g_luminance_2x2[thread.y][thread.x] = 0.25f * sum;
	barrier();
	if (thread.x < 8 && thread.y < 8) {
		ivec2 source = thread * 2;
		g_block_means[thread.y][thread.x] = 0.25f * (g_luminance_2x2[source.y][source.x] + g_luminance_2x2[source.y][source.x + 1]
			+ g_luminance_2x2[source.y + 1][source.x] + g_luminance_2x2[source.y + 1][source.x + 1]);
	}
	barrier();
	if (thread.x == 0 && thread.y == 0) {
		float low = 1.0e10f;
		float high = -1.0e10f;
		for (int y = 0; y != 8; ++y) {
			for (int x = 0; x != 8; ++x) {
				low = min(low, g_block_means[y][x]);
				high = max(high, g_block_means[y][x]);
			}
		}
		float spread = high - low;
		uint rate = 10u;
		uint units = 16u;
		if (spread > g_statistics.fine_threshold) {
			rate = 0u;
			units = 256u;
		} else if (spread > g_statistics.medium_threshold) {
			rate = 5u;
			units = 64u;
		}
		imageStore(g_rates, tile, uvec4(rate));
		atomicAdd(g_statistics.invocation_units, units);
		atomicAdd(g_statistics.tile_count, 1u);
	}
}
