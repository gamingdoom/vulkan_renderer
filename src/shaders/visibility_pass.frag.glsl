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


#version 460

layout (location = 0) flat in uint g_primitive_index;

layout (location = 0) out uint g_out_color;
#ifdef WRITE_MOTION_VECTORS
layout (location = 1) in vec4 g_current_clip;
layout (location = 2) in vec4 g_previous_clip;
layout (location = 1) out vec2 g_out_motion_vector;
#endif

void main() {
	g_out_color = g_primitive_index;
#ifdef WRITE_MOTION_VECTORS
	// Motion in pixels from the current to the previous position (y down)
	vec2 current_ndc = g_current_clip.xy / g_current_clip.w;
	vec2 previous_ndc = g_previous_clip.xy / g_previous_clip.w;
	g_out_motion_vector = (previous_ndc - current_ndc) * 0.5f * vec2(float(VIEWPORT_WIDTH), float(VIEWPORT_HEIGHT));
#endif
}
