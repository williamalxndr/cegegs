#version 330 core

uniform usampler3D volume_texture;
uniform usampler3D brick_texture;
uniform usampler3D subbrick_texture;
uniform ivec3 volume_shape;
uniform int brick_size;
uniform vec3 ray_direction;
uniform vec3 camera_right;
uniform vec3 camera_down;
uniform float pixel_count;
uniform float view_width;
uniform float opacity;
uniform uint transparent_value;
uniform vec3 material_color;
uniform int method;

out vec4 result;

void main() {
    result = vec4(0.0);
    if (opacity == 0.0) {
        return;
    }

    // Work in NumPy's (z, y, x) order. Reverse indices when fetching textures.
    vec2 offset = (gl_FragCoord.xy / pixel_count - 0.5) * view_width;
    vec3 shape = vec3(volume_shape);
    vec3 origin = shape * 0.5 + offset.x * camera_right + offset.y * camera_down;
    float entry = -1e30;
    float exit = 1e30;
    int entry_axis = 0;
    for (int axis = 0; axis < 3; ++axis) {
        float direction = ray_direction[axis];
        if (abs(direction) < 1e-12) {
            if (origin[axis] < 0.0 || origin[axis] >= shape[axis]) {
                return;
            }
            continue;
        }
        float a = -origin[axis] / direction;
        float b = (shape[axis] - origin[axis]) / direction;
        float near = min(a, b);
        if (near > entry) {
            entry = near;
            entry_axis = axis;
        }
        exit = min(exit, max(a, b));
    }
    if (exit <= entry) {
        return;
    }

    int limit = int(ceil(exit - entry));
    float step_size = (exit - entry) / float(limit);
    float accumulated = 0.0;
    float first_visible = 1e30;
    int samples = 0;
#ifdef COUNT_FETCHES
    int parent_reads = 0;
    int child_reads = 0;
#endif
    for (int index = 0; index < limit;) {
        float t = entry + (float(index) + 0.5) * step_size;
        vec3 point = origin + t * ray_direction;
        ivec3 voxel = clamp(ivec3(point), ivec3(0), volume_shape - 1);
        int advance = 1;
        bool visible = true;
        if (method != 0) {
#ifdef COUNT_FETCHES
            ++parent_reads;
#endif
            int size = brick_size;
            ivec3 brick = voxel / size;
            uvec2 bounds = texelFetch(brick_texture, brick.zyx, 0).rg;
            if (method == 3 && bounds.x != bounds.y) {
#ifdef COUNT_FETCHES
                ++child_reads;
#endif
                size = brick_size / 2;
                brick = voxel / size;
                bounds = texelFetch(subbrick_texture, brick.zyx, 0).rg;
            }
            visible = transparent_value == 0u ? bounds.y != 0u : bounds.x != 255u;
            if (!visible || (method >= 2 && bounds.x == bounds.y)) {
                ivec3 lower = brick * size;
                ivec3 upper = min(lower + size, volume_shape);
                float distance = 1e30;
                for (int axis = 0; axis < 3; ++axis) {
                    float direction = ray_direction[axis];
                    if (abs(direction) >= 1e-12) {
                        int face = direction > 0.0 ? upper[axis] : lower[axis];
                        distance = min(distance, (float(face) - point[axis]) / direction);
                    }
                }
                advance = int(clamp(ceil(distance / step_size - 1e-4), 1.0, float(limit - index)));
            }
        }
        if (visible) {
            uint value = texelFetch(volume_texture, voxel.zyx, 0).r;
            samples++;
            float strength = abs(float(value) - float(transparent_value)) / 255.0;
            float alpha = 1.0 - pow(1.0 - opacity * strength, step_size * float(advance));
            accumulated += (1.0 - accumulated) * alpha;
            if (strength > 0.0) {
                first_visible = min(first_visible, t);
            }
        }
        index += advance;
    }
#ifdef COUNT_FETCHES
    // Keep the diagnostic pass separate from all colour and timing passes.
    result = vec4(float(parent_reads), float(child_reads), 0.0, float(samples));
#else
    float face_light = vec3(0.90, 1.0, 0.72)[entry_axis];
    float depth_cue = 0.45 + 0.55 * exp(-(first_visible - entry) / (max(shape.x, max(shape.y, shape.z)) * 0.20));
    result = vec4(accumulated * face_light * depth_cue * material_color, float(samples));
#endif
}
