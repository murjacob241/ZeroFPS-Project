struct Particle {
    position: vec4<f32>,
    previous: vec4<f32>,
    rest: vec4<f32>,
    contact: vec4<f32>,
    bounce: vec4<f32>,
}
struct Binding { indices: vec4<u32>, weights: vec4<f32> }
struct Vertex {
    position: vec4<f32>,
    normal: vec4<f32>,
    uv_color_rg: vec4<f32>,
    color_ba_base_rg: vec4<f32>,
    base_ba_material: vec4<f32>,
    object_translation: vec4<f32>,
    object_rotation: vec4<f32>,
    object_scale: vec4<f32>,
}
@group(0) @binding(0) var<storage, read> particles: array<Particle>;
@group(0) @binding(1) var<storage, read> weights: array<Binding>;
@group(0) @binding(2) var<storage, read> rest_vertices: array<Vertex>;
@group(0) @binding(3) var<storage, read_write> output_vertices: array<Vertex>;

fn displaced(vertex: Vertex) -> vec3<f32> {
    let index = u32(vertex.position.w);
    if index >= arrayLength(&weights) { return vertex.position.xyz; }
    let skin_binding = weights[index];
    var position = vertex.position.xyz;
    for (var i = 0u; i < 4u; i++) {
        let p = particles[skin_binding.indices[i]];
        position += (p.position.xyz - p.rest.xyz) * skin_binding.weights[i];
    }
    return position;
}
fn remap_normal(normal: vec3<f32>, rest_normal: vec3<f32>, moved_normal: vec3<f32>) -> vec3<f32> {
    let c = dot(rest_normal, moved_normal);
    if c < -0.999 { return moved_normal; }
    let v = cross(rest_normal, moved_normal);
    let tangent = cross(v, normal);
    return normalize(normal + tangent + cross(v, tangent) / (1.0 + c));
}
@compute @workgroup_size(64)
fn skin(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x * 3u;
    if i + 2u >= arrayLength(&rest_vertices) { return; }
    var a = rest_vertices[i];
    var b = rest_vertices[i + 1u];
    var c = rest_vertices[i + 2u];
    let pa = displaced(a);
    let pb = displaced(b);
    let pc = displaced(c);
    let old = cross(b.position.xyz - a.position.xyz, c.position.xyz - a.position.xyz);
    let new_normal = cross(pb - pa, pc - pa);
    if length(old) > 1e-10 && length(new_normal) > 1e-10 {
        let rest_normal = normalize(old);
        let moved_normal = normalize(new_normal);
        a.normal = vec4<f32>(remap_normal(a.normal.xyz, rest_normal, moved_normal), 0.0);
        b.normal = vec4<f32>(remap_normal(b.normal.xyz, rest_normal, moved_normal), 0.0);
        c.normal = vec4<f32>(remap_normal(c.normal.xyz, rest_normal, moved_normal), 0.0);
    }
    a.position = vec4<f32>(pa,1.0);
    b.position = vec4<f32>(pb,1.0);
    c.position = vec4<f32>(pc,1.0);
    output_vertices[i] = a;
    output_vertices[i + 1u] = b;
    output_vertices[i + 2u] = c;
}
