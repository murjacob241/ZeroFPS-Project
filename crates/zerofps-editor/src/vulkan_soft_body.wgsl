struct Particle {
    position: vec4<f32>,
    previous: vec4<f32>,
    rest: vec4<f32>,
    contact: vec4<f32>,
    bounce: vec4<f32>,
}
struct Constraint {
    indices: vec4<u32>,
    values: vec4<f32>, // rest value, compliance scale, multiplier
}
struct Collider {
    low: vec4<f32>, // xyz bounds, restitution
    high: vec4<f32>,
    friction: vec4<f32>,
    inverse_rotation: vec4<f32>,
}
struct Parameters {
    solver: vec4<f32>, // dt, damping, inverse mass, pinned height
    compliance: vec4<f32>, // edge compliance, volume compliance, gravity, edge damping
    force: vec4<f32>, // local force per unit of painted weight
    translation: vec4<f32>,
    rotation: vec4<f32>,
    inverse_rotation: vec4<f32>,
    scale: vec4<f32>,
    inverse_scale: vec4<f32>,
    counts: vec4<u32>, // collider count, anchor enabled
}
struct Range { values: vec4<u32> } // base index, count, volume flag
@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<storage, read_write> constraints: array<Constraint>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read> colliders: array<Collider>;
@group(0) @binding(4) var<uniform> params: Parameters;
@group(0) @binding(5) var<uniform> range: Range;

fn rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return v + cross(q.xyz, v) * (2.0 * q.w) + cross(q.xyz, cross(q.xyz, v)) * 2.0;
}
fn world(p: vec3<f32>) -> vec3<f32> {
    return params.translation.xyz + rotate(params.rotation, params.scale.xyz * p);
}
fn local_vector(v: vec3<f32>) -> vec3<f32> {
    return rotate(params.inverse_rotation, v) * params.inverse_scale.xyz;
}
@compute @workgroup_size(64)
fn reset(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&particles) { return; }
    var p = particles[id.x];
    p.position = vec4<f32>(p.rest.xyz, 0.0);
    p.previous = vec4<f32>(p.rest.xyz, 0.0);
    particles[id.x] = p;
}
@compute @workgroup_size(64)
fn integrate(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&particles) { return; }
    var p = particles[id.x];
    p.contact = vec4<f32>(0.0);
    p.bounce = vec4<f32>(0.0);
    if params.counts.y != 0u && p.rest.z <= params.solver.w {
        p.position = vec4<f32>(p.rest.xyz, 0.0);
        p.previous = vec4<f32>(p.rest.xyz, 0.0);
    } else {
        let w = params.solver.z;
        let dt = params.solver.x;
        let a = local_vector(vec3<f32>(0.0, 0.0, params.compliance.z)) + params.force.xyz * weights[id.x] * w;
        let old = p.position.xyz;
        p.position = vec4<f32>(old + (old - p.previous.xyz) * (1.0 - params.solver.y) + a * (dt * dt), w);
        p.previous = vec4<f32>(old, 0.0);
    }
    particles[id.x] = p;
}
@compute @workgroup_size(64)
fn clear_lambdas(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < arrayLength(&constraints) { constraints[id.x].values.z = 0.0; }
}
@compute @workgroup_size(64)
fn solve(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= range.values.y { return; }
    // CPU-generated colors guarantee disjoint particle sets within a dispatch.
    let index = range.values.x + id.x;
    var c = constraints[index];
    let a = particles[c.indices.x].position;
    let b = particles[c.indices.y].position;
    let dt2 = params.solver.x * params.solver.x;
    if range.values.z == 0u {
        let delta = b.xyz - a.xyz;
        let l = length(delta);
        let alpha = params.compliance.x / dt2;
        let denominator = a.w + b.w + alpha;
        if l <= 1e-7 || denominator <= 1e-8 { return; }
        let change = (c.values.x - l - alpha * c.values.z) / denominator;
        let direction = delta / l;
        particles[c.indices.x].position = vec4<f32>(a.xyz - direction * (a.w * change), a.w);
        particles[c.indices.y].position = vec4<f32>(b.xyz + direction * (b.w * change), b.w);
        c.values.z += change;
    } else {
        let p2 = particles[c.indices.z].position;
        let p3 = particles[c.indices.w].position;
        let ab = b.xyz - a.xyz;
        let ac = p2.xyz - a.xyz;
        let ad = p3.xyz - a.xyz;
        let ga = -cross(p2.xyz - b.xyz, p3.xyz - b.xyz) / 6.0;
        let gb = cross(ac, ad) / 6.0;
        let gc = cross(ad, ab) / 6.0;
        let gd = cross(ab, ac) / 6.0;
        let alpha = params.compliance.y * c.values.y / dt2;
        let denominator = a.w * dot(ga, ga) + b.w * dot(gb, gb)
            + p2.w * dot(gc, gc) + p3.w * dot(gd, gd) + alpha;
        if denominator <= 1e-10 { return; }
        let volume = dot(ab, gb);
        let change = (c.values.x - volume - alpha * c.values.z) / denominator;
        particles[c.indices.x].position = vec4<f32>(a.xyz + ga * (a.w * change), a.w);
        particles[c.indices.y].position = vec4<f32>(b.xyz + gb * (b.w * change), b.w);
        particles[c.indices.z].position = vec4<f32>(p2.xyz + gc * (p2.w * change), p2.w);
        particles[c.indices.w].position = vec4<f32>(p3.xyz + gd * (p3.w * change), p3.w);
        c.values.z += change;
    }
    constraints[index] = c;
}
@compute @workgroup_size(64)
fn damp_edges(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= range.values.y { return; }
    let c = constraints[range.values.x + id.x];
    let a = particles[c.indices.x];
    let b = particles[c.indices.y];
    let delta = b.position.xyz - a.position.xyz;
    let l = length(delta);
    let mass_sum = a.position.w + b.position.w;
    if l <= 1e-7 || mass_sum <= 0.0 { return; }
    let direction = delta / l;
    let relative = dot((b.position.xyz - b.previous.xyz) - (a.position.xyz - a.previous.xyz), direction);
    let c_dt = params.compliance.w * params.solver.x;
    let impulse = direction * (relative * c_dt / (1.0 + c_dt * mass_sum));
    particles[c.indices.x].previous = vec4<f32>(a.previous.xyz - impulse * a.position.w, 0.0);
    particles[c.indices.y].previous = vec4<f32>(b.previous.xyz + impulse * b.position.w, 0.0);
}
fn swept_contact(start: vec3<f32>, destination: vec3<f32>, low: vec3<f32>, high: vec3<f32>) -> vec4<f32> {
    if any(min(start, destination) > high) || any(max(start, destination) < low) { return vec4<f32>(0.0); }
    if all(start > low) && all(start < high) {
        if any(destination <= low) || any(destination >= high) { return vec4<f32>(0.0); }
        var best = vec4<f32>(0.0, 0.0, 0.0, 3.4e38);
        for (var i = 0u; i < 3u; i++) {
            let below = destination[i] - low[i];
            let above = high[i] - destination[i];
            if min(below, above) < best.w {
                best = vec4<f32>(0.0, 0.0, 0.0, min(below, above));
                best[i] = select(1.0, -1.0, below <= above);
            }
        }
        return best;
    }
    var enter = -3.4e38;
    var exit = 1.0;
    var hit = vec4<f32>(0.0);
    for (var i = 0u; i < 3u; i++) {
        let d = destination[i] - start[i];
        if abs(d) < 1e-8 {
            if start[i] < low[i] || start[i] > high[i] { return vec4<f32>(0.0); }
        } else {
            let near = select(high[i], low[i], d > 0.0);
            let far = select(low[i], high[i], d > 0.0);
            let sign = select(1.0, -1.0, d > 0.0);
            let fraction = (near - start[i]) / d;
            if fraction > enter {
                enter = fraction;
                hit = vec4<f32>(0.0, 0.0, 0.0, (near - destination[i]) * sign);
                hit[i] = sign;
            }
            exit = min(exit, (far - start[i]) / d);
            if enter > exit { return vec4<f32>(0.0); }
        }
    }
    return select(vec4<f32>(0.0), hit, enter >= 0.0);
}
@compute @workgroup_size(64)
fn collide(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&particles) { return; }
    var p = particles[id.x];
    if p.position.w <= 0.0 || p.rest.w == 0.0 { return; }
    let start = world(p.previous.xyz);
    let initial = world(p.position.xyz);
    var destination = initial;
    var touched = false;
    for (var i = 0u; i < params.counts.x; i++) {
        let obstacle = colliders[i];
        let hit = swept_contact(start, destination, obstacle.low.xyz, obstacle.high.xyz);
        if any(hit.xyz != vec3<f32>(0.0)) {
            touched = true;
            let n = hit.xyz;
            let inward = -dot(destination - start, n);
            destination += n * (hit.w + 0.0001);
            let delta = destination - start;
            let tangent = delta - n * dot(delta, n);
            let slip = length(tangent);
            if slip > 1e-7 && hit.w > 0.0 {
                let direction = tangent / slip;
                let axis = abs(rotate(obstacle.inverse_rotation, direction));
                let coefficient = dot(axis, obstacle.friction.xyz) / max(axis.x + axis.y + axis.z, 1e-6);
                destination -= direction * min(coefficient * hit.w, slip);
            }
            let axis = select(select(2u, 1u, n.y != 0.0), 0u, n.x != 0.0);
            if p.contact[axis] != n[axis] {
                p.contact[axis] = n[axis];
                p.bounce[axis] = select(0.0, inward * obstacle.low.w, inward > 0.5 * params.solver.x);
            }
        }
    }
    if touched {
        p.position = vec4<f32>(p.position.xyz + local_vector(destination - initial), p.position.w);
        particles[id.x] = p;
    }
}
@compute @workgroup_size(64)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&particles) { return; }
    var p = particles[id.x];
    if all(p.contact.xyz == vec3<f32>(0.0)) { return; }
    var movement = world(p.position.xyz) - world(p.previous.xyz);
    for (var i = 0u; i < 3u; i++) {
        let sign = p.contact[i];
        movement[i] += sign * max(p.bounce[i] - movement[i] * sign, 0.0);
    }
    p.previous = vec4<f32>(p.position.xyz - local_vector(movement), 0.0);
    particles[id.x] = p;
}
