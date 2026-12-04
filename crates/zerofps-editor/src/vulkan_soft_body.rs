use crate::{
    dynamics::{ParticleCollider, SoftBodySettings, SoftBodyState},
    vulkan_runtime::{VulkanRuntime, shared_runtime},
    vulkan_viewport::GpuVertex,
};
use bytemuck::{Pod, Zeroable};
use std::{
    collections::HashMap,
    mem::size_of,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};
use wgpu::util::DeviceExt;
use zerofps_core::{Quat, Transform, Vec3};

const MAX_COLLIDERS: usize = 1024;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Particle {
    position: [f32; 4],
    previous: [f32; 4],
    rest: [f32; 4],
    contact: [f32; 4],
    bounce: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Constraint {
    indices: [u32; 4],
    values: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Binding {
    indices: [u32; 4],
    weights: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
struct Collider {
    low: [f32; 4],
    high: [f32; 4],
    friction: [f32; 4],
    inverse_rotation: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
struct Parameters {
    solver: [f32; 4],
    compliance: [f32; 4],
    force: [f32; 4],
    translation: [f32; 4],
    rotation: [f32; 4],
    inverse_rotation: [f32; 4],
    scale: [f32; 4],
    inverse_scale: [f32; 4],
    counts: [u32; 4],
}

fn v4(v: Vec3, w: f32) -> [f32; 4] {
    [v.x, v.y, v.z, w]
}
fn q4(q: Quat) -> [f32; 4] {
    let q = q.normalized();
    [q.x, q.y, q.z, q.w]
}

struct Pipelines {
    runtime: Arc<VulkanRuntime>,
    solve_layout: wgpu::BindGroupLayout,
    skin_layout: wgpu::BindGroupLayout,
    reset: wgpu::ComputePipeline,
    integrate: wgpu::ComputePipeline,
    clear: wgpu::ComputePipeline,
    solve: wgpu::ComputePipeline,
    damp_edges: wgpu::ComputePipeline,
    collide: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    skin: wgpu::ComputePipeline,
}

fn pipelines() -> Result<Arc<Pipelines>, String> {
    static PIPELINES: OnceLock<Result<Arc<Pipelines>, String>> = OnceLock::new();
    PIPELINES
        .get_or_init(|| {
            let runtime = shared_runtime()?;
            let device = &runtime.device;
            let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            let uniform = |binding, size, dynamic| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: dynamic,
                    min_binding_size: wgpu::BufferSize::new(size),
                },
                count: None,
            };
            device.push_error_scope(wgpu::ErrorFilter::Validation);
            let solve_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("soft body solve layout"),
                entries: &[
                    storage(0, false),
                    storage(1, false),
                    storage(2, true),
                    storage(3, true),
                    uniform(4, size_of::<Parameters>() as u64, false),
                    uniform(5, 16, true),
                ],
            });
            let skin_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("soft body skin layout"),
                entries: &[
                    storage(0, true),
                    storage(1, true),
                    storage(2, true),
                    storage(3, false),
                ],
            });
            let module = |name, source| {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(name),
                    source: wgpu::ShaderSource::Wgsl(source),
                })
            };
            let solver = module(
                "soft body solver",
                include_str!("vulkan_soft_body.wgsl").into(),
            );
            let skin_shader = module(
                "soft body skin",
                include_str!("vulkan_soft_body_skin.wgsl").into(),
            );
            let layout = |group| {
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("soft body compute pipeline layout"),
                    bind_group_layouts: &[group],
                    push_constant_ranges: &[],
                })
            };
            let solve_pipeline_layout = layout(&solve_layout);
            let skin_pipeline_layout = layout(&skin_layout);
            let compute = |name, layout, module| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(layout),
                    module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            let reset = compute("reset", &solve_pipeline_layout, &solver);
            let integrate = compute("integrate", &solve_pipeline_layout, &solver);
            let clear = compute("clear_lambdas", &solve_pipeline_layout, &solver);
            let solve = compute("solve", &solve_pipeline_layout, &solver);
            let damp_edges = compute("damp_edges", &solve_pipeline_layout, &solver);
            let collide = compute("collide", &solve_pipeline_layout, &solver);
            let finish = compute("finish", &solve_pipeline_layout, &solver);
            let skin = compute("skin", &skin_pipeline_layout, &skin_shader);
            if let Some(error) = pollster::block_on(device.pop_error_scope()) {
                return Err(error.to_string());
            }
            Ok(Arc::new(Pipelines {
                runtime,
                solve_layout,
                skin_layout,
                reset,
                integrate,
                clear,
                solve,
                damp_edges,
                collide,
                finish,
                skin,
            }))
        })
        .clone()
}

struct SkinBatch {
    source_revision: u64,
    step_revision: u64,
    output: Arc<wgpu::Buffer>,
    group: wgpu::BindGroup,
}

pub struct GpuSoftBody {
    pipelines: Arc<Pipelines>,
    particles: wgpu::Buffer,
    bindings: wgpu::Buffer,
    params: wgpu::Buffer,
    weights: wgpu::Buffer,
    colliders: wgpu::Buffer,
    group: wgpu::BindGroup,
    ranges: Vec<(u32, u32)>, // offset in dynamic uniform buffer, constraint count
    edge_range_count: usize,
    particle_count: u32,
    constraint_count: u32,
    anchor_height: f32,
    mask_revision: Mutex<Option<u64>>,
    revision: AtomicU64,
    pending_steps: Arc<AtomicUsize>,
    previous_inputs: Mutex<Option<(Parameters, Vec<Collider>)>>,
    skinned: Mutex<HashMap<u64, SkinBatch>>,
}

fn color_constraints(
    particle_count: usize,
    constraints: Vec<([u32; 4], f32, f32)>,
    vertices: usize,
) -> Result<Vec<Vec<Constraint>>, String> {
    let mut used = vec![0_u128; particle_count];
    let mut groups = Vec::<Vec<Constraint>>::new();
    for (indices, rest, compliance) in constraints {
        let forbidden = indices[..vertices]
            .iter()
            .fold(0_u128, |m, &i| m | used[i as usize]);
        let color = forbidden.trailing_ones() as usize;
        if color >= 128 {
            return Err("Tetrahedral cage exceeds the 128 GPU constraint colors".into());
        }
        let bit = 1_u128 << color;
        for &i in &indices[..vertices] {
            used[i as usize] |= bit;
        }
        if groups.len() <= color {
            groups.resize_with(color + 1, Vec::new);
        }
        groups[color].push(Constraint {
            indices,
            values: [rest, compliance, 0., 0.],
        });
    }
    Ok(groups)
}

fn initialized(
    device: &wgpu::Device,
    label: &str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage,
    })
}
fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

impl GpuSoftBody {
    pub fn new(source: &SoftBodyState, max_bytes: u64) -> Result<Self, String> {
        let pipelines = pipelines()?;
        let device = &pipelines.runtime.device;
        let limits = device.limits();
        let storage = wgpu::BufferUsages::STORAGE;
        let writable = storage | wgpu::BufferUsages::COPY_DST;
        let particles: Vec<_> = source
            .gpu_particles()
            .map(|(rest, boundary)| Particle {
                position: v4(rest, 0.),
                previous: v4(rest, 0.),
                rest: v4(rest, f32::from(boundary)),
                contact: [0.; 4],
                bounce: [0.; 4],
            })
            .collect();
        let bindings: Vec<_> = source
            .gpu_bindings()
            .map(|(indices, weights)| Binding { indices, weights })
            .collect();
        let mut constraints = Vec::new();
        let stride = limits.min_uniform_buffer_offset_alignment.max(16) as usize;
        let mut ranges = Vec::new();
        let mut edge_range_count = 0;
        let mut range_data = Vec::new();
        for volume in [false, true] {
            for group in color_constraints(
                particles.len(),
                source.gpu_constraints(volume),
                if volume { 4 } else { 2 },
            )? {
                if group.is_empty() {
                    continue;
                }
                let offset = range_data.len();
                let range = [
                    constraints.len() as u32,
                    group.len() as u32,
                    u32::from(volume),
                    0,
                ];
                range_data.resize(offset + stride, 0);
                range_data[offset..offset + 16].copy_from_slice(bytemuck::bytes_of(&range));
                ranges.push((offset as u32, group.len() as u32));
                if !volume {
                    edge_range_count += 1;
                }
                constraints.extend(group);
            }
        }
        let sizes = [
            particles.len() * size_of::<Particle>(),
            bindings.len() * size_of::<Binding>(),
            constraints.len() * size_of::<Constraint>(),
            particles.len() * 4,
            MAX_COLLIDERS * size_of::<Collider>(),
        ];
        if sizes.iter().any(|&size| {
            size == 0 || size as u64 > u64::from(limits.max_storage_buffer_binding_size)
        }) || sizes.iter().sum::<usize>() as u64 > max_bytes
        {
            return Err(
                "GPU soft body exceeds the Vulkan memory budget or storage binding limit".into(),
            );
        }
        let (low, high) = particles
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), p| {
                (lo.min(p.rest[2]), hi.max(p.rest[2]))
            });
        let particle_count = particles.len() as u32;
        let constraint_count = constraints.len() as u32;
        let particles = initialized(
            device,
            "soft body particles",
            bytemuck::cast_slice(&particles),
            storage | wgpu::BufferUsages::COPY_SRC,
        );
        let bindings = initialized(
            device,
            "soft body skin weights",
            bytemuck::cast_slice(&bindings),
            storage,
        );
        let constraints = initialized(
            device,
            "soft body constraints",
            bytemuck::cast_slice(&constraints),
            storage,
        );
        let weights = buffer(
            device,
            "soft body painted forces",
            u64::from(particle_count) * 4,
            writable,
        );
        let colliders = buffer(
            device,
            "soft body collider table",
            (MAX_COLLIDERS * size_of::<Collider>()) as u64,
            writable,
        );
        let params = buffer(
            device,
            "soft body settings",
            size_of::<Parameters>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let range_buffer = initialized(
            device,
            "soft body colored dispatch ranges",
            &range_data,
            wgpu::BufferUsages::UNIFORM,
        );
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("soft body resources"),
            layout: &pipelines.solve_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: particles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: constraints.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: weights.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: colliders.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &range_buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(16),
                    }),
                },
            ],
        });
        Ok(Self {
            pipelines,
            particles,
            bindings,
            params,
            weights,
            colliders,
            group,
            ranges,
            edge_range_count,
            particle_count,
            constraint_count,
            anchor_height: low + (high - low).max(1e-5) * 0.06,
            mask_revision: Mutex::new(None),
            revision: AtomicU64::new(1),
            pending_steps: Arc::new(AtomicUsize::new(0)),
            previous_inputs: Mutex::new(None),
            skinned: Mutex::new(HashMap::new()),
        })
    }

    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    pub fn adapter_name(&self) -> &str {
        &self.pipelines.runtime.device_name
    }

    pub fn queue_full(&self) -> bool {
        self.pending_steps.load(Ordering::Acquire) >= 2
    }
    pub fn update_weights(&self, revision: Option<u64>, weights: impl FnOnce() -> Vec<f32>) {
        let mut current = self.mask_revision.lock().unwrap();
        if *current != revision {
            let weights = weights();
            self.pipelines.runtime.queue.write_buffer(
                &self.weights,
                0,
                bytemuck::cast_slice(&weights),
            );
            *current = revision;
        }
    }

    pub fn reset(&self) {
        let runtime = &self.pipelines.runtime;
        let mut encoder = runtime.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipelines.reset);
            pass.set_bind_group(0, &self.group, &[0]);
            pass.dispatch_workgroups(self.particle_count.div_ceil(64), 1, 1);
        }
        runtime.queue.submit([encoder.finish()]);
        self.revision.fetch_add(1, Ordering::Release);
    }

    pub fn step(
        &self,
        dt: f32,
        settings: &SoftBodySettings,
        transform: Transform,
        force: Vec3,
        colliders: &[ParticleCollider],
    ) -> Result<(), String> {
        if colliders.len() > MAX_COLLIDERS {
            return Err(format!(
                "GPU soft body supports up to {MAX_COLLIDERS} colliders"
            ));
        }
        let inverse_scale = Vec3::ONE
            .component_div(transform.scale)
            .ok_or("GPU soft body requires nonzero object scale")?;
        let params = Parameters {
            solver: [
                dt,
                settings.damping.clamp(0., 1.),
                1. / settings.particle_mass.max(1e-6),
                self.anchor_height,
            ],
            compliance: [
                if settings.edge_compliance.is_finite() { settings.edge_compliance.max(0.) } else { 0. },
                settings.volume_compliance.max(0.),
                if settings.gravity { -9.81 } else { 0. },
                settings.spring_damping.clamp(0., 1000.),
            ],
            force: v4(force, 0.),
            translation: v4(transform.translation, 0.),
            rotation: q4(transform.rotation),
            inverse_rotation: q4(transform.rotation.inverse()),
            scale: v4(transform.scale, 0.),
            inverse_scale: v4(inverse_scale, 0.),
            counts: [
                colliders.len() as u32,
                u32::from(settings.anchor_bottom),
                0,
                0,
            ],
        };
        let baked: Vec<_> = colliders
            .iter()
            .map(|c| Collider {
                low: v4(c.min, c.restitution),
                high: v4(c.max, 0.),
                friction: v4(
                    Vec3::new(
                        c.friction.x.max(0.),
                        c.friction.y.max(0.),
                        c.friction.z.max(0.),
                    ),
                    0.,
                ),
                inverse_rotation: q4(c.rotation.inverse()),
            })
            .collect();
        let runtime = &self.pipelines.runtime;
        {
            let mut previous = self.previous_inputs.lock().unwrap();
            if previous.as_ref().is_none_or(|(old, _)| old != &params) {
                runtime
                    .queue
                    .write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
            }
            if !baked.is_empty() && previous.as_ref().is_none_or(|(_, old)| old != &baked) {
                runtime
                    .queue
                    .write_buffer(&self.colliders, 0, bytemuck::cast_slice(&baked));
            }
            *previous = Some((params, baked));
        }
        let mut encoder = runtime.device.create_command_encoder(&Default::default());
        let groups = self.particle_count.div_ceil(64);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            let mut dispatch = |pipeline: &wgpu::ComputePipeline, offset, count| {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.group, &[offset]);
                pass.dispatch_workgroups(count, 1, 1);
            };
            dispatch(&self.pipelines.integrate, 0, groups);
            dispatch(&self.pipelines.clear, 0, self.constraint_count.div_ceil(64));
            if !colliders.is_empty() {
                dispatch(&self.pipelines.collide, 0, groups);
            }
            let first_range = if settings.edge_compliance == f32::INFINITY {
                self.edge_range_count
            } else {
                0
            };
            for _ in 0..settings.iterations.max(1) {
                for &(offset, count) in &self.ranges[first_range..] {
                    dispatch(&self.pipelines.solve, offset, count.div_ceil(64));
                }
                if !colliders.is_empty() {
                    dispatch(&self.pipelines.collide, 0, groups);
                }
            }
            if params.compliance[3] > 0.0 {
                for &(offset, count) in &self.ranges[..self.edge_range_count] {
                    dispatch(&self.pipelines.damp_edges, offset, count.div_ceil(64));
                }
            }
            if !colliders.is_empty() {
                dispatch(&self.pipelines.finish, 0, groups);
            }
        }
        runtime.queue.submit([encoder.finish()]);
        let pending = Arc::clone(&self.pending_steps);
        pending.fetch_add(1, Ordering::AcqRel);
        runtime.queue.on_submitted_work_done(move || {
            pending.fetch_sub(1, Ordering::AcqRel);
        });
        self.revision.fetch_add(1, Ordering::Release);
        Ok(())
    }

    pub fn skin(
        &self,
        key: u64,
        source_revision: u64,
        vertices: &[GpuVertex],
        max_bytes: u64,
    ) -> Result<Arc<wgpu::Buffer>, String> {
        let runtime = &self.pipelines.runtime;
        let mut cache = self.skinned.lock().unwrap();
        let step = self.revision();
        let bytes = bytemuck::cast_slice(vertices);
        if bytes.len() as u64 * 2 > max_bytes
            || bytes.len() as u64
                > u64::from(runtime.device.limits().max_storage_buffer_binding_size)
        {
            return Err("GPU skinning buffer exceeds budget or Vulkan binding limit".into());
        }
        if cache
            .get(&key)
            .is_none_or(|b| b.source_revision != source_revision)
        {
            let device = &runtime.device;
            let source = initialized(
                device,
                "soft body rest render vertices",
                bytes,
                wgpu::BufferUsages::STORAGE,
            );
            let output = Arc::new(buffer(
                device,
                "soft body resident render vertices",
                bytes.len() as u64,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::COPY_SRC,
            ));
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("soft body render skin"),
                layout: &self.pipelines.skin_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.particles.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.bindings.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: source.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: output.as_entire_binding(),
                    },
                ],
            });
            cache.insert(
                key,
                SkinBatch {
                    source_revision,
                    step_revision: 0,
                    output,
                    group,
                },
            );
        }
        let skin = cache.get_mut(&key).unwrap();
        if skin.step_revision != step {
            let mut encoder = runtime.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipelines.skin);
                pass.set_bind_group(0, &skin.group, &[]);
                pass.dispatch_workgroups((vertices.len() as u32 / 3).div_ceil(64), 1, 1);
            }
            runtime.queue.submit([encoder.finish()]);
            skin.step_revision = step;
        }
        Ok(Arc::clone(&skin.output))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zerofps_assets::{MeshAsset, Primitive, Vertex};
    use zerofps_voxel::TetrahedralMesh;

    #[test]
    #[ignore = "requires a Vulkan compute adapter"]
    fn gpu_soft_body_steps_collides_and_skins_resident_vertices() {
        let vertices = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let mesh = MeshAsset {
            vertices: vertices
                .iter()
                .map(|&position| Vertex {
                    position,
                    normal: [0., 0., 1.],
                    ..Default::default()
                })
                .collect(),
            primitives: vec![Primitive {
                indices: vec![0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2],
                ..Default::default()
            }],
            ..Default::default()
        };
        let settings = SoftBodySettings {
            gravity: true,
            anchor_bottom: false,
            iterations: 3,
            ..Default::default()
        };
        let cage = TetrahedralMesh {
            positions: vertices.to_vec(),
            tetrahedra: vec![[0, 1, 2, 3]],
        };
        let state = SoftBodyState::new(&mesh, &cage, settings.clone()).unwrap();
        let body = GpuSoftBody::new(&state, 64 * 1024 * 1024).unwrap();
        let transform = Transform {
            translation: Vec3::new(0., 0., 0.4),
            ..Transform::IDENTITY
        };
        let floor = [ParticleCollider {
            min: Vec3::new(-2., -2., -0.01),
            max: Vec3::new(2., 2., 0.),
            restitution: 0.,
            friction: Vec3::ONE,
            rotation: Quat::IDENTITY,
        }];
        let input = [0, 1, 2].map(|i| {
            let mut vertex = GpuVertex::zeroed();
            let [x, y, z] = vertices[i];
            vertex.position = [x, y, z, i as f32];
            vertex.normal = [0., 0., 1., 0.];
            vertex
        });
        let read_z = || {
            let output = body.skin(1, 1, &input, 64 * 1024 * 1024).unwrap();
            let runtime = &body.pipelines.runtime;
            let size = size_of::<[GpuVertex; 3]>() as u64;
            let staging = buffer(
                &runtime.device,
                "test skin readback",
                size,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            );
            let mut encoder = runtime.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, size);
            runtime.queue.submit([encoder.finish()]);
            let slice = staging.slice(..);
            let (send, recv) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = send.send(r);
            });
            let _ = runtime.device.poll(wgpu::Maintain::Wait);
            recv.recv().unwrap().unwrap();
            let bytes = slice.get_mapped_range();
            let vertex: GpuVertex = bytemuck::pod_read_unaligned(&bytes[..size_of::<GpuVertex>()]);
            vertex.position[2] + transform.translation.z
        };
        assert!((read_z() - 0.4).abs() < 0.001);
        for _ in 0..15 {
            body.step(1. / 60., &settings, transform, Vec3::ZERO, &floor)
                .unwrap();
        }
        let falling = read_z();
        assert!(
            (0.05..0.35).contains(&falling),
            "unexpected falling height {falling}"
        );
        for _ in 0..35 {
            body.step(1. / 60., &settings, transform, Vec3::ZERO, &floor)
                .unwrap();
        }
        let landed = read_z();
        assert!(
            (-0.005..0.025).contains(&landed),
            "unexpected landed height {landed}"
        );
        body.reset();
        assert!((read_z() - 0.4).abs() < 0.001);
    }

    #[test]
    #[ignore = "requires a Vulkan compute adapter"]
    fn gpu_soft_body_sphere_keeps_volume_during_a_drop() {
        let mesh = crate::builtin_sphere(32, 24);
        let triangles: Vec<_> = mesh
            .primitives
            .iter()
            .flat_map(|primitive| {
                primitive.indices.chunks_exact(3).map(|indices| {
                    [indices[0], indices[1], indices[2]]
                        .map(|index| mesh.vertices[index as usize].position)
                })
            })
            .collect();
        let cage = zerofps_voxel::voxelize(
            &triangles,
            zerofps_voxel::VoxelizeOptions {
                longest_axis_cells: 12,
                padding: 2,
            },
        )
        .unwrap()
        .fitted_tetrahedral_mesh(&triangles)
        .unwrap();
        let settings = SoftBodySettings {
            gravity: true,
            anchor_bottom: false,
            edge_compliance: 0.0001,
            spring_damping: 1.0,
            volume_compliance: 0.000005,
            ..Default::default()
        };
        let mut state = SoftBodyState::new(&mesh, &cage, settings.clone()).unwrap();
        let body = GpuSoftBody::new(&state, 64 * 1024 * 1024).unwrap();
        let runtime = &body.pipelines.runtime;
        let transform = Transform {
            translation: Vec3::new(0., 0., 2.),
            ..Transform::IDENTITY
        };
        let floor = [ParticleCollider {
            min: Vec3::new(-2., -2., -0.001),
            max: Vec3::new(2., 2., 0.001),
            restitution: 0.,
            friction: Vec3::ONE * 100.,
            rotation: Quat::IDENTITY,
        }];
        let range = |points: Vec<f32>| {
            points
                .into_iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), z| {
                    (a.min(z), b.max(z))
                })
        };
        for step in 1..=60 {
            body.step(1. / 60., &settings, transform, Vec3::ZERO, &floor)
                .unwrap();
            state.step(1. / 60., &[], transform, &floor);
            if [24, 36, 48, 60].contains(&step) {
                let read = buffer(
                    &runtime.device,
                    "test particle readback",
                    body.particles.size(),
                    wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                );
                let mut encoder = runtime.device.create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(&body.particles, 0, &read, 0, body.particles.size());
                runtime.queue.submit([encoder.finish()]);
                let slice = read.slice(..);
                let (send, recv) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = send.send(r);
                });
                let _ = runtime.device.poll(wgpu::Maintain::Wait);
                recv.recv().unwrap().unwrap();
                let data = slice.get_mapped_range();
                let points: Vec<_> = data
                    .chunks_exact(size_of::<Particle>())
                    .map(bytemuck::pod_read_unaligned::<Particle>)
                    .collect();
                let bounds = range(
                    points
                        .iter()
                        .filter(|p| p.rest[3] > 0.0)
                        .map(|p| p.position[2] + 2.0)
                        .collect(),
                );
                let cpu = range(
                    state
                        .snapshot
                        .positions
                        .iter()
                        .map(|p| p[2] + 2.0)
                        .collect(),
                );
                eprintln!("{step}: GPU cage {bounds:?}, CPU surface {cpu:?}");
                assert!(bounds.0 > -0.07 && bounds.1 - bounds.0 > 0.25);
            }
        }
    }
}
