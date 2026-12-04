use std::collections::{BTreeSet, HashMap};

use zerofps_assets::MeshAsset;
use zerofps_core::{Quat, Transform, Vec3};
use zerofps_voxel::TetrahedralMesh;

#[derive(Clone)]
pub struct MeshScalarField {
    pub name: String,
    pub values: Vec<f32>,
    pub default: f32,
    pub display_min: f32,
    pub display_max: f32,
    pub revision: u64,
}

impl MeshScalarField {
    pub fn mobility_for_mesh(mesh: &MeshAsset) -> Self {
        if let Some(imported) = mesh
            .vertex_scalar_fields
            .get("dynamics.mobility")
            .filter(|field| field.values.len() == mesh.vertices.len())
        {
            return Self {
                name: "dynamics.mobility".into(),
                values: imported
                    .values
                    .iter()
                    .map(|value| finite_or(*value, 0.0).clamp(0.0, 1.0))
                    .collect(),
                default: 0.0,
                display_min: 0.0,
                display_max: 1.0,
                revision: 1,
            };
        }
        let mut values = vec![0.0; mesh.vertices.len()];
        for primitive in &mesh.primitives {
            if !primitive.name.to_ascii_lowercase().contains("cloth") {
                continue;
            }
            let minimum_x = primitive
                .indices
                .iter()
                .filter_map(|index| mesh.vertices.get(*index as usize))
                .map(|vertex| vertex.position[0])
                .fold(f32::INFINITY, f32::min);
            let maximum_x = primitive
                .indices
                .iter()
                .filter_map(|index| mesh.vertices.get(*index as usize))
                .map(|vertex| vertex.position[0])
                .fold(f32::NEG_INFINITY, f32::max);
            let transition = ((maximum_x - minimum_x) / 16.0).max(1.0e-4);
            for index in &primitive.indices {
                if let Some(vertex) = mesh.vertices.get(*index as usize) {
                    values[*index as usize] =
                        ((vertex.position[0] - minimum_x) / transition).clamp(0.0, 1.0);
                }
            }
        }
        Self {
            name: "dynamics.mobility".into(),
            values,
            default: 0.0,
            display_min: 0.0,
            display_max: 1.0,
            revision: 1,
        }
    }

    pub fn paint(
        &mut self,
        vertices: impl IntoIterator<Item = (usize, f32)>,
        value: f32,
        strength: f32,
        mode: PaintMode,
    ) {
        let vertices = vertices.into_iter().collect::<Vec<_>>();
        let smooth_target = if mode == PaintMode::Smooth {
            let (weighted_sum, total_weight) = vertices
                .iter()
                .filter_map(|(index, influence)| {
                    let value = self.values.get(*index).copied()?;
                    (value.is_finite() && influence.is_finite())
                        .then_some((value, influence.max(0.0)))
                })
                .fold((0.0, 0.0), |(sum, weight), (value, influence)| {
                    (sum + value * influence, weight + influence)
                });
            (total_weight > f32::EPSILON).then(|| weighted_sum / total_weight)
        } else {
            None
        };
        let display_min = finite_or(self.display_min, 0.0);
        let display_max = finite_or(self.display_max, 1.0);
        let minimum = display_min.min(display_max);
        let maximum = display_min.max(display_max);
        let default = if self.default.is_finite() {
            self.default.clamp(minimum, maximum)
        } else {
            minimum
        };
        let value = if value.is_finite() { value } else { default };
        let strength = if strength.is_finite() { strength } else { 0.0 };
        let mut changed = false;
        for (index, influence) in vertices {
            let Some(current) = self.values.get_mut(index) else {
                continue;
            };
            if !influence.is_finite() {
                continue;
            }
            let amount = (influence * strength).clamp(0.0, 1.0);
            let next = match mode {
                PaintMode::Replace => *current + (value - *current) * amount,
                PaintMode::Add => *current + value * amount,
                PaintMode::Subtract => *current - value * amount,
                PaintMode::Smooth => {
                    let target = smooth_target.unwrap_or(*current);
                    *current + (target - *current) * amount
                }
                PaintMode::Erase => *current + (default - *current) * amount,
            }
            .clamp(minimum, maximum);
            changed |= next != *current;
            *current = next;
        }
        if changed {
            self.revision = self.revision.wrapping_add(1);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaintMode {
    Replace,
    Add,
    Subtract,
    Smooth,
    Erase,
}

impl PaintMode {
    pub const ALL: [Self; 5] = [
        Self::Replace,
        Self::Add,
        Self::Subtract,
        Self::Smooth,
        Self::Erase,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Replace => "Replace",
            Self::Add => "Add",
            Self::Subtract => "Subtract",
            Self::Smooth => "Smooth",
            Self::Erase => "Erase",
        }
    }
}

#[derive(Clone, PartialEq)]
pub struct ClothSettings {
    pub particle_mass: f32,
    pub stretch_compliance: f32,
    pub bend_compliance: f32,
    pub damping: f32,
    pub iterations: usize,
    pub wind_drag: f32,
    pub collision_radius: f32,
    pub ground_z: f32,
}

impl Default for ClothSettings {
    fn default() -> Self {
        Self {
            particle_mass: 0.08,
            stretch_compliance: 0.000_002,
            bend_compliance: 0.000_8,
            damping: 0.025,
            iterations: 7,
            wind_drag: 1.2,
            collision_radius: 0.13,
            ground_z: 0.0,
        }
    }
}

#[derive(Clone, PartialEq)]
pub struct WindField {
    pub enabled: bool,
    pub velocity: Vec3,
    pub gust_strength: f32,
    pub gust_frequency: f32,
    pub turbulence: f32,
}

impl Default for WindField {
    fn default() -> Self {
        Self {
            enabled: true,
            velocity: Vec3::new(0.4, -4.0, 0.2),
            gust_strength: 0.8,
            gust_frequency: 0.65,
            turbulence: 0.25,
        }
    }
}

impl WindField {
    fn sample(&self, position: Vec3, time: f32) -> Vec3 {
        if !self.enabled {
            return Vec3::ZERO;
        }
        let time = finite_or(time, 0.0);
        let position = finite_vec3_or(position, Vec3::ZERO);
        let gust_strength = finite_or(self.gust_strength, 0.0).max(0.0);
        let gust_frequency = finite_or(self.gust_frequency, 0.0).max(0.0);
        let turbulence = finite_or(self.turbulence, 0.0).max(0.0);
        let velocity = finite_vec3_or(self.velocity, Vec3::ZERO);
        let gust = 1.0 + gust_strength * (time * gust_frequency * std::f32::consts::TAU).sin();
        let noise = Vec3::new(
            (position.y * 1.7 + time * 1.3).sin(),
            (position.z * 1.1 - time * 0.9).cos(),
            (position.x * 1.9 + time * 0.7).sin(),
        ) * turbulence;
        velocity * gust.max(0.0) + noise
    }
}

#[derive(Clone)]
struct Particle {
    position: Vec3,
    previous: Vec3,
    rest: Vec3,
    inverse_mass: f32,
}

#[derive(Clone)]
struct DistanceConstraint {
    a: usize,
    b: usize,
    rest_length: f32,
    kind: ConstraintKind,
    lambda: f32,
}

#[derive(Clone, Copy)]
enum ConstraintKind {
    Stretch,
    Bend,
}

#[derive(Clone)]
pub struct DeformationSnapshot {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub revision: u64,
}

#[derive(Clone, PartialEq)]
pub struct SoftBodySettings {
    pub particle_mass: f32,
    pub edge_compliance: f32,
    pub volume_compliance: f32,
    pub damping: f32,
    pub spring_damping: f32,
    pub iterations: usize,
    pub gravity: bool,
    pub anchor_bottom: bool,
}

impl Default for SoftBodySettings {
    fn default() -> Self {
        Self {
            particle_mass: 0.05,
            edge_compliance: 0.000_02,
            volume_compliance: 0.000_001,
            damping: 0.035,
            spring_damping: 0.0,
            iterations: 8,
            gravity: false,
            anchor_bottom: true,
        }
    }
}

#[derive(Clone)]
struct VolumeConstraint {
    indices: [usize; 4],
    rest_volume: f32,
    compliance_scale: f32,
    lambda: f32,
}

pub struct SoftBodyState {
    particles: Vec<Particle>,
    edges: Vec<DistanceConstraint>,
    volumes: Vec<VolumeConstraint>,
    surface_points: Vec<usize>,
    surface_bindings: Vec<SurfaceBinding>,
    rest_surface_positions: Vec<[f32; 3]>,
    surface_triangles: Vec<[usize; 3]>,
    rest_surface_normals: Vec<[f32; 3]>,
    force_uvs: Vec<[f32; 2]>,
    anchor_height: f32,
    applied_mass: f32,
    applied_anchor_bottom: bool,
    contacting_points: usize,
    contact_forces: Vec<ParticleContactForce>,
    contact_scratch: ContactScratch,
    collision_tests: usize,
    pub snapshot: DeformationSnapshot,
    pub settings: SoftBodySettings,
}

struct SurfaceBinding {
    indices: [u32; 4],
    weights: [f32; 4],
}

impl SurfaceBinding {
    fn new(position: [f32; 3], cage: &[[f32; 3]], candidates: &[usize]) -> Self {
        let mut nearest = [(f32::INFINITY, candidates[0]); 4];
        for &index in candidates {
            let distance = squared_distance_array(position, cage[index]);
            if let Some(slot) = nearest
                .iter()
                .position(|&(existing, _)| distance < existing)
            {
                nearest[slot..].rotate_right(1);
                nearest[slot] = (distance, index);
            }
        }
        let indices = nearest.map(|(_, index)| index as u32);
        let weights = if nearest[0].0 <= f32::EPSILON * f32::EPSILON {
            [1.0, 0.0, 0.0, 0.0]
        } else {
            let weights = nearest.map(|(distance, _)| nearest[0].0 / distance);
            let sum: f32 = weights.iter().sum();
            weights.map(|weight| weight / sum)
        };
        Self { indices, weights }
    }

    fn displacement(&self, particles: &[Particle]) -> Vec3 {
        self.indices
            .into_iter()
            .zip(self.weights)
            .fold(Vec3::ZERO, |delta, (index, weight)| {
                let particle = &particles[index as usize];
                delta + (particle.position - particle.rest) * weight
            })
    }
}

#[derive(Clone, Copy)]
pub struct ParticleCollider {
    pub min: Vec3,
    pub max: Vec3,
    pub restitution: f32,
    pub friction: Vec3,
    pub rotation: Quat,
}

struct LocalCollider {
    world: ParticleCollider,
    min: Vec3,
    max: Vec3,
}

impl LocalCollider {
    fn new(world: ParticleCollider, space: &SoftBodySpace) -> Self {
        let half = (world.max - world.min) * 0.5;
        let center = space.local_vector(world.min + half - space.transform.translation);
        let x = space.local_vector(Vec3::X * half.x);
        let y = space.local_vector(Vec3::Y * half.y);
        let z = space.local_vector(Vec3::Z * half.z);
        let extent = Vec3::new(
            x.x.abs() + y.x.abs() + z.x.abs(),
            x.y.abs() + y.y.abs() + z.y.abs(),
            x.z.abs() + y.z.abs() + z.z.abs(),
        );
        // The inverse-transformed AABB is conservative, including roundoff
        // on the faces. The world-space swept test decides actual contact.
        let padding = (center.length() + extent.length() + 1.0) * (8.0 * f32::EPSILON);
        let extent = extent + Vec3::ONE * padding;
        Self {
            world,
            min: center - extent,
            max: center + extent,
        }
    }

    fn overlaps_sweep(&self, start: Vec3, target: Vec3) -> bool {
        let overlaps = |start: f32, target: f32, min, max| {
            start.min(target) <= max && start.max(target) >= min
        };
        overlaps(start.z, target.z, self.min.z, self.max.z)
            && overlaps(start.x, target.x, self.min.x, self.max.x)
            && overlaps(start.y, target.y, self.min.y, self.max.y)
    }
}

#[derive(Clone, Copy)]
struct NormalContact {
    normal: Vec3,
    bounce: f32,
}

#[derive(Clone, Copy, Default)]
struct ParticleContacts {
    normals: [Option<NormalContact>; 3],
    normal_correction: Vec3,
    friction_correction: Vec3,
}

struct ContactScratch {
    points: Vec<ParticleContacts>,
    active: Vec<usize>,
}

impl ContactScratch {
    fn new(count: usize) -> Self {
        Self {
            points: vec![ParticleContacts::default(); count],
            active: Vec::new(),
        }
    }
}

pub struct ParticleContactForce {
    pub particle: usize,
    pub position: Vec3,
    pub normal_force: Vec3,
    pub friction_force: Vec3,
}

struct SoftBodySpace {
    transform: Transform,
    inverse_rotation: Quat,
    inverse_scale: Vec3,
}

impl SoftBodySpace {
    fn new(transform: Transform) -> Option<Self> {
        Some(Self {
            transform,
            inverse_rotation: transform.rotation.inverse(),
            inverse_scale: Vec3::ONE.component_div(transform.scale)?,
        })
    }

    fn to_world(&self, local: Vec3) -> Vec3 {
        self.transform.translation
            + self
                .transform
                .rotation
                .rotate(self.transform.scale.component_mul(local))
    }

    fn local_vector(&self, world: Vec3) -> Vec3 {
        self.inverse_rotation
            .rotate(world)
            .component_mul(self.inverse_scale)
    }
}

impl SoftBodyState {
    pub(crate) fn gpu_particles(&self) -> impl Iterator<Item = (Vec3, bool)> + '_ {
        let mut boundary = self.surface_points.iter().copied().peekable();
        self.particles
            .iter()
            .enumerate()
            .map(move |(index, particle)| {
                let on_boundary = boundary.peek() == Some(&index);
                if on_boundary {
                    boundary.next();
                }
                (particle.rest, on_boundary)
            })
    }

    pub(crate) fn gpu_constraints(&self, volume: bool) -> Vec<([u32; 4], f32, f32)> {
        if volume {
            self.volumes
                .iter()
                .map(|c| {
                    (
                        c.indices.map(|i| i as u32),
                        c.rest_volume,
                        c.compliance_scale,
                    )
                })
                .collect()
        } else {
            self.edges
                .iter()
                .map(|c| ([c.a as u32, c.b as u32, 0, 0], c.rest_length, 1.0))
                .collect()
        }
    }

    pub(crate) fn gpu_bindings(&self) -> impl Iterator<Item = ([u32; 4], [f32; 4])> + '_ {
        self.surface_bindings.iter().map(|b| (b.indices, b.weights))
    }

    pub fn new(
        surface: &MeshAsset,
        tetrahedral: &TetrahedralMesh,
        settings: SoftBodySettings,
    ) -> Result<Self, String> {
        if tetrahedral.positions.is_empty() || tetrahedral.tetrahedra.is_empty() {
            return Err("Tetrahedralize the selected object before enabling soft body".into());
        }
        if surface.vertices.is_empty() {
            return Err("Soft body needs a render surface".into());
        }
        let surface_points = tetrahedral.boundary_vertices();
        if surface_points.is_empty() {
            return Err("Soft body cage has no external boundary".into());
        }
        if tetrahedral.positions.len() > 250_000 || tetrahedral.tetrahedra.len() > 600_000 {
            return Err(format!(
                "Soft body has {} particles and {} tetrahedra; use a lower tetrahedral resolution (limits: 250000 / 600000)",
                tetrahedral.positions.len(),
                tetrahedral.tetrahedra.len(),
            ));
        }
        let minimum_z = tetrahedral
            .positions
            .iter()
            .map(|point| point[2])
            .fold(f32::INFINITY, f32::min);
        let maximum_z = tetrahedral
            .positions
            .iter()
            .map(|point| point[2])
            .fold(f32::NEG_INFINITY, f32::max);
        let anchor_height = minimum_z + (maximum_z - minimum_z).max(1.0e-5) * 0.06;
        let inverse_mass = 1.0 / settings.particle_mass.max(1.0e-6);
        let particles = tetrahedral
            .positions
            .iter()
            .map(|&position| {
                let position = from_array(position);
                Particle {
                    position,
                    previous: position,
                    rest: position,
                    inverse_mass: if settings.anchor_bottom && position.z <= anchor_height {
                        0.0
                    } else {
                        inverse_mass
                    },
                }
            })
            .collect::<Vec<_>>();

        let mut edge_pairs = BTreeSet::new();
        let mut volumes = Vec::with_capacity(tetrahedral.tetrahedra.len());
        for tetrahedron in &tetrahedral.tetrahedra {
            let indices = tetrahedron.map(|index| index as usize);
            for (a, b) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
                let pair = (indices[a].min(indices[b]), indices[a].max(indices[b]));
                edge_pairs.insert(pair);
            }
            let rest_volume = signed_tetrahedron_volume(indices.map(|index| particles[index].rest));
            volumes.push(VolumeConstraint {
                indices,
                rest_volume,
                // Volume gradients scale with edge length squared. Scale the
                // XPBD compliance with their square so small tetrahedra do
                // not effectively lose volume resistance at higher resolutions.
                compliance_scale: (6.0 * rest_volume.abs()).cbrt().powi(4),
                lambda: 0.0,
            });
        }
        let edges = edge_pairs
            .into_iter()
            .map(|(a, b)| DistanceConstraint {
                a,
                b,
                rest_length: (particles[b].rest - particles[a].rest).length(),
                kind: ConstraintKind::Stretch,
                lambda: 0.0,
            })
            .collect();

        let nearest_surface_vertex = |point: [f32; 3]| {
            surface
                .vertices
                .iter()
                .enumerate()
                .min_by(|(_, left), (_, right)| {
                    squared_distance_array(point, left.position)
                        .partial_cmp(&squared_distance_array(point, right.position))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(index, _)| index)
                .unwrap_or(0)
        };
        let force_uvs = tetrahedral
            .positions
            .iter()
            .map(|&position| surface.vertices[nearest_surface_vertex(position)].uv)
            .collect();
        let surface_bindings = surface
            .vertices
            .iter()
            .map(|vertex| {
                SurfaceBinding::new(vertex.position, &tetrahedral.positions, &surface_points)
            })
            .collect();
        let surface_triangles = surface
            .primitives
            .iter()
            .flat_map(|primitive| {
                primitive.indices.chunks_exact(3).filter_map(|triangle| {
                    let triangle = [
                        triangle[0] as usize,
                        triangle[1] as usize,
                        triangle[2] as usize,
                    ];
                    triangle
                        .iter()
                        .all(|index| *index < surface.vertices.len())
                        .then_some(triangle)
                })
            })
            .collect();
        let snapshot = DeformationSnapshot {
            positions: surface
                .vertices
                .iter()
                .map(|vertex| vertex.position)
                .collect(),
            normals: surface
                .vertices
                .iter()
                .map(|vertex| vertex.normal)
                .collect(),
            revision: 1,
        };
        let contact_scratch = ContactScratch::new(surface_points.len());
        Ok(Self {
            particles,
            edges,
            volumes,
            surface_points,
            surface_bindings,
            surface_triangles,
            rest_surface_positions: snapshot.positions.clone(),
            rest_surface_normals: snapshot.normals.clone(),
            force_uvs,
            anchor_height,
            applied_mass: settings.particle_mass,
            applied_anchor_bottom: settings.anchor_bottom,
            contacting_points: 0,
            contact_forces: Vec::new(),
            contact_scratch,
            collision_tests: 0,
            snapshot,
            settings,
        })
    }

    pub fn force_uvs(&self) -> &[[f32; 2]] {
        &self.force_uvs
    }

    pub fn particle_count(&self) -> usize {
        self.particles.len()
    }

    pub fn tetrahedron_count(&self) -> usize {
        self.volumes.len()
    }

    pub fn render_vertex_count(&self) -> usize {
        self.rest_surface_positions.len()
    }

    pub fn collision_point_count(&self) -> usize {
        self.surface_points.len()
    }

    pub fn contacting_point_count(&self) -> usize {
        self.contacting_points
    }

    pub fn contact_forces(&self) -> &[ParticleContactForce] {
        &self.contact_forces
    }

    pub fn collision_tests(&self) -> usize {
        self.collision_tests
    }

    pub fn reset(&mut self) {
        self.contacting_points = 0;
        self.collision_tests = 0;
        self.contact_forces.clear();
        for particle in &mut self.particles {
            particle.position = particle.rest;
            particle.previous = particle.rest;
        }
        self.publish();
    }

    pub fn step(
        &mut self,
        dt: f32,
        forces: &[Vec3],
        transform: Transform,
        colliders: &[ParticleCollider],
    ) {
        self.sync_particle_properties();
        let dt = finite_or(dt, 1.0 / 60.0).clamp(1.0 / 240.0, 1.0 / 20.0);
        let damping = finite_or(self.settings.damping, 0.0).clamp(0.0, 1.0);
        let space = SoftBodySpace::new(transform);
        let gravity = if self.settings.gravity {
            let down = Vec3::new(0.0, 0.0, -9.81);
            space
                .as_ref()
                .map_or(down, |space| space.local_vector(down))
        } else {
            Vec3::ZERO
        };
        for (index, particle) in self.particles.iter_mut().enumerate() {
            if particle.inverse_mass <= 0.0 {
                particle.position = particle.rest;
                particle.previous = particle.rest;
                continue;
            }
            let force = forces.get(index).copied().unwrap_or(Vec3::ZERO);
            let acceleration = gravity + finite_vec3_or(force, Vec3::ZERO) * particle.inverse_mass;
            let velocity = (particle.position - particle.previous) * (1.0 - damping);
            particle.previous = particle.position;
            particle.position = particle.position + velocity + acceleration * (dt * dt);
        }
        for edge in &mut self.edges {
            edge.lambda = 0.0;
        }
        for volume in &mut self.volumes {
            volume.lambda = 0.0;
        }
        let collision_space = space.as_ref().filter(|_| !colliders.is_empty());
        let local_colliders = collision_space.map_or_else(Vec::new, |space| {
            colliders
                .iter()
                .map(|&collider| LocalCollider::new(collider, space))
                .collect()
        });
        self.contacting_points = 0;
        self.collision_tests = 0;
        self.contact_forces.clear();
        if let Some(space) = collision_space {
            self.collision_tests += project_particle_contacts(
                &mut self.particles,
                &self.surface_points,
                &mut self.contact_scratch,
                space,
                &local_colliders,
                dt,
            );
        }
        for _ in 0..self.settings.iterations.max(1) {
            if self.settings.edge_compliance != f32::INFINITY {
                solve_distance_constraints(
                    &mut self.particles,
                    &mut self.edges,
                    self.settings.edge_compliance,
                    dt,
                );
            }
            solve_volume_constraints(
                &mut self.particles,
                &mut self.volumes,
                self.settings.volume_compliance,
                dt,
            );
            if self.settings.anchor_bottom {
                for particle in &mut self.particles {
                    if particle.inverse_mass <= 0.0 {
                        particle.position = particle.rest;
                    }
                }
            }
            if let Some(space) = collision_space {
                self.collision_tests += project_particle_contacts(
                    &mut self.particles,
                    &self.surface_points,
                    &mut self.contact_scratch,
                    space,
                    &local_colliders,
                    dt,
                );
            }
        }
        let spring_damping = finite_or(self.settings.spring_damping, 0.0).clamp(0.0, 1000.0);
        if spring_damping > 0.0 {
            damp_edge_velocities(&mut self.particles, &self.edges, dt * spring_damping);
        }
        if let Some(space) = collision_space {
            self.contacting_points = self.contact_scratch.active.len();
            for slot in self.contact_scratch.active.drain(..) {
                let contacts = std::mem::take(&mut self.contact_scratch.points[slot]);
                let index = self.surface_points[slot];
                let particle = &mut self.particles[index];
                let position = space.to_world(particle.position);
                let mut outgoing = position - space.to_world(particle.previous);
                for contact in contacts.normals.into_iter().flatten() {
                    let normal_delta = outgoing.dot(contact.normal);
                    outgoing = outgoing + contact.normal * (contact.bounce - normal_delta).max(0.0);
                }
                particle.previous = particle.position - space.local_vector(outgoing);
                let force_scale = 1.0 / (particle.inverse_mass * dt * dt);
                self.contact_forces.push(ParticleContactForce {
                    particle: index,
                    position,
                    normal_force: contacts.normal_correction * force_scale,
                    friction_force: contacts.friction_correction * force_scale,
                });
            }
        }
        self.publish();
    }

    fn sync_particle_properties(&mut self) {
        if self.applied_mass.to_bits() == self.settings.particle_mass.to_bits()
            && self.applied_anchor_bottom == self.settings.anchor_bottom
        {
            return;
        }
        let inverse_mass = 1.0 / finite_or(self.settings.particle_mass, 0.05).max(1.0e-6);
        for particle in &mut self.particles {
            particle.inverse_mass =
                if self.settings.anchor_bottom && particle.rest.z <= self.anchor_height {
                    particle.position = particle.rest;
                    particle.previous = particle.rest;
                    0.0
                } else {
                    inverse_mass
                };
        }
        self.applied_mass = self.settings.particle_mass;
        self.applied_anchor_bottom = self.settings.anchor_bottom;
    }

    fn publish(&mut self) {
        for ((target, &rest), binding) in self
            .snapshot
            .positions
            .iter_mut()
            .zip(&self.rest_surface_positions)
            .zip(&self.surface_bindings)
        {
            *target = to_array(from_array(rest) + binding.displacement(&self.particles));
        }
        self.snapshot.normals.clone_from(&self.rest_surface_normals);
        let mut touched = vec![false; self.snapshot.normals.len()];
        for triangle in &self.surface_triangles {
            let [a, b, c] = *triangle;
            let normal = (from_array(self.snapshot.positions[b])
                - from_array(self.snapshot.positions[a]))
            .cross(from_array(self.snapshot.positions[c]) - from_array(self.snapshot.positions[a]));
            for index in [a, b, c] {
                if !touched[index] {
                    self.snapshot.normals[index] = [0.0; 3];
                    touched[index] = true;
                }
                self.snapshot.normals[index] =
                    to_array(from_array(self.snapshot.normals[index]) + normal);
            }
        }
        for (index, normal) in self.snapshot.normals.iter_mut().enumerate() {
            if touched[index] {
                let value = from_array(*normal);
                *normal = if value.length() > 1.0e-7 {
                    to_array(value.normalized())
                } else {
                    self.rest_surface_normals[index]
                };
            }
        }
        self.snapshot.revision = self.snapshot.revision.wrapping_add(1);
    }
}

fn project_particle_contacts(
    particles: &mut [Particle],
    surface_points: &[usize],
    scratch: &mut ContactScratch,
    space: &SoftBodySpace,
    colliders: &[LocalCollider],
    dt: f32,
) -> usize {
    let mut tested = 0;
    for (slot, &index) in surface_points.iter().enumerate() {
        let particle = &mut particles[index];
        if particle.inverse_mass <= 0.0 {
            continue;
        }
        let original_local = particle.position;
        let mut segment = None;
        for bounded in colliders {
            if !bounded.overlaps_sweep(particle.previous, particle.position) {
                continue;
            }
            let (start, original, target) = segment.get_or_insert_with(|| {
                let start = space.to_world(particle.previous);
                let target = space.to_world(original_local);
                (start, target, target)
            });
            let collider = &bounded.world;
            tested += 1;
            let Some((normal, depth)) = particle_box_contact(*start, *target, collider) else {
                continue;
            };
            let contact = &mut scratch.points[slot];
            if contact.normals.iter().all(Option::is_none) {
                scratch.active.push(slot);
            }
            const SKIN: f32 = 0.0001;
            let inward = -(*target - *start).dot(normal);
            *target = *target + normal * (depth + SKIN);
            contact.normal_correction = contact.normal_correction + normal * depth;

            // PBD contact friction: a projection of length d is equivalent
            // to a normal reaction m*d/dt². Clamp tangential correction to
            // μ*d, and never move farther than the current slip displacement.
            let displacement = *target - *start;
            let tangent = displacement - normal * displacement.dot(normal);
            let slip = tangent.length();
            if slip > 1.0e-7 && depth > 0.0 {
                let direction = tangent / slip;
                let coefficient =
                    directional_surface_friction(collider.rotation, collider.friction, direction);
                let correction = direction * -(coefficient * depth).min(slip);
                *target = *target + correction;
                contact.friction_correction = contact.friction_correction + correction;
            }
            // Suppress restitution for resting contacts and keep the first
            // impact speed when later XPBD iterations revisit the same face.
            let axis = if normal.x != 0.0 {
                0
            } else if normal.y != 0.0 {
                1
            } else {
                2
            };
            if contact.normals[axis].is_none_or(|contact| contact.normal != normal) {
                contact.normals[axis] = Some(NormalContact {
                    normal,
                    bounce: if inward > 0.5 * dt {
                        inward * collider.restitution
                    } else {
                        0.0
                    },
                });
            }
            particle.position = original_local + space.local_vector(*target - *original);
        }
    }
    tested
}

pub fn directional_surface_friction(rotation: Quat, friction: Vec3, direction: Vec3) -> f32 {
    let local = rotation.inverse().rotate(direction);
    let weights = Vec3::new(local.x.abs(), local.y.abs(), local.z.abs());
    (weights.x * finite_or(friction.x, 0.0).max(0.0)
        + weights.y * finite_or(friction.y, 0.0).max(0.0)
        + weights.z * finite_or(friction.z, 0.0).max(0.0))
        / (weights.x + weights.y + weights.z).max(1.0e-6)
}

fn particle_box_contact(
    start: Vec3,
    target: Vec3,
    collider: &ParticleCollider,
) -> Option<(Vec3, f32)> {
    let start = to_array(start);
    let target = to_array(target);
    let min = to_array(collider.min);
    let max = to_array(collider.max);
    let strictly_inside =
        |point: [f32; 3]| (0..3).all(|axis| point[axis] > min[axis] && point[axis] < max[axis]);
    let axis_normal = |axis, sign| {
        let mut normal = [0.0; 3];
        normal[axis] = sign;
        from_array(normal)
    };

    if strictly_inside(start) {
        if !strictly_inside(target) {
            return None;
        }
        // Existing overlap has no entry face. Push out on the nearest face.
        return (0..3)
            .flat_map(|axis| {
                [
                    (axis_normal(axis, -1.0), target[axis] - min[axis]),
                    (axis_normal(axis, 1.0), max[axis] - target[axis]),
                ]
            })
            .min_by(|a, b| a.1.total_cmp(&b.1));
    }

    // Sweep against the slabs so a particle cannot skip through a thin floor
    // between steps. Keep the entry face even if the endpoint is past the box.
    let mut entry = f32::NEG_INFINITY;
    let mut exit: f32 = 1.0;
    let mut face = None;
    for axis in 0..3 {
        let delta = target[axis] - start[axis];
        if delta.abs() < 1.0e-8 {
            if start[axis] < min[axis] || start[axis] > max[axis] {
                return None;
            }
            continue;
        }
        let (near, far, normal) = if delta > 0.0 {
            (min[axis], max[axis], -1.0)
        } else {
            (max[axis], min[axis], 1.0)
        };
        let near_t = (near - start[axis]) / delta;
        if near_t > entry {
            entry = near_t;
            face = Some((axis_normal(axis, normal), (near - target[axis]) * normal));
        }
        exit = exit.min((far - start[axis]) / delta);
        if entry > exit {
            return None;
        }
    }
    if entry >= 0.0 { face } else { None }
}

pub struct ClothState {
    particles: Vec<Particle>,
    triangles: Vec<[usize; 3]>,
    constraints: Vec<DistanceConstraint>,
    rest_normals: Vec<[f32; 3]>,
    pub snapshot: DeformationSnapshot,
    field_revision: u64,
    particle_mass: f32,
    particle_masses: Vec<f32>,
    pub settings: ClothSettings,
}

impl ClothState {
    pub fn new(mesh: &MeshAsset, mobility: &MeshScalarField, settings: ClothSettings) -> Self {
        let particles = mesh
            .vertices
            .iter()
            .enumerate()
            .map(|(index, vertex)| {
                let position = from_array(vertex.position);
                let mobility = mobility.values.get(index).copied().unwrap_or(0.0);
                Particle {
                    position,
                    previous: position,
                    rest: position,
                    inverse_mass: finite_or(mobility, 0.0).max(0.0)
                        / finite_or(settings.particle_mass, 0.08).max(1.0e-5),
                }
            })
            .collect::<Vec<_>>();
        let triangles = mesh
            .primitives
            .iter()
            .flat_map(|primitive| {
                primitive.indices.chunks_exact(3).map(|triangle| {
                    [
                        triangle[0] as usize,
                        triangle[1] as usize,
                        triangle[2] as usize,
                    ]
                })
            })
            .filter(|triangle| {
                triangle.iter().all(|index| *index < particles.len())
                    && triangle[0] != triangle[1]
                    && triangle[1] != triangle[2]
                    && triangle[2] != triangle[0]
            })
            .collect::<Vec<_>>();
        let mut edges = BTreeSet::new();
        for triangle in &triangles {
            for (a, b) in [
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0]),
            ] {
                edges.insert((a.min(b), a.max(b)));
            }
        }
        let mut adjacency = HashMap::<usize, BTreeSet<usize>>::new();
        for &(a, b) in &edges {
            adjacency.entry(a).or_default().insert(b);
            adjacency.entry(b).or_default().insert(a);
        }
        let mut constraints = edges
            .iter()
            .map(|&(a, b)| DistanceConstraint {
                a,
                b,
                rest_length: (particles[b].rest - particles[a].rest).length(),
                kind: ConstraintKind::Stretch,
                lambda: 0.0,
            })
            .collect::<Vec<_>>();
        let mut bend_edges = BTreeSet::new();
        for (&center, neighbors) in &adjacency {
            for &near in neighbors {
                if let Some(second_ring) = adjacency.get(&near) {
                    for &far in second_ring {
                        if far != center && !neighbors.contains(&far) {
                            bend_edges.insert((center.min(far), center.max(far)));
                        }
                    }
                }
            }
        }
        constraints.extend(bend_edges.into_iter().map(|(a, b)| DistanceConstraint {
            a,
            b,
            rest_length: (particles[b].rest - particles[a].rest).length(),
            kind: ConstraintKind::Bend,
            lambda: 0.0,
        }));
        let snapshot = DeformationSnapshot {
            positions: mesh.vertices.iter().map(|vertex| vertex.position).collect(),
            normals: mesh.vertices.iter().map(|vertex| vertex.normal).collect(),
            revision: 1,
        };
        Self {
            particles,
            triangles,
            constraints,
            rest_normals: mesh.vertices.iter().map(|vertex| vertex.normal).collect(),
            snapshot,
            field_revision: mobility.revision,
            particle_mass: settings.particle_mass,
            particle_masses: vec![
                finite_or(settings.particle_mass, 0.08).max(1.0e-5);
                mesh.vertices.len()
            ],
            settings,
        }
    }

    pub fn reset(&mut self) {
        for particle in &mut self.particles {
            particle.position = particle.rest;
            particle.previous = particle.rest;
        }
        self.publish();
    }

    pub fn sync_mobility(&mut self, field: &MeshScalarField) {
        if self.field_revision == field.revision
            && self.particle_mass.to_bits() == self.settings.particle_mass.to_bits()
        {
            return;
        }
        if self.particle_mass.to_bits() != self.settings.particle_mass.to_bits() {
            let uniform_mass = finite_or(self.settings.particle_mass, 0.08).max(1.0e-5);
            self.particle_masses.fill(uniform_mass);
        }
        for (index, particle) in self.particles.iter_mut().enumerate() {
            let mobility = field.values.get(index).copied().unwrap_or(0.0).max(0.0);
            let particle_mass = self
                .particle_masses
                .get(index)
                .copied()
                .unwrap_or(self.settings.particle_mass)
                .max(1.0e-5);
            particle.inverse_mass = mobility / particle_mass;
            if mobility <= 1.0e-5 {
                particle.position = particle.rest;
                particle.previous = particle.rest;
            }
        }
        self.field_revision = field.revision;
        self.particle_mass = self.settings.particle_mass;
    }

    pub fn sync_particle_masses(&mut self, field: &MeshScalarField, masses: &[f32]) {
        if masses.len() != self.particles.len() {
            return;
        }
        self.particle_masses.clear();
        self.particle_masses.extend(
            masses
                .iter()
                .map(|mass| finite_or(*mass, self.settings.particle_mass).max(1.0e-6)),
        );
        self.particle_mass = f32::NAN;
        self.field_revision = field.revision;
        for (index, particle) in self.particles.iter_mut().enumerate() {
            let mobility = field.values.get(index).copied().unwrap_or(0.0).max(0.0);
            particle.inverse_mass = mobility / self.particle_masses[index];
            if mobility <= 1.0e-5 {
                particle.position = particle.rest;
                particle.previous = particle.rest;
            }
        }
    }

    pub fn step(&mut self, dt: f32, time: f32, wind: &WindField) {
        self.step_with_forces(dt, time, wind, None);
    }

    pub fn step_with_forces(
        &mut self,
        dt: f32,
        time: f32,
        wind: &WindField,
        external_forces: Option<&[Vec3]>,
    ) {
        self.step_with_fields(dt, time, wind, external_forces, true);
    }

    pub fn step_with_fields(
        &mut self,
        dt: f32,
        time: f32,
        wind: &WindField,
        external_forces: Option<&[Vec3]>,
        gravity_enabled: bool,
    ) {
        let dt = finite_or(dt, 1.0 / 60.0).clamp(1.0 / 240.0, 1.0 / 20.0);
        let damping = finite_or(self.settings.damping, 0.0).clamp(0.0, 1.0);
        let wind_drag = finite_or(self.settings.wind_drag, 0.0).max(0.0);
        let gravity = if gravity_enabled {
            Vec3::new(0.0, 0.0, -9.81)
        } else {
            Vec3::ZERO
        };
        let mut accelerations = vec![gravity; self.particles.len()];
        if let Some(forces) = external_forces {
            for (index, acceleration) in accelerations.iter_mut().enumerate() {
                if let Some(force) = forces.get(index).copied() {
                    *acceleration = *acceleration
                        + finite_vec3_or(force, Vec3::ZERO) * self.particles[index].inverse_mass;
                }
            }
        }
        for triangle in &self.triangles {
            let [a, b, c] = *triangle;
            let pa = self.particles[a].position;
            let pb = self.particles[b].position;
            let pc = self.particles[c].position;
            let area_normal = (pb - pa).cross(pc - pa) * 0.5;
            let area = area_normal.length();
            if area <= 1.0e-8 {
                continue;
            }
            let normal = area_normal / area;
            let center = (pa + pb + pc) / 3.0;
            let air = wind.sample(center, time);
            let surface_velocity = ((pa - self.particles[a].previous)
                + (pb - self.particles[b].previous)
                + (pc - self.particles[c].previous))
                / (3.0 * dt);
            let relative = air - surface_velocity;
            let normal_speed = relative.dot(normal);
            let aerodynamic = normal * normal_speed * normal_speed.abs() * area * wind_drag;
            for index in [a, b, c] {
                accelerations[index] =
                    accelerations[index] + aerodynamic * (self.particles[index].inverse_mass / 3.0);
            }
        }
        for (index, particle) in self.particles.iter_mut().enumerate() {
            if particle.inverse_mass <= 0.0 {
                particle.position = particle.rest;
                particle.previous = particle.rest;
                continue;
            }
            let velocity = (particle.position - particle.previous) * (1.0 - damping);
            particle.previous = particle.position;
            particle.position = particle.position + velocity + accelerations[index] * (dt * dt);
        }
        for constraint in &mut self.constraints {
            constraint.lambda = 0.0;
        }
        for _ in 0..self.settings.iterations.max(1) {
            for constraint in &mut self.constraints {
                let a = constraint.a;
                let b = constraint.b;
                let delta = self.particles[b].position - self.particles[a].position;
                let length = delta.length();
                if length <= 1.0e-7 {
                    continue;
                }
                let wa = self.particles[a].inverse_mass;
                let wb = self.particles[b].inverse_mass;
                let compliance = match constraint.kind {
                    ConstraintKind::Stretch => self.settings.stretch_compliance,
                    ConstraintKind::Bend => self.settings.bend_compliance,
                };
                let alpha = finite_or(compliance, 0.0).max(0.0) / (dt * dt);
                let denominator = wa + wb + alpha;
                if denominator <= 1.0e-8 {
                    continue;
                }
                let constraint_value = length - constraint.rest_length;
                let delta_lambda = (-constraint_value - alpha * constraint.lambda) / denominator;
                constraint.lambda += delta_lambda;
                let direction = delta / length;
                self.particles[a].position =
                    self.particles[a].position - direction * (wa * delta_lambda);
                self.particles[b].position =
                    self.particles[b].position + direction * (wb * delta_lambda);
            }
            self.solve_collisions();
            for particle in &mut self.particles {
                if particle.inverse_mass <= 0.0 {
                    particle.position = particle.rest;
                }
            }
        }
        self.publish();
    }

    pub fn apply_velocity_field(&mut self, dt: f32, velocities: &[Vec3], blend: f32, mode: usize) {
        let dt = finite_or(dt, 1.0 / 60.0).max(1.0e-6);
        let blend = finite_or(blend, 1.0).clamp(0.0, 1.0);
        for (index, particle) in self.particles.iter_mut().enumerate() {
            if particle.inverse_mass <= 0.0 {
                continue;
            }
            let target = velocities
                .get(index)
                .copied()
                .map(|value| finite_vec3_or(value, Vec3::ZERO))
                .unwrap_or(Vec3::ZERO);
            let current = (particle.position - particle.previous) / dt;
            let velocity = match mode {
                0 => current + (target - current) * blend,
                1 => current + target * blend,
                _ => current + (target - current) * (blend * dt).clamp(0.0, 1.0),
            };
            particle.previous = particle.position - velocity * dt;
        }
    }

    /// Applies `x <- x + dt * V(p)` without adding `V(p)` to the persistent
    /// particle momentum encoded by the Verlet position pair.
    pub fn advect_velocity_field(&mut self, dt: f32, velocities: &[Vec3], blend: f32) {
        let dt = finite_or(dt, 1.0 / 60.0).max(0.0);
        let blend = finite_or(blend, 1.0).clamp(0.0, 1.0);
        for (index, particle) in self.particles.iter_mut().enumerate() {
            if particle.inverse_mass <= 0.0 {
                continue;
            }
            let field_velocity = velocities
                .get(index)
                .copied()
                .map(|value| finite_vec3_or(value, Vec3::ZERO))
                .unwrap_or(Vec3::ZERO);
            let displacement = field_velocity * (dt * blend);
            particle.position = particle.position + displacement;
            particle.previous = particle.previous + displacement;
        }
    }

    fn solve_collisions(&mut self) {
        for particle in &mut self.particles {
            if particle.inverse_mass <= 0.0 {
                continue;
            }
            particle.position.z = particle.position.z.max(self.settings.ground_z);
            if particle.position.z >= 0.25 && particle.position.z <= 6.4 {
                let radial = Vec3::new(particle.position.x, particle.position.y, 0.0);
                let length = radial.length();
                let collision_radius = finite_or(self.settings.collision_radius, 0.0).max(0.0);
                if length < collision_radius && length > 1.0e-7 {
                    let pushed = radial / length * collision_radius;
                    particle.position.x = pushed.x;
                    particle.position.y = pushed.y;
                }
            }
        }
    }

    fn publish(&mut self) {
        self.snapshot.positions = self
            .particles
            .iter()
            .map(|particle| to_array(particle.position))
            .collect();
        self.snapshot.normals.clone_from(&self.rest_normals);
        let mut cloth_vertices = vec![false; self.particles.len()];
        for triangle in &self.triangles {
            for index in triangle {
                cloth_vertices[*index] = true;
                self.snapshot.normals[*index] = [0.0; 3];
            }
        }
        for [a, b, c] in &self.triangles {
            let normal = (self.particles[*b].position - self.particles[*a].position)
                .cross(self.particles[*c].position - self.particles[*a].position);
            for index in [*a, *b, *c] {
                let previous = from_array(self.snapshot.normals[index]);
                self.snapshot.normals[index] = to_array(previous + normal);
            }
        }
        for (index, normal) in self.snapshot.normals.iter_mut().enumerate() {
            if cloth_vertices[index] {
                let accumulated = from_array(*normal);
                let normalized = if accumulated.length() > 1.0e-7 {
                    accumulated.normalized()
                } else {
                    from_array(self.rest_normals[index]).normalized()
                };
                *normal = to_array(normalized);
            }
        }
        self.snapshot.revision = self.snapshot.revision.wrapping_add(1);
    }
}

fn damp_edge_velocities(particles: &mut [Particle], edges: &[DistanceConstraint], c_dt: f32) {
    for edge in edges {
        let a = &particles[edge.a];
        let b = &particles[edge.b];
        let mass_sum = a.inverse_mass + b.inverse_mass;
        let delta = b.position - a.position;
        let length = delta.length();
        if mass_sum <= 0.0 || length <= 1.0e-7 {
            continue;
        }
        let direction = delta / length;
        let relative = ((b.position - b.previous) - (a.position - a.previous)).dot(direction);
        // Implicit dashpot: attenuate relative velocity along the edge,
        // with equal and opposite impulses and no damping of coherent motion.
        let impulse = direction * (relative * c_dt / (1.0 + c_dt * mass_sum));
        let shift_a = impulse * a.inverse_mass;
        let shift_b = impulse * b.inverse_mass;
        particles[edge.a].previous = particles[edge.a].previous - shift_a;
        particles[edge.b].previous = particles[edge.b].previous + shift_b;
    }
}

fn solve_distance_constraints(
    particles: &mut [Particle],
    constraints: &mut [DistanceConstraint],
    compliance: f32,
    dt: f32,
) {
    let alpha = finite_or(compliance, 0.0).max(0.0) / (dt * dt);
    for constraint in constraints {
        let a = constraint.a;
        let b = constraint.b;
        let delta = particles[b].position - particles[a].position;
        let length = delta.length();
        if length <= 1.0e-7 {
            continue;
        }
        let wa = particles[a].inverse_mass;
        let wb = particles[b].inverse_mass;
        let denominator = wa + wb + alpha;
        if denominator <= 1.0e-8 {
            continue;
        }
        let value = length - constraint.rest_length;
        let delta_lambda = (-value - alpha * constraint.lambda) / denominator;
        constraint.lambda += delta_lambda;
        let direction = delta / length;
        particles[a].position = particles[a].position - direction * (wa * delta_lambda);
        particles[b].position = particles[b].position + direction * (wb * delta_lambda);
    }
}

fn solve_volume_constraints(
    particles: &mut [Particle],
    constraints: &mut [VolumeConstraint],
    compliance: f32,
    dt: f32,
) {
    let alpha = finite_or(compliance, 0.0).max(0.0) / (dt * dt);
    for constraint in constraints {
        let alpha = alpha * constraint.compliance_scale;
        let [a, b, c, d] = constraint.indices;
        let positions = [
            particles[a].position,
            particles[b].position,
            particles[c].position,
            particles[d].position,
        ];
        let gradients = [
            (positions[2] - positions[1]).cross(positions[3] - positions[1]) * (-1.0 / 6.0),
            (positions[2] - positions[0]).cross(positions[3] - positions[0]) / 6.0,
            (positions[3] - positions[0]).cross(positions[1] - positions[0]) / 6.0,
            (positions[1] - positions[0]).cross(positions[2] - positions[0]) / 6.0,
        ];
        let weights = [
            particles[a].inverse_mass,
            particles[b].inverse_mass,
            particles[c].inverse_mass,
            particles[d].inverse_mass,
        ];
        let denominator = weights
            .iter()
            .zip(gradients)
            .map(|(weight, gradient)| *weight * gradient.dot(gradient))
            .sum::<f32>()
            + alpha;
        if denominator <= 1.0e-10 {
            continue;
        }
        let value = signed_tetrahedron_volume(positions) - constraint.rest_volume;
        let delta_lambda = (-value - alpha * constraint.lambda) / denominator;
        constraint.lambda += delta_lambda;
        for ((index, weight), gradient) in [a, b, c, d].into_iter().zip(weights).zip(gradients) {
            particles[index].position =
                particles[index].position + gradient * (weight * delta_lambda);
        }
    }
}

fn signed_tetrahedron_volume(points: [Vec3; 4]) -> f32 {
    (points[1] - points[0]).dot((points[2] - points[0]).cross(points[3] - points[0])) / 6.0
}

fn squared_distance_array(left: [f32; 3], right: [f32; 3]) -> f32 {
    (left[0] - right[0]).powi(2) + (left[1] - right[1]).powi(2) + (left[2] - right[2]).powi(2)
}

pub fn heatmap(value: f32, minimum: f32, maximum: f32) -> [f32; 4] {
    if !value.is_finite() || !minimum.is_finite() || !maximum.is_finite() {
        return [1.0, 0.0, 1.0, 1.0];
    }
    let t = if (maximum - minimum).abs() <= f32::EPSILON {
        0.0
    } else {
        ((value - minimum) / (maximum - minimum)).clamp(0.0, 1.0)
    };
    let red = (1.5 - (4.0 * t - 3.0).abs()).clamp(0.0, 1.0);
    let green = (1.5 - (4.0 * t - 2.0).abs()).clamp(0.0, 1.0);
    let blue = (1.5 - (4.0 * t - 1.0).abs()).clamp(0.0, 1.0);
    [red, green, blue, 1.0]
}

fn from_array(value: [f32; 3]) -> Vec3 {
    Vec3::new(value[0], value[1], value[2])
}

fn to_array(value: Vec3) -> [f32; 3] {
    [value.x, value.y, value.z]
}

fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() { value } else { fallback }
}

fn finite_vec3_or(value: Vec3, fallback: Vec3) -> Vec3 {
    if value.x.is_finite() && value.y.is_finite() && value.z.is_finite() {
        value
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zerofps_assets::{Primitive, Vertex, VertexScalarField};

    #[test]
    fn soft_body_edge_damping_preserves_common_motion_and_damps_only_along_the_edge() {
        let edge = DistanceConstraint { a: 0, b: 1, rest_length: 1.0, kind: ConstraintKind::Stretch, lambda: 0.0 };
        let particles = |va, vb| [Vec3::ZERO, Vec3::X].into_iter().zip([va, vb]).map(|(position, velocity)| Particle {
            position, previous: position - velocity, rest: position, inverse_mass: 1.0,
        }).collect::<Vec<_>>();
        let velocity = |p: &Particle| p.position - p.previous;
        let mut common = particles(Vec3::ONE, Vec3::ONE);
        damp_edge_velocities(&mut common, std::slice::from_ref(&edge), 1.0);
        assert_eq!(common.iter().map(velocity).collect::<Vec<_>>(), vec![Vec3::ONE; 2]);
        let mut stretch = particles(Vec3::Y, Vec3::X);
        damp_edge_velocities(&mut stretch, &[edge], 1.0);
        let va = velocity(&stretch[0]);
        let vb = velocity(&stretch[1]);
        assert!(((vb - va).x - 1.0 / 3.0).abs() < 1.0e-6);
        assert!((va + vb - (Vec3::X + Vec3::Y)).length() < 1.0e-6);
        assert_eq!((va.y, vb.y), (1.0, 0.0));
    }

    fn grid() -> MeshAsset {
        MeshAsset {
            vertices: vec![
                Vertex {
                    position: [0.0, 0.0, 1.0],
                    ..Vertex::default()
                },
                Vertex {
                    position: [1.0, 0.0, 1.0],
                    ..Vertex::default()
                },
                Vertex {
                    position: [0.0, 0.0, 0.0],
                    ..Vertex::default()
                },
                Vertex {
                    position: [1.0, 0.0, 0.0],
                    ..Vertex::default()
                },
            ],
            primitives: vec![Primitive {
                name: "cloth".into(),
                indices: vec![0, 2, 1, 1, 2, 3],
                ..Primitive::default()
            }],
            ..MeshAsset::default()
        }
    }

    fn single_tetrahedron() -> (MeshAsset, TetrahedralMesh) {
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let mesh = MeshAsset {
            vertices: positions
                .into_iter()
                .enumerate()
                .map(|(index, position)| Vertex {
                    position,
                    uv: [index as f32 / 4.0, 0.5],
                    normal: [0.0, 0.0, 1.0],
                    ..Vertex::default()
                })
                .collect(),
            primitives: vec![Primitive {
                name: "tetra surface".into(),
                indices: vec![1, 2, 3, 0, 3, 2, 0, 1, 3, 0, 2, 1],
                ..Primitive::default()
            }],
            ..MeshAsset::default()
        };
        let tetrahedral = TetrahedralMesh {
            positions: positions.to_vec(),
            tetrahedra: vec![[0, 1, 2, 3]],
        };
        (mesh, tetrahedral)
    }

    #[test]
    fn tetrahedral_soft_body_uses_spatial_forces_and_preserves_finite_volume() {
        let (mesh, tetrahedral) = single_tetrahedron();
        let settings = SoftBodySettings {
            anchor_bottom: false,
            gravity: false,
            iterations: 8,
            ..SoftBodySettings::default()
        };
        let mut soft_body = SoftBodyState::new(&mesh, &tetrahedral, settings).unwrap();
        assert_eq!(soft_body.force_uvs().len(), tetrahedral.positions.len());
        let rest_volume = signed_tetrahedron_volume(
            soft_body.volumes[0]
                .indices
                .map(|index| soft_body.particles[index].position),
        );
        let mut forces = vec![Vec3::ZERO; tetrahedral.positions.len()];
        forces[3] = Vec3::new(20.0, 0.0, 0.0);
        for _ in 0..10 {
            soft_body.step(1.0 / 60.0, &forces, Transform::IDENTITY, &[]);
        }
        let deformed_volume = signed_tetrahedron_volume(
            soft_body.volumes[0]
                .indices
                .map(|index| soft_body.particles[index].position),
        );
        assert!(deformed_volume.is_finite());
        assert!((deformed_volume - rest_volume).abs() < 0.02);
        assert_ne!(soft_body.snapshot.positions[3], mesh.vertices[3].position);
        assert!(
            soft_body
                .snapshot
                .positions
                .iter()
                .flatten()
                .all(|value| value.is_finite())
        );
        soft_body.reset();
        assert_eq!(soft_body.snapshot.positions[3], mesh.vertices[3].position);
    }

    #[test]
    fn particle_collision_sweeps_through_a_thin_box_only_within_its_footprint() {
        let floor = ParticleCollider {
            min: Vec3::new(-1.0, -1.0, -0.005),
            max: Vec3::new(1.0, 1.0, 0.005),
            restitution: 0.0,
            friction: Vec3::ZERO,
            rotation: Quat::IDENTITY,
        };
        let start = Vec3::new(0.0, 0.0, 0.5);
        let end = Vec3::new(0.0, 0.0, -0.5);
        let (normal, depth) = particle_box_contact(start, end, &floor).unwrap();
        assert_eq!(normal, Vec3::Z);
        assert!(((end + normal * depth).z - floor.max.z).abs() < 1.0e-6);
        assert!(particle_box_contact(start + Vec3::X * 2.0, end + Vec3::X * 2.0, &floor).is_none());
        assert!(particle_box_contact(Vec3::new(0.0, 0.0, 0.005), start, &floor).is_none());
    }

    #[test]
    fn soft_body_particle_friction_obeys_surface_axes_and_contact_load() {
        let floor = ParticleCollider {
            min: Vec3::new(-1.0, -1.0, -0.5),
            max: Vec3::new(1.0, 1.0, 0.0),
            restitution: 0.0,
            friction: Vec3::new(0.5, 0.0, 0.0),
            rotation: Quat::IDENTITY,
        };
        let space = SoftBodySpace::new(Transform::IDENTITY).unwrap();
        let project = |offset: Vec3, collider: ParticleCollider| {
            let start = Vec3::new(0.0, 0.0, 0.02);
            let mut particles = [Particle {
                previous: start,
                rest: start,
                position: start + offset,
                inverse_mass: 2.0,
            }];
            let mut scratch = ContactScratch::new(1);
            let colliders = [LocalCollider::new(collider, &space)];
            project_particle_contacts(
                &mut particles,
                &[0],
                &mut scratch,
                &space,
                &colliders,
                1.0 / 60.0,
            );
            (particles[0].position, scratch.points[0])
        };
        let (position, contact) = project(Vec3::new(0.04, 0.0, -0.04), floor);
        assert!((position.x - 0.03).abs() < 1.0e-6);
        assert!((contact.friction_correction.x + 0.01).abs() < 1.0e-6);
        assert!((contact.normal_correction.z - 0.02).abs() < 1.0e-6);

        let (position, contact) = project(Vec3::new(0.005, 0.0, -0.04), floor);
        assert!(position.x.abs() < 1.0e-6);
        assert!((contact.friction_correction.x + 0.005).abs() < 1.0e-6);
        let (position, contact) = project(Vec3::new(0.0, 0.04, -0.04), floor);
        assert_eq!(contact.friction_correction, Vec3::ZERO);
        assert!((position.y - 0.04).abs() < 1.0e-6);

        let (_, contact) = project(Vec3::new(0.04, 0.0, -0.01), floor);
        assert_eq!(contact.friction_correction, Vec3::ZERO);
        assert_eq!(contact.normal_correction, Vec3::ZERO);
    }

    #[test]
    fn soft_body_broad_phase_skips_distant_sweeps_and_keeps_rotated_impacts() {
        let floor = ParticleCollider {
            min: Vec3::new(-2.0, -2.0, -0.005),
            max: Vec3::new(2.0, 2.0, 0.005),
            restitution: 0.0,
            friction: Vec3::ZERO,
            rotation: Quat::IDENTITY,
        };
        let transform = Transform {
            translation: Vec3::new(0.0, 0.0, 2.0),
            rotation: Quat::from_euler_xyz(Vec3::new(0.4, 0.2, 0.1)),
            scale: Vec3::new(0.7, 1.3, -0.9),
        };
        let space = SoftBodySpace::new(transform).unwrap();
        let local = |world| space.local_vector(world - transform.translation);
        let colliders = [LocalCollider::new(floor, &space)];
        let start = local(Vec3::new(0.0, 0.0, 0.5));
        let far = local(Vec3::new(0.0, 0.0, 10.0));
        let mut particles = [Particle {
            rest: start,
            previous: far,
            position: far,
            inverse_mass: 1.0,
        }];
        let mut scratch = ContactScratch::new(1);
        let tests = project_particle_contacts(
            &mut particles,
            &[0],
            &mut scratch,
            &space,
            &colliders,
            1.0 / 60.0,
        );
        assert_eq!(tests, 0);
        assert!(scratch.active.is_empty());

        particles[0].previous = start;
        particles[0].position = local(Vec3::new(0.0, 0.0, -0.5));
        let tests = project_particle_contacts(
            &mut particles,
            &[0],
            &mut scratch,
            &space,
            &colliders,
            1.0 / 60.0,
        );
        assert_eq!(tests, 1);
        assert_eq!(scratch.active, vec![0]);
        assert!((space.to_world(particles[0].position).z - 0.0051).abs() < 1.0e-5);
    }

    #[test]
    fn soft_body_surface_weights_blend_four_cage_displacements() {
        let (_, tetrahedral) = single_tetrahedron();
        let cage = &tetrahedral.positions;
        let points = tetrahedral.boundary_vertices();
        let particles = cage
            .iter()
            .enumerate()
            .map(|(index, &rest)| {
                let rest = from_array(rest);
                Particle {
                    rest,
                    previous: rest,
                    position: rest + Vec3::Z * index as f32,
                    inverse_mass: 1.0,
                }
            })
            .collect::<Vec<_>>();
        let binding = SurfaceBinding::new([0.5, 0.5, 0.5], cage, &points);
        assert!((binding.displacement(&particles).z - 1.5).abs() < 1.0e-6);
        let exact = SurfaceBinding::new(cage[3], cage, &points);
        assert_eq!(exact.displacement(&particles), Vec3::Z * 3.0);
    }

    #[test]
    fn tetrahedral_soft_body_anchor_can_be_changed_live() {
        let (mesh, tetrahedral) = single_tetrahedron();
        let mut soft_body = SoftBodyState::new(
            &mesh,
            &tetrahedral,
            SoftBodySettings {
                anchor_bottom: true,
                gravity: false,
                ..SoftBodySettings::default()
            },
        )
        .unwrap();
        let forces = vec![Vec3::new(0.0, 0.0, 20.0); tetrahedral.positions.len()];
        soft_body.step(1.0 / 60.0, &forces, Transform::IDENTITY, &[]);
        for index in 0..3 {
            assert_eq!(
                soft_body.particles[index].position,
                soft_body.particles[index].rest
            );
        }
        soft_body.settings.anchor_bottom = false;
        soft_body.step(1.0 / 60.0, &forces, Transform::IDENTITY, &[]);
        assert!(soft_body.particles[0].inverse_mass > 0.0);
        assert_ne!(soft_body.particles[0].position, soft_body.particles[0].rest);
    }

    #[test]
    fn mobility_initialization_pins_minimum_x() {
        let field = MeshScalarField::mobility_for_mesh(&grid());
        assert_eq!(field.values[0], 0.0);
        assert_eq!(field.values[2], 0.0);
        assert_eq!(field.values[1], 1.0);
    }

    #[test]
    fn particle_mass_field_changes_inverse_mass_without_unpinning() {
        let mesh = grid();
        let field = MeshScalarField::mobility_for_mesh(&mesh);
        let mut cloth = ClothState::new(&mesh, &field, ClothSettings::default());
        cloth.sync_particle_masses(&field, &[1.0, 2.0, 1.0, 4.0]);
        assert_eq!(cloth.particles[0].inverse_mass, 0.0);
        assert!((cloth.particles[1].inverse_mass - 0.5).abs() < 1.0e-6);
        assert!((cloth.particles[3].inverse_mass - 0.25).abs() < 1.0e-6);
    }

    #[test]
    fn external_cartesian_force_moves_only_mobile_particles() {
        let mesh = grid();
        let field = MeshScalarField::mobility_for_mesh(&mesh);
        let mut cloth = ClothState::new(&mesh, &field, ClothSettings::default());
        let mut baseline = ClothState::new(&mesh, &field, ClothSettings::default());
        let forces = vec![Vec3::new(100.0, 0.0, 0.0); mesh.vertices.len()];
        let wind = WindField {
            enabled: false,
            ..WindField::default()
        };
        baseline.step(1.0 / 60.0, 0.0, &wind);
        cloth.step_with_forces(1.0 / 60.0, 0.0, &wind, Some(&forces));
        assert_eq!(cloth.snapshot.positions[0], mesh.vertices[0].position);
        assert_ne!(cloth.snapshot.positions[1], baseline.snapshot.positions[1]);
    }

    #[test]
    fn velocity_field_sets_mobile_velocity_without_moving_pins() {
        let mesh = grid();
        let field = MeshScalarField::mobility_for_mesh(&mesh);
        let mut cloth = ClothState::new(&mesh, &field, ClothSettings::default());
        let velocities = vec![Vec3::new(3.0, 0.0, 0.0); mesh.vertices.len()];
        let pinned_previous = cloth.particles[0].previous;
        cloth.apply_velocity_field(0.25, &velocities, 1.0, 0);
        assert_eq!(cloth.particles[0].previous, pinned_previous);
        let velocity = (cloth.particles[1].position - cloth.particles[1].previous) / 0.25;
        assert!((velocity.x - 3.0).abs() < 1.0e-6);
    }

    #[test]
    fn additive_velocity_field_accumulates_once_per_tick() {
        let mesh = grid();
        let field = MeshScalarField::mobility_for_mesh(&mesh);
        let mut cloth = ClothState::new(&mesh, &field, ClothSettings::default());
        let velocities = vec![Vec3::new(2.0, -1.0, 0.5); mesh.vertices.len()];
        let dt = 0.25;
        cloth.apply_velocity_field(dt, &velocities, 1.0, 1);
        cloth.apply_velocity_field(dt, &velocities, 1.0, 1);
        let velocity = (cloth.particles[1].position - cloth.particles[1].previous) / dt;
        assert!((velocity.x - 4.0).abs() < 1.0e-6);
        assert!((velocity.y + 2.0).abs() < 1.0e-6);
        assert!((velocity.z - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn velocity_field_advects_without_becoming_particle_momentum() {
        let mesh = grid();
        let field = MeshScalarField::mobility_for_mesh(&mesh);
        let mut cloth = ClothState::new(&mesh, &field, ClothSettings::default());
        let velocities = vec![Vec3::new(2.0, -1.0, 0.5); mesh.vertices.len()];
        let dt = 0.25;
        let before = cloth.particles[1].position;
        let momentum_before = cloth.particles[1].position - cloth.particles[1].previous;
        cloth.advect_velocity_field(dt, &velocities, 1.0);
        let displacement = cloth.particles[1].position - before;
        let momentum_after = cloth.particles[1].position - cloth.particles[1].previous;
        assert!((displacement.x - 0.5).abs() < 1.0e-6);
        assert!((displacement.y + 0.25).abs() < 1.0e-6);
        assert!((displacement.z - 0.125).abs() < 1.0e-6);
        assert_eq!(momentum_after, momentum_before);
        assert_eq!(
            cloth.particles[0].position,
            from_array(mesh.vertices[0].position)
        );
    }

    #[test]
    fn damping_monotonically_reduces_particle_velocity() {
        let mesh = grid();
        let field = MeshScalarField::mobility_for_mesh(&mesh);
        let mut undamped_settings = ClothSettings::default();
        undamped_settings.damping = 0.0;
        let mut damped_settings = undamped_settings.clone();
        damped_settings.damping = 0.5;
        let mut undamped = ClothState::new(&mesh, &field, undamped_settings);
        let mut damped = ClothState::new(&mesh, &field, damped_settings);
        let initial = vec![Vec3::new(1.0, 0.0, 0.0); mesh.vertices.len()];
        let dt = 1.0 / 60.0;
        undamped.apply_velocity_field(dt, &initial, 1.0, 0);
        damped.apply_velocity_field(dt, &initial, 1.0, 0);
        let wind = WindField {
            enabled: false,
            ..WindField::default()
        };
        undamped.step_with_fields(dt, 0.0, &wind, None, false);
        damped.step_with_fields(dt, 0.0, &wind, None, false);
        let undamped_speed =
            (undamped.particles[1].position - undamped.particles[1].previous).length() / dt;
        let damped_speed =
            (damped.particles[1].position - damped.particles[1].previous).length() / dt;
        assert!(damped_speed < undamped_speed);
    }

    #[test]
    fn imported_mobility_takes_precedence_and_is_sanitized() {
        let mut mesh = grid();
        mesh.vertex_scalar_fields.insert(
            "dynamics.mobility".into(),
            VertexScalarField {
                values: vec![-1.0, 0.25, f32::NAN, 2.0],
            },
        );
        let field = MeshScalarField::mobility_for_mesh(&mesh);
        assert_eq!(field.values, vec![0.0, 0.25, 0.0, 1.0]);
    }

    #[test]
    fn paint_replace_and_subtract_are_bounded() {
        let mut field = MeshScalarField::mobility_for_mesh(&grid());
        field.paint([(0, 1.0)], 1.0, 0.5, PaintMode::Replace);
        assert_eq!(field.values[0], 0.5);
        field.paint([(0, 1.0)], 2.0, 1.0, PaintMode::Subtract);
        assert_eq!(field.values[0], 0.0);
    }

    #[test]
    fn paint_smooth_moves_values_toward_stroke_average() {
        let mut field = MeshScalarField::mobility_for_mesh(&grid());
        let original_revision = field.revision;
        field.values = vec![0.0, 1.0, 0.0, 1.0];
        field.paint([(0, 1.0), (1, 1.0)], 0.0, 1.0, PaintMode::Smooth);
        assert_eq!(field.values[0], 0.5);
        assert_eq!(field.values[1], 0.5);
        assert_eq!(field.revision, original_revision + 1);

        let revision = field.revision;
        field.paint([(99, 1.0)], 1.0, 1.0, PaintMode::Replace);
        assert_eq!(field.revision, revision);
    }

    #[test]
    fn cloth_keeps_pinned_vertices_fixed() {
        let mesh = grid();
        let field = MeshScalarField::mobility_for_mesh(&mesh);
        let mut cloth = ClothState::new(&mesh, &field, ClothSettings::default());
        for step in 0..10 {
            cloth.step(1.0 / 60.0, step as f32 / 60.0, &WindField::default());
        }
        assert_eq!(cloth.snapshot.positions[0], mesh.vertices[0].position);
        assert_ne!(cloth.snapshot.positions[1], mesh.vertices[1].position);
    }

    #[test]
    fn mobility_sync_applies_particle_mass_changes() {
        let mesh = grid();
        let field = MeshScalarField::mobility_for_mesh(&mesh);
        let mut cloth = ClothState::new(&mesh, &field, ClothSettings::default());
        let before = cloth.particles[1].inverse_mass;
        cloth.settings.particle_mass *= 2.0;
        cloth.sync_mobility(&field);
        assert!((cloth.particles[1].inverse_mass - before * 0.5).abs() < 1.0e-6);
    }

    #[test]
    fn cloth_ignores_invalid_and_degenerate_triangles() {
        let mut mesh = grid();
        mesh.primitives[0].indices.extend([0, 0, 1, 0, 1, 99]);
        let field = MeshScalarField::mobility_for_mesh(&mesh);
        let mut cloth = ClothState::new(&mesh, &field, ClothSettings::default());
        cloth.step(1.0 / 60.0, 0.0, &WindField::default());
        assert_eq!(cloth.triangles.len(), 2);
        assert!(
            cloth
                .snapshot
                .positions
                .iter()
                .flatten()
                .all(|component| component.is_finite())
        );
    }

    #[test]
    fn publishing_cloth_preserves_non_cloth_normals() {
        let mut mesh = grid();
        mesh.vertices.push(Vertex {
            position: [2.0, 0.0, 0.0],
            normal: [1.0, 0.0, 0.0],
            ..Vertex::default()
        });
        mesh.primitives.push(Primitive {
            name: "pole".into(),
            indices: vec![4, 4, 4],
            ..Primitive::default()
        });
        let field = MeshScalarField::mobility_for_mesh(&mesh);
        let mut cloth = ClothState::new(&mesh, &field, ClothSettings::default());
        cloth.step(1.0 / 60.0, 0.0, &WindField::default());
        assert_eq!(cloth.snapshot.normals[4], [1.0, 0.0, 0.0]);
    }

    #[test]
    fn heatmap_marks_invalid_values_as_debug_magenta() {
        assert_eq!(heatmap(f32::NAN, 0.0, 1.0), [1.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn generated_flag_field_drives_finite_cloth_when_fixture_exists() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../appdata/models/Tripo/flag_model.glb");
        if !path.is_file() {
            return;
        }
        let mesh = zerofps_assets::import_file(path).expect("generated flag imports");
        let field = MeshScalarField::mobility_for_mesh(&mesh);
        let fixed = field
            .values
            .iter()
            .enumerate()
            .find_map(|(index, value)| (*value == 0.0).then_some(index))
            .unwrap();
        let free = field
            .values
            .iter()
            .enumerate()
            .find_map(|(index, value)| (*value >= 1.0).then_some(index))
            .unwrap();
        let mut cloth = ClothState::new(&mesh, &field, ClothSettings::default());
        for step in 0..30 {
            cloth.step(1.0 / 60.0, step as f32 / 60.0, &WindField::default());
        }
        assert_eq!(
            cloth.snapshot.positions[fixed],
            mesh.vertices[fixed].position
        );
        assert_ne!(cloth.snapshot.positions[free], mesh.vertices[free].position);
        assert!(
            cloth
                .snapshot
                .positions
                .iter()
                .flatten()
                .all(|value| value.is_finite())
        );
    }
}
