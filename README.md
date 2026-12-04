# ⚠️ ZeroFPS-Project ⚠️ (WARNING: Vibe Coded Project)
## Rendering at the speed of static images.

This project is born to create a game engine from scratch in Rust, but in the process has been created a nice static postcard simulator...

![ZeroFPS Project editor viewport](panels/clip.gif)

ZeroFPS now includes a Vulkan-powered viewport and node compositor. Texture graphs stay GPU-resident, execute asynchronously, preserve `RGBA32Float` values between nodes, and clamp only when connected to an object color output. The same graph contract has a deterministic CPU implementation and automatic fallback.

![ZeroFPS Project editor compositing](panels/clip_globe.gif)

## Goals

- [x] Build a responsive Rust engine/editor with isolated input, rendering, import, and dialog work.
- [x] Provide a 3D scene editor backed by a shared hierarchical transform and cascading-attribute model.
- [x] Import GLB/glTF, OBJ, PLY, and STL, with reversible small-hole mesh repair.
- [x] Render textured meshes using depth buffering, diffuse/toon materials, smooth normals, and perspective/orthographic cameras.
- [x] Save portable `.zfp` projects containing readable scene settings and copied assets.
- [x] Author node-based texture graphs and apply color/channel operations to object textures.
- [x] Render the viewport through Vulkan with GPU-resident color and depth targets.
- [x] Evaluate complete compositor graphs on the GPU without intermediate CPU readback.
- [x] Preserve unbounded floating-point texture values between nodes and clamp at color-output boundaries.
- [x] Keep CPU and Vulkan compositor implementations in parity, with asynchronous workers and CPU fallback.
- [x] Validate the Vulkan renderer and compositor on NVIDIA RTX hardware.
- [ ] Complete compositor evaluation and add typed physical fields, normalization, units, and UV/object/world-space mapping.
- [ ] Simulate heat diffusion, thermal emission, IR reflection, and night-vision sensors.
- [ ] Support skeletal animation, ragdolls, and modular physics.
- [ ] Add replaceable cameras, lights, post-processing pipelines, and explicit GPU asset streaming.
- [ ] Create a concise Rust-based scripting language and compile scripts into games.
- [ ] Provide an in-app custom HUD creator.
- [ ] Compile, launch, and debug standalone native Rust games with editor telemetry.
- [ ] Make multiplayer native through concise authoritative server and scripting APIs.
- [ ] Stabilize replaceable subsystem contracts and document the complete game-creation workflow.

## Run

This Rust game engine rewritten from scratch can be compiled and run with:

```bash
cargo run -p zerofps-editor
```

### Control the editor through MCP

On Linux, Zero FPS starts the local MCP bridge when the editor opens. The
**MCP enabled** badge beside the GPU/CPU badge confirms the connection is
available. Use **Settings → Enable MCP** to stop or restart it for the
current session.

Keep that window open. Configure your MCP client to launch the built editor
binary as a stdio server. Use the absolute path to this checkout and the same
user session (`XDG_RUNTIME_DIR`) for both processes:

```json
{
  "mcpServers": {
    "zerofps": {
      "command": "/absolute/path/to/ZeroFPS-Project/target/debug/zerofps-editor",
      "args": ["--mcp-server"]
    }
  }
}
```

`tools/list` is available even when the editor is closed. Each tool call uses
the running editor's scene over a private Unix socket. Enable the bridge only
for trusted local clients. One editor per user session can expose the bridge.

For a drop test, use `editor_status`, `scene_add` (`floor` and `sphere`),
`scene_transform` to position the sphere, and `collider_set` for the two rigid
colliders. Use `graph_catalog` and `graph_list` to discover node kinds, IDs
and ports, `graph_add` and `graph_simulator` to configure the rigid simulator,
and `simulation` to step, run or reset it. `project_save` writes a portable
`.zfp`; existing files require `overwrite: true`. For imported meshes, wait
for `pending_imports` in `editor_status` before operating on the mesh or saving.

`tetrahedralize` and `soft_body` configure the deformable solver. For a
soft-body drop, add a `box` or `flat` collider to the floor, enable gravity,
and set `anchor_bottom: false`. Contact uses the rigid collider's world
bounding box and acts on the soft body's particles. The soft body's contact
does not push the rigid collider back. Saving a project records which soft
bodies are enabled and their cage resolutions. On load, the editor rebuilds
their cages from the bundled meshes and starts at the rest pose.
The `Voxels` setting controls the simulation cage independently of the visible
mesh. The default resolution is 12, with 8, 16 and 24 as nearby alternatives.
Only the external cage particles are tested for contact, and each render
vertex blends displacements from up to four of those particles. The
inspector and `soft_body_stats` report cage particles, tetrahedra, contact
points and eligible rigid colliders.
Contact friction uses the rigid collider's directional friction coefficients.
Each boundary particle's tangential correction is limited by its estimated
normal reaction. `soft_body_contact_forces` reports the latest world-space
normal and friction force estimates per contacting particle.
The soft-body contact solver rejects distant swept particle segments against
conservative collider bounds before running the detailed contact test.
`soft_body_stats` reports `collision_tests_last_step` for the detailed tests.

The experimental Vulkan soft-body solver is enabled by default in Vulkan mode.
Uncheck **Settings → GPU Soft Body** to use the CPU solver with the Vulkan
viewport. This preference is saved with the project. CPU device mode always
uses the CPU solver.

Particles, constraints, contact response and skinning run on Vulkan compute.
The shaded viewport and its GPU shadow passes draw the skinned buffers in
device memory. The editor sends settings, collider changes and paint updates.
There is no per-frame mesh readback. The CPU soft-body path remains the
reference for wireframe geometry inspection and per-particle force telemetry.
Switching solvers starts soft bodies from rest.

For quick drop tests, enable **Gravity** below **Transform** in the inspector
on a cube, sphere or floor. Built-in primitives get a fitted collider if they
need one. Leave gravity off on the supporting floor and add a collider to it.
Existing motion graphs retain control of the objects they drive.

For soft bodies, **Gravity**, **Spring force** and **Spring damping** are
per-object. Spring force sets the stiffness of each tetrahedral edge; zero
disables the elastic force. Spring damping dissipates motion along each edge
without damping rigid translation. **Global drag** and volume compliance are
separate settings.

To test the interface itself, discover visible controls with
`ui_list_controls`, then use `ui_press` with a control such as
`simulation.toggle` or `simulation.reset`. The command returns a click
receipt only when the rendered widget handles the accessibility input.
Check `ui_telemetry` for click receipts and elapsed simulation time, and
`viewport_inspect` for the geometry in the last presented frame.
`viewport_capture` reads back the composited viewport pixels and can save
them to a new PNG for before-and-after checks.

Each MCP session writes local diagnostics to
`target/zerofps-mcp-sessions/<session>/events.jsonl`. In the editor, use
**Settings → Copy MCP log path**. An MCP client can use `mcp_session_log`
to locate that file and read recent events, including UI clicks and failures.
