//! Opt-in local editor control. The MCP client owns the stdio process, while
//! the GUI owns the scene and executes commands on its normal update thread.

use super::*;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::{
    fs::{self, DirBuilder, File, TryLockError},
    io::{self, BufRead, BufReader, BufWriter},
    os::unix::{
        fs::{DirBuilderExt, FileTypeExt, OpenOptionsExt, PermissionsExt},
        net::{UnixListener, UnixStream},
    },
    path::Path,
};

const MAX_LINE: u64 = 256 * 1024;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
type Reply = Result<Value, String>;

fn unix_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

struct SessionLog {
    folder: PathBuf,
    entries: Mutex<SessionLogEntries>,
}

struct SessionLogEntries {
    file: BufWriter<File>,
    recent: VecDeque<Value>,
    write_error: Option<String>,
}

impl SessionLog {
    fn create(root: &Path) -> io::Result<Self> {
        fs::create_dir_all(root)?;
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let session = format!("{}-{nonce}", std::process::id());
        let folder = std::path::absolute(root.join(session))?;
        DirBuilder::new().mode(0o700).create(&folder)?;
        let file = File::options()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(folder.join("events.jsonl"))?;
        let log = Self {
            folder,
            entries: Mutex::new(SessionLogEntries {
                file: BufWriter::new(file),
                recent: VecDeque::new(),
                write_error: None,
            }),
        };
        log.record(json!({"event": "session_started"}));
        Ok(log)
    }

    fn record(&self, mut event: Value) {
        event["unix_ms"] = json!(unix_millis());
        let Ok(mut entries) = self.entries.lock() else {
            return;
        };
        if let Err(error) = write_message(&mut entries.file, &event) {
            entries.write_error = Some(error.to_string());
        }
        if entries.recent.len() == 64 {
            entries.recent.pop_front();
        }
        entries.recent.push_back(event);
    }

    fn snapshot(&self) -> Reply {
        let entries = self.entries.lock().map_err(error_string)?;
        Ok(json!({
            "folder": self.folder, "file": self.folder.join("events.jsonl"),
            "recent": entries.recent, "write_error": entries.write_error
        }))
    }
}

fn socket_path() -> io::Result<PathBuf> {
    let runtime = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .ok_or_else(|| io::Error::other("Set XDG_RUNTIME_DIR to a private runtime directory"))?;
    check_private_directory(&runtime)?;
    let directory = runtime.join("zerofps-mcp");
    match DirBuilder::new().mode(0o700).create(&directory) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error),
    }
    check_private_directory(&directory)?;
    Ok(directory.join("editor.sock"))
}

fn check_private_directory(path: &Path) -> io::Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.is_dir() || metadata.permissions().mode() & 0o077 != 0 {
        return Err(io::Error::other(
            "ZeroFPS MCP requires a private runtime directory",
        ));
    }
    Ok(())
}

fn read_message(reader: &mut impl BufRead) -> io::Result<Option<Value>> {
    let mut line = Vec::new();
    if reader.take(MAX_LINE + 1).read_until(b'\n', &mut line)? == 0 {
        return Ok(None);
    }
    if line.len() as u64 > MAX_LINE || !line.ends_with(b"\n") {
        return Err(io::Error::other(
            "Message must be a newline-terminated JSON line under 256 KiB",
        ));
    }
    serde_json::from_slice(&line)
        .map(Some)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

fn write_message(writer: &mut impl Write, value: &Value) -> io::Result<()> {
    serde_json::to_writer(&mut *writer, value)?;
    writer.write_all(b"\n")?;
    writer.flush()
}

struct Request {
    name: String,
    arguments: Value,
    deadline: Instant,
    reply: mpsc::SyncSender<Reply>,
}

struct UiControl {
    widget: egui::Id,
    label: &'static str,
    enabled: bool,
    rect: egui::Rect,
}

struct UiPress {
    name: String,
    widget: egui::Id,
    reply: mpsc::SyncSender<Reply>,
    click_sequence: Option<u64>,
}

struct ViewportCapture {
    request: Request,
    rect: Option<egui::Rect>,
    pixels_per_point: f32,
    revision: Option<u64>,
    token: Arc<u8>,
}

#[derive(Default)]
pub(super) struct UiControls {
    visible: BTreeMap<&'static str, UiControl>,
    presses: VecDeque<Value>,
    pending: Option<UiPress>,
    sequence: u64,
    viewport_rect: Option<egui::Rect>,
    capture: Option<ViewportCapture>,
}

impl UiControls {
    fn press(&mut self, ctx: &egui::Context, request: Request) {
        let target = field::<String>(&request.arguments, "control").and_then(|name| {
            let control = self
                .visible
                .get(name.as_str())
                .ok_or("Control is not visible")?;
            if !control.enabled {
                return Err("Control is disabled".into());
            }
            Ok((name, control.widget))
        });
        let (name, widget) = match target {
            Ok(target) => target,
            Err(error) => {
                let _ = request.reply.send(Err(error));
                return;
            }
        };
        // Use egui's accessibility input path. Button handlers still run
        // only if the corresponding widget reports Response::clicked().
        ctx.input_mut(|input| {
            input.events.push(egui::Event::AccessKitActionRequest(
                egui::accesskit::ActionRequest {
                    action: egui::accesskit::Action::Click,
                    target: widget.value().into(),
                    data: None,
                },
            ));
        });
        self.pending = Some(UiPress {
            name,
            widget,
            reply: request.reply,
            click_sequence: None,
        });
    }

    pub(super) fn clear_visible(&mut self) {
        self.visible.clear();
        self.viewport_rect = None;
    }

    pub(super) fn set_viewport_rect(&mut self, rect: egui::Rect) {
        self.viewport_rect = Some(rect);
    }

    fn request_capture(&mut self, request: Request) {
        if self.capture.is_some() {
            let _ = request
                .reply
                .send(Err("A viewport capture is already pending".into()));
            return;
        }
        self.capture = Some(ViewportCapture {
            request,
            rect: None,
            pixels_per_point: 1.0,
            revision: None,
            token: Arc::new(0),
        });
    }

    pub(super) fn capture_after_draw(&mut self, ctx: &egui::Context, revision: Option<u64>) {
        let Some(capture) = self
            .capture
            .as_mut()
            .filter(|capture| capture.rect.is_none())
        else {
            return;
        };
        let Some(rect) = self.viewport_rect.filter(|_| revision.is_some()) else {
            let capture = self.capture.take().unwrap();
            let _ = capture
                .request
                .reply
                .send(Err("No scene viewport was drawn".into()));
            return;
        };
        capture.rect = Some(rect);
        capture.pixels_per_point = ctx.pixels_per_point();
        capture.revision = revision;
        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::new(
            capture.token.clone(),
        )));
    }

    pub(super) fn poll_capture(&mut self, ctx: &egui::Context) {
        let Some(capture) = self.capture.as_ref() else {
            return;
        };
        let image = ctx.input(|input| {
            input.events.iter().find_map(|event| {
                let egui::Event::Screenshot {
                    user_data, image, ..
                } = event
                else {
                    return None;
                };
                let token = user_data.data.as_ref()?.downcast_ref::<Arc<u8>>()?;
                Arc::ptr_eq(token, &capture.token).then(|| image.clone())
            })
        });
        if image.is_none() && Instant::now() < capture.request.deadline {
            return;
        }
        let capture = self.capture.take().unwrap();
        let result = if let Some(image) = image {
            capture.encode(&image)
        } else {
            Err("Viewport screenshot did not arrive in time".into())
        };
        let _ = capture.request.reply.send(result);
    }

    pub(super) fn observe(
        &mut self,
        name: &'static str,
        label: &'static str,
        response: &egui::Response,
        simulation_time: f32,
    ) {
        if !response.interact_rect.is_positive() {
            return;
        }
        self.visible.insert(
            name,
            UiControl {
                widget: response.id,
                label,
                enabled: response.enabled(),
                rect: response.interact_rect,
            },
        );
        if response.clicked() {
            self.sequence += 1;
            let from_mcp = if let Some(press) = self.pending.as_mut()
                && press.name == name
                && press.widget == response.id
            {
                press.click_sequence = Some(self.sequence);
                true
            } else {
                false
            };
            if self.presses.len() == 64 {
                self.presses.pop_front();
            }
            self.presses.push_back(json!({
                "sequence": self.sequence, "control": name,
                "source": if from_mcp { "mcp_accesskit" } else { "editor_input" },
                "simulation_time_at_click": simulation_time,
            }));
        }
    }

    pub(super) fn finish_press(&mut self, running: bool, time: f32) {
        if let Some(press) = self.pending.take() {
            let result = press
                .click_sequence
                .map(|sequence| {
                    json!({
                        "control": press.name, "clicked": true, "sequence": sequence,
                        "running": running, "simulation_time": time
                    })
                })
                .ok_or("The rendered widget did not accept the click".to_owned());
            let _ = press.reply.send(result);
        }
    }

    fn list(&self) -> Value {
        json!({"controls": self.visible.iter().map(|(name, control)| json!({
            "control": name, "label": control.label, "enabled": control.enabled,
            "rect": [control.rect.min.x, control.rect.min.y, control.rect.max.x, control.rect.max.y]
        })).collect::<Vec<_>>()})
    }
}

impl ViewportCapture {
    fn encode(&self, image: &egui::ColorImage) -> Reply {
        use std::hash::Hasher;
        let rect = self.rect.ok_or("Missing viewport rectangle")?;
        let pixel = |point: f32, limit: usize| {
            (point * self.pixels_per_point)
                .round()
                .clamp(0.0, limit as f32) as usize
        };
        let left = pixel(rect.left(), image.size[0]);
        let right = pixel(rect.right(), image.size[0]);
        let top = pixel(rect.top(), image.size[1]);
        let bottom = pixel(rect.bottom(), image.size[1]);
        if right <= left || bottom <= top {
            return Err("The viewport is outside the captured window".into());
        }
        let mut pixels = Vec::with_capacity((right - left) * (bottom - top) * 4);
        for y in top..bottom {
            let start = y * image.size[0];
            for color in &image.pixels[start + left..start + right] {
                pixels.extend_from_slice(&color.to_srgba_unmultiplied());
            }
        }
        let mut hasher = std::hash::DefaultHasher::new();
        hasher.write(&pixels);
        let path = if self.request.arguments.get("path").is_some() {
            let path = local_path(&self.request.arguments, &["png"])?;
            let mut output = io::BufWriter::new(
                File::options()
                    .write(true)
                    .create_new(true)
                    .open(&path)
                    .map_err(error_string)?,
            );
            let rgba =
                image::RgbaImage::from_raw((right - left) as u32, (bottom - top) as u32, pixels)
                    .ok_or("Invalid captured image dimensions")?;
            image::DynamicImage::ImageRgba8(rgba)
                .write_to(&mut output, image::ImageFormat::Png)
                .map_err(error_string)?;
            output.flush().map_err(error_string)?;
            Some(path)
        } else {
            None
        };
        Ok(
            json!({"width":right-left, "height":bottom-top, "frame_revision":self.revision,
            "pixel_hash":format!("{:016x}", hasher.finish()), "saved":path}),
        )
    }
}

pub(super) struct Bridge {
    path: PathBuf,
    receiver: mpsc::Receiver<Request>,
    stop: Arc<AtomicBool>,
    _lock: File,
    log: Result<Arc<SessionLog>, String>,
    last_editor_log: usize,
    last_ui_click: u64,
}

impl Bridge {
    pub(super) fn start(ctx: egui::Context) -> io::Result<Self> {
        Self::start_at(
            socket_path()?,
            ctx,
            Path::new("target/zerofps-mcp-sessions"),
        )
    }

    fn start_at(path: PathBuf, ctx: egui::Context, log_root: &Path) -> io::Result<Self> {
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path.with_extension("lock"))?;
        lock.try_lock().map_err(|error| match error {
            TryLockError::WouldBlock => {
                io::Error::other("MCP is already enabled in another Zero FPS window")
            }
            TryLockError::Error(error) => error,
        })?;
        match fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.file_type().is_socket() => match UnixStream::connect(&path) {
                Ok(_) => {
                    return Err(io::Error::other(
                        "An editor is already listening on the MCP socket",
                    ));
                }
                Err(error) if error.kind() == io::ErrorKind::ConnectionRefused => {
                    fs::remove_file(&path)?
                }
                Err(error) => return Err(error),
            },
            Ok(_) => {
                return Err(io::Error::other(
                    "The MCP socket path is occupied by a non-socket file",
                ));
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        let listener = UnixListener::bind(&path)?;
        let (sender, receiver) = mpsc::sync_channel(4);
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let log = SessionLog::create(log_root)
            .map(Arc::new)
            .map_err(error_string);
        let worker_log = log.as_ref().ok().cloned();
        let bridge = Self {
            path,
            receiver,
            stop,
            _lock: lock,
            log,
            last_editor_log: 0,
            last_ui_click: 0,
        };
        listener.set_nonblocking(true)?;
        std::thread::Builder::new()
            .name("zerofps-mcp".into())
            .spawn(move || {
                while !stopped.load(Ordering::Acquire) {
                    let mut stream = match listener.accept() {
                        Ok((stream, _)) => stream,
                        Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                            std::thread::park_timeout(Duration::from_millis(20));
                            continue;
                        }
                        Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    };
                    if stream.set_nonblocking(false).is_err() {
                        continue;
                    }
                    let result = forward(&mut stream, &sender, &ctx, worker_log.as_deref());
                    let payload = match result {
                        Ok(value) => json!({"value": value}),
                        Err(error) => json!({"error": error}),
                    };
                    let _ = write_message(&mut stream, &payload);
                }
            })?;
        Ok(bridge)
    }

    pub(super) fn poll(&mut self, app: &mut EditorApp, ctx: &egui::Context) {
        if let Ok(log) = &self.log {
            let first = self.last_editor_log.min(app.logs.len());
            for entry in &app.logs[first..] {
                if matches!(
                    entry.level,
                    "ERROR" | "WARN" | "SIM" | "SOFT BODY" | "VOXEL" | "TETRA"
                ) {
                    log.record(json!({"event": "editor_log", "level": entry.level, "message": entry.message}));
                }
            }
            self.last_editor_log = app.logs.len();
            for click in &app.mcp_ui.presses {
                let Some(sequence) = click["sequence"].as_u64() else {
                    continue;
                };
                if sequence > self.last_ui_click {
                    self.last_ui_click = sequence;
                    log.record(json!({"event": "ui_click", "click": click}));
                }
            }
        }
        if let Ok(request) = self.receiver.try_recv()
            && Instant::now() < request.deadline
        {
            if request.name == "ui_press" {
                app.mcp_ui.press(ctx, request);
            } else if request.name == "viewport_capture" {
                app.mcp_ui.request_capture(request);
            } else if request.name == "mcp_session_log" {
                let result = self
                    .log
                    .as_ref()
                    .map_err(Clone::clone)
                    .and_then(|log| log.snapshot());
                let _ = request.reply.send(result);
            } else {
                let _ = request
                    .reply
                    .send(execute(app, ctx, &request.name, request.arguments));
            }
        }
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        if let Ok(log) = &self.log {
            log.record(json!({"event": "session_stopped"}));
        }
        self.stop.store(true, Ordering::Release);
        let _ = fs::remove_file(&self.path);
    }
}

impl EditorApp {
    pub(super) fn set_mcp_enabled(&mut self, enabled: bool, ctx: &egui::Context) {
        self.mcp_start_error = None;
        if !enabled {
            self.mcp_bridge = None;
        } else if self.mcp_bridge.is_none() {
            match Bridge::start(ctx.clone()) {
                Ok(bridge) => self.mcp_bridge = Some(bridge),
                Err(error) => self.mcp_start_error = Some(error.to_string()),
            }
        }
    }

    pub(super) fn mcp_status_badge(&self, ui: &mut egui::Ui) {
        if self.mcp_bridge.is_some() {
            ui.label(
                RichText::new(" MCP enabled ")
                    .monospace()
                    .strong()
                    .small()
                    .color(Color32::from_rgb(182, 255, 205))
                    .background_color(Color32::from_rgb(42, 112, 70)),
            )
            .on_hover_text("Listening for local MCP clients");
        } else if let Some(error) = &self.mcp_start_error {
            ui.label(
                RichText::new("MCP unavailable")
                    .small()
                    .color(Color32::LIGHT_RED),
            )
            .on_hover_text(error);
        } else {
            ui.label(RichText::new("MCP off").small().weak())
                .on_hover_text("Enable local MCP access in Settings");
        }
    }

    pub(super) fn mcp_settings_ui(&mut self, ui: &mut egui::Ui) {
        ui.strong("AI integration");
        let mut enabled = self.mcp_bridge.is_some();
        if ui.checkbox(&mut enabled, "Enable MCP").changed() {
            self.set_mcp_enabled(enabled, ui.ctx());
        }
        if let Some(error) = &self.mcp_start_error {
            ui.colored_label(Color32::LIGHT_RED, error);
        } else if self.mcp_bridge.is_some() {
            ui.small("Listening for local MCP clients");
            let bridge = self.mcp_bridge.as_ref().unwrap();
            match &bridge.log {
                Ok(log) => {
                    if ui.button("Copy MCP log path").clicked() {
                        ui.ctx()
                            .copy_text(log.folder.join("events.jsonl").display().to_string());
                    }
                }
                Err(error) => {
                    ui.small(format!("Session logging unavailable: {error}"));
                }
            }
        } else {
            ui.small("Let trusted local AI clients control this editor");
        }
        ui.separator();
    }
}

fn forward(
    stream: &mut UnixStream,
    sender: &mpsc::SyncSender<Request>,
    ctx: &egui::Context,
    log: Option<&SessionLog>,
) -> Reply {
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .map_err(error_string)?;
    stream
        .set_write_timeout(Some(Duration::from_secs(2)))
        .map_err(error_string)?;
    let message = read_message(&mut BufReader::new(&mut *stream))
        .map_err(error_string)?
        .ok_or("Missing editor request")?;
    let name = message["name"]
        .as_str()
        .ok_or("Missing tool name")?
        .to_owned();
    let (reply, result) = mpsc::sync_channel(1);
    sender
        .try_send(Request {
            name: name.clone(),
            arguments: message["arguments"].clone(),
            deadline: Instant::now() + REQUEST_TIMEOUT,
            reply,
        })
        .map_err(error_string)?;
    ctx.request_repaint();
    let result = result.recv_timeout(REQUEST_TIMEOUT).unwrap_or_else(|_| {
        Err("Editor did not reply in time; check editor_status before retrying".to_owned())
    });
    if let Some(log) = log {
        let error = result.as_ref().err();
        if error.is_some()
            || !matches!(
                name.as_str(),
                "editor_status"
                    | "ui_telemetry"
                    | "viewport_inspect"
                    | "scene_list"
                    | "soft_body_stats"
                    | "soft_body_contact_forces"
                    | "mcp_session_log"
                    | "ui_list_controls"
            )
        {
            log.record(
                json!({"event": "mcp_tool", "tool": name, "ok": error.is_none(), "error": error}),
            );
        }
    }
    result
}

fn call_editor(name: &str, arguments: &Value) -> Reply {
    call_editor_at(&socket_path().map_err(error_string)?, name, arguments)
}

fn call_editor_at(path: &Path, name: &str, arguments: &Value) -> Reply {
    let mut stream = UnixStream::connect(path).map_err(|error| {
        format!("Cannot reach ZeroFPS. In the editor, turn on Settings → Enable MCP. {error}")
    })?;
    stream
        .set_read_timeout(Some(REQUEST_TIMEOUT + Duration::from_secs(3)))
        .map_err(error_string)?;
    stream
        .set_write_timeout(Some(Duration::from_secs(2)))
        .map_err(error_string)?;
    write_message(&mut stream, &json!({"name": name, "arguments": arguments}))
        .map_err(error_string)?;
    let message = read_message(&mut BufReader::new(stream))
        .map_err(error_string)?
        .ok_or("Editor disconnected")?;
    match message.get("error").and_then(Value::as_str) {
        Some(error) => Err(error.into()),
        None => message
            .get("value")
            .cloned()
            .ok_or("Invalid editor reply".into()),
    }
}

pub(super) fn serve_stdio() -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut initialized = false;
    loop {
        let request = match read_message(&mut input) {
            Ok(Some(request)) => request,
            Ok(None) => return Ok(()),
            Err(error) if error.kind() == io::ErrorKind::InvalidData => {
                write_message(&mut output, &rpc_error(Value::Null, -32700, "Invalid JSON"))?;
                continue;
            }
            Err(error) => return Err(error),
        };
        if let Some(response) = dispatch(request, &mut initialized, call_editor) {
            write_message(&mut output, &response)?;
        }
    }
}

fn rpc_error(id: Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

fn dispatch(
    request: Value,
    initialized: &mut bool,
    call: impl FnOnce(&str, &Value) -> Reply,
) -> Option<Value> {
    let id = request.get("id").cloned();
    let method = request["method"].as_str();
    if request["jsonrpc"] != "2.0" || method.is_none() {
        return Some(rpc_error(
            id.unwrap_or(Value::Null),
            -32600,
            "Invalid request",
        ));
    }
    let id = id?;
    let result = match method? {
        "initialize" => {
            let version = request["params"]["protocolVersion"].as_str();
            let version = match version {
                Some(version @ ("2024-11-05" | "2025-03-26" | "2025-06-18" | "2025-11-25")) => {
                    version
                }
                _ => "2025-11-25",
            };
            *initialized = true;
            json!({"protocolVersion": version, "capabilities": {"tools": {}},
                "serverInfo": {"name": "zerofps", "version": env!("CARGO_PKG_VERSION")}})
        }
        "ping" => json!({}),
        _ if !*initialized => return Some(rpc_error(id, -32002, "Initialize MCP first")),
        "tools/list" => json!({"tools": tools()}),
        "tools/call" => {
            let params = &request["params"];
            let Some(name) = params["name"].as_str() else {
                return Some(rpc_error(id, -32602, "Expected params.name"));
            };
            if !tools().iter().any(|tool| tool["name"] == name) {
                return Some(rpc_error(id, -32602, "Unknown ZeroFPS tool"));
            }
            let arguments = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            if !arguments.is_object() {
                return Some(rpc_error(id, -32602, "Expected an arguments object"));
            }
            match call(name, &arguments) {
                Ok(value) => {
                    json!({"content": [{"type": "text", "text": value.to_string()}], "isError": false})
                }
                Err(error) => {
                    json!({"content": [{"type": "text", "text": error}], "isError": true})
                }
            }
        }
        _ => return Some(rpc_error(id, -32601, "Method not found")),
    };
    Some(json!({"jsonrpc": "2.0", "id": id, "result": result}))
}

fn tools() -> Vec<Value> {
    let string = json!({"type": "string"});
    let boolean = json!({"type": "boolean"});
    let number = json!({"type": "number"});
    let index = json!({"type": "integer", "minimum": 0});
    let object = json!({"type": "object", "required": ["slot", "generation"],
        "properties": {"slot": index, "generation": index}});
    let vec3 = json!({"type": "array", "items": number, "minItems": 3, "maxItems": 3});
    let choices = |values: &[&str]| json!({"type": "string", "enum": values});
    let tool = |name, description, properties, required: &[&str]| {
        json!({
            "name": name, "description": description,
            "inputSchema": {"type": "object", "properties": properties, "required": required}
        })
    };
    vec![
        tool(
            "editor_status",
            "Inspect project, selection, pending imports and simulation state",
            json!({}),
            &[],
        ),
        tool(
            "mcp_session_log",
            "Read the current session log folder and recent editor errors and UI events",
            json!({}),
            &[],
        ),
        tool(
            "ui_list_controls",
            "List visible editor controls available for MCP activation",
            json!({}),
            &[],
        ),
        tool(
            "ui_press",
            "Activate a visible editor control through egui accessibility input and wait for its click receipt",
            json!({"control": string}),
            &["control"],
        ),
        tool(
            "ui_telemetry",
            "Read recent GUI click receipts and the current simulation state",
            json!({}),
            &[],
        ),
        tool(
            "viewport_capture",
            "Capture actual composited pixels of the scene viewport; optionally save to a new PNG file",
            json!({"path": string}),
            &[],
        ),
        tool(
            "viewport_inspect",
            "Read the selected object's geometry from the most recently presented viewport frame",
            json!({"object": object}),
            &[],
        ),
        tool(
            "scene_list",
            "List scene object handles, transforms, hierarchy and components",
            json!({}),
            &[],
        ),
        tool(
            "scene_add",
            "Add and select a built-in scene object",
            json!({
                "kind": choices(&["cube", "sphere", "floor", "light", "camera", "empty"]), "name": string
            }),
            &["kind"],
        ),
        tool(
            "scene_select",
            "Select an object by its handle",
            json!({"object": object}),
            &["object"],
        ),
        tool(
            "scene_rename",
            "Rename an object",
            json!({"object": object, "name": string}),
            &["object", "name"],
        ),
        tool(
            "scene_transform",
            "Set an object's local translation, quaternion rotation (x,y,z,w), or scale",
            json!({"object": object, "translation": vec3, "scale": vec3,
                "rotation": {"type": "array", "items": number, "minItems": 4, "maxItems": 4}}),
            &["object"],
        ),
        tool(
            "scene_reparent",
            "Reparent an object while preserving its world transform; omit parent to move it to root",
            json!({"object": object, "parent": object}),
            &["object"],
        ),
        tool(
            "scene_delete",
            "Delete an object and its descendants",
            json!({"object": object}),
            &["object"],
        ),
        tool(
            "scene_history",
            "Undo or redo the editor's scene edits",
            json!({"action": choices(&["undo", "redo"])}),
            &["action"],
        ),
        tool(
            "scene_import",
            "Queue a local mesh import; poll editor_status for completion",
            json!({"path": string}),
            &["path"],
        ),
        tool(
            "project_open",
            "Open a local .zfp; discard_dirty must be true to replace unsaved edits",
            json!({"path": string, "discard_dirty": boolean}),
            &["path"],
        ),
        tool(
            "project_save",
            "Save the current scene as a local .zfp; existing files require overwrite=true",
            json!({"path": string, "overwrite": boolean}),
            &["path"],
        ),
        tool(
            "workspace_set",
            "Switch editor workspace",
            json!({"workspace": choices(&["scene", "object", "compositor", "workflow"])}),
            &["workspace"],
        ),
        tool(
            "tetrahedralize",
            "Generate a fitted tetrahedral mesh for the selected mesh",
            json!({
                "resolution": {"type": "integer", "enum": VOXEL_RESOLUTIONS.iter().map(|(value, _)| value).collect::<Vec<_>>()}
            }),
            &["resolution"],
        ),
        tool(
            "soft_body_stats",
            "List cage sizes, surface collision point counts and rigid collider count",
            json!({}),
            &[],
        ),
        tool(
            "soft_body_contact_forces",
            "Read per-particle world-space normal and friction forces from the last soft-body step",
            json!({"object": object, "offset": index, "limit": {"type": "integer", "minimum": 1, "maximum": 128}}),
            &[],
        ),
        tool(
            "soft_body",
            "Enable the selected tetrahedral mesh and configure its gravity and edge springs",
            json!({
                "enabled": boolean, "gravity": boolean, "anchor_bottom": boolean,
                "mass": number, "damping": number, "edge_compliance": number, "volume_compliance": number,
                "spring_force": number, "spring_damping": number,
                "iterations": index, "force_direction": vec3, "force_strength": number
            }),
            &[],
        ),
        tool(
            "simulation",
            "Resume, pause, step, reset, or replay the scene simulation from its starting pose",
            json!({"action": choices(&["run", "pause", "step", "reset", "replay"])}),
            &["action"],
        ),
        tool(
            "graph_catalog",
            "List Object/Compositor node kinds with descriptions and default socket counts",
            json!({}),
            &[],
        ),
        tool(
            "graph_list",
            "List Object/Compositor graph nodes and links",
            json!({}),
            &[],
        ),
        tool(
            "graph_add",
            "Add a graph node for the selected object using its numeric kind",
            json!({"kind": index}),
            &["kind"],
        ),
        tool(
            "graph_connect",
            "Connect an output socket to an input socket; omit source to disconnect",
            json!({"source": index, "output": index, "target": index, "input": index}),
            &["target", "input"],
        ),
        tool(
            "graph_simulator",
            "Configure an Object Simulator node",
            json!({"node": index, "mass": number, "gravity": boolean,
                "linear_velocity": vec3, "angular_velocity": vec3, "linear_damping": number, "angular_damping": number}),
            &["node"],
        ),
        tool(
            "collider_set",
            "Set a simple collider component on a scene object",
            json!({"object": object, "shape": choices(&["box", "sphere", "flat"])}),
            &["object", "shape"],
        ),
        tool(
            "graph_apply",
            "Apply the current compositor graph to the scene",
            json!({}),
            &[],
        ),
        tool(
            "workflow_catalog",
            "List Workflow node kinds and their ports",
            json!({}),
            &[],
        ),
        tool(
            "workflow_list",
            "Read the current Workflow graph",
            json!({}),
            &[],
        ),
        tool(
            "workflow_add",
            "Add a Workflow node by kind from workflow_catalog",
            json!({"kind": string, "position": {"type": "array", "items": number, "minItems": 2, "maxItems": 2}}),
            &["kind"],
        ),
        tool(
            "workflow_connect",
            "Connect two Workflow node ports using their zero-based indices",
            json!({"source": index, "output": index, "target": index, "input": index}),
            &["source", "output", "target", "input"],
        ),
        tool(
            "workflow_remove",
            "Remove a Workflow node and its connections",
            json!({"node": index}),
            &["node"],
        ),
        tool(
            "workflow_test",
            "Start or stop the existing Workflow test in the editor",
            json!({"action": choices(&["start", "stop"])}),
            &["action"],
        ),
    ]
}

fn error_string(error: impl std::fmt::Display) -> String {
    error.to_string()
}

fn field<T: DeserializeOwned>(args: &Value, key: &str) -> Result<T, String> {
    optional(args, key)?.ok_or_else(|| format!("Missing {key}"))
}

fn optional<T: DeserializeOwned>(args: &Value, key: &str) -> Result<Option<T>, String> {
    args.get(key)
        .map(|value| {
            serde_json::from_value(value.clone()).map_err(|error| format!("Invalid {key}: {error}"))
        })
        .transpose()
}

fn object_id(app: &EditorApp, args: &Value, key: &str) -> Result<NodeId, String> {
    let id = field(args, key)?;
    app.scene.tree.node(id).map_err(error_string)?;
    Ok(id)
}

fn local_path(args: &Value, extensions: &[&str]) -> Result<PathBuf, String> {
    let path: PathBuf = field(args, "path")?;
    if !path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            extensions
                .iter()
                .any(|candidate| ext.eq_ignore_ascii_case(candidate))
        })
    {
        return Err(format!(
            "Expected file extension: {}",
            extensions.join(", ")
        ));
    }
    std::path::absolute(path).map_err(error_string)
}

fn vector(args: &Value, key: &str) -> Result<Option<CoreVec3>, String> {
    let value = optional::<[f32; 3]>(args, key)?;
    if value.is_some_and(|values| values.iter().any(|value| !value.is_finite())) {
        return Err(format!("{key} must contain finite values"));
    }
    Ok(value.map(|[x, y, z]| CoreVec3::new(x, y, z)))
}

fn name_arg(args: &Value) -> Result<Option<String>, String> {
    match optional::<String>(args, "name")? {
        Some(name) if name.trim().is_empty() || name.len() > 200 => {
            Err("Invalid object name".into())
        }
        name => Ok(name),
    }
}

fn execute(app: &mut EditorApp, ctx: &egui::Context, name: &str, args: Value) -> Reply {
    let selection = || {
        app.scene
            .selected
            .ok_or_else(|| "Select a scene object first".to_owned())
    };
    let result = match name {
        "editor_status" => json!({
            "project": app.project_path, "dirty": app.project_dirty, "selected": app.scene.selected,
            "pending_imports": app.asset_loading, "running": app.dynamics_running,
            "simulation_time": app.dynamics_time, "workflow_testing": app.workflow_test_mode,
            "recent_log": app.logs.iter().rev().take(6).map(|log| &log.message).collect::<Vec<_>>(),
        }),
        "ui_list_controls" => app.mcp_ui.list(),
        "ui_telemetry" => json!({
            "clicks": app.mcp_ui.presses, "running": app.dynamics_running,
            "simulation_time": app.dynamics_time, "soft_bodies": app.dynamics_soft_body.len(),
            "presented_scene_revision": app.viewport_depth_key.map(|key| key.scene_revision)
        }),
        "scene_list" => json!({"objects": app.scene.tree.iter().map(|(id, node)| json!({
            "id": id, "name": node.name, "parent": node.parent(), "local": node.local_transform(),
            "world": node.global_transform(), "components": node.components,
            "soft_body": app.dynamics_soft_body.contains_key(&id)
        })).collect::<Vec<_>>()}),
        "viewport_inspect" => {
            let id = if args.get("object").is_some() {
                object_id(app, &args, "object")?
            } else {
                selection()?
            };
            let view = app
                .presented_view
                .as_ref()
                .ok_or("No viewport frame has been presented")?;
            let mut bounds = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
            let mut surface_triangles = 0;
            let mut tetrahedral_triangles = 0;
            let mut shadow_caster_triangles = 0;
            for triangle in view
                .triangles
                .iter()
                .filter(|triangle| triangle.object_id == id)
            {
                shadow_caster_triangles += usize::from(triangle.casts_shadows);
                if triangle.material_name.as_deref() == Some("__voxel_preview") {
                    tetrahedral_triangles += 1;
                    continue;
                }
                surface_triangles += 1;
                for vertex in &triangle.vertices {
                    for (axis, coordinate) in vertex.position.into_iter().enumerate() {
                        bounds.0[axis] = bounds.0[axis].min(coordinate);
                        bounds.1[axis] = bounds.1[axis].max(coordinate);
                    }
                }
            }
            json!({
                "object": id,
                "frame_revision": app.viewport_depth_key.map(|key| key.scene_revision),
                "surface_bounds": (surface_triangles > 0).then_some(bounds),
                "surface_bounds_are_rest_pose": app.gpu_soft_bodies.contains_key(&id),
                "surface_triangles": surface_triangles,
                "tetrahedral_triangles": tetrahedral_triangles,
                "shadow_caster_triangles": shadow_caster_triangles
            })
        }
        "scene_add" => {
            let object_name = name_arg(&args)?;
            match field::<String>(&args, "kind")?.as_str() {
                "cube" => app.add_builtin_primitive(BuiltinPrimitive::Cube),
                "sphere" => app.add_builtin_primitive(BuiltinPrimitive::Sphere),
                "floor" => app.add_builtin_primitive(BuiltinPrimitive::Floor),
                "light" => app.add_omnidirectional_light(),
                "camera" => app.add_camera_object(),
                "empty" => {
                    let before = app.scene.tree.clone();
                    app.scene.selected = Some(app.scene.add("Empty", ObjectKind::Empty, None));
                    app.record_undo(before);
                }
                _ => return Err("Unknown object kind".into()),
            }
            let id = app.scene.selected.ok_or("Object was not created")?;
            if let Some(object_name) = object_name {
                app.scene.tree.node_mut(id).map_err(error_string)?.name = object_name;
            }
            app.sync_compositor_outputs();
            json!({"object": id})
        }
        "scene_select" => {
            app.scene.selected = Some(object_id(app, &args, "object")?);
            json!({"selected": app.scene.selected})
        }
        "scene_rename" => {
            let id = object_id(app, &args, "object")?;
            app.rename_hierarchy_object(id, name_arg(&args)?.ok_or("Missing name")?);
            json!({"object": id, "name": app.scene.tree.node(id).map_err(error_string)?.name})
        }
        "scene_transform" => {
            let id = object_id(app, &args, "object")?;
            let mut transform = app
                .scene
                .tree
                .node(id)
                .map_err(error_string)?
                .local_transform();
            if let Some(translation) = vector(&args, "translation")? {
                transform.translation = translation;
            }
            if let Some(scale) = vector(&args, "scale")? {
                transform.scale = scale;
            }
            if let Some([x, y, z, w]) = optional::<[f32; 4]>(&args, "rotation")? {
                let length = x.hypot(y).hypot(z.hypot(w));
                if !length.is_finite() || length < 1e-6 {
                    return Err("Invalid quaternion".into());
                }
                transform.rotation = zerofps_core::Quat {
                    x: x / length,
                    y: y / length,
                    z: z / length,
                    w: w / length,
                };
            }
            let before = app.scene.tree.clone();
            app.scene
                .tree
                .set_local_transform(id, transform)
                .map_err(error_string)?;
            app.record_undo(before);
            json!({"object": id, "local": transform})
        }
        "scene_reparent" => {
            let id = object_id(app, &args, "object")?;
            let parent = optional(&args, "parent")?;
            app.reparent_hierarchy_object(id, parent);
            if app.scene.tree.node(id).map_err(error_string)?.parent() != parent {
                return Err("Editor rejected reparenting".into());
            }
            json!({"object": id, "parent": parent})
        }
        "scene_delete" => {
            let id = object_id(app, &args, "object")?;
            app.delete_hierarchy_object(id);
            json!({"deleted": id})
        }
        "scene_history" => {
            match field::<String>(&args, "action")?.as_str() {
                "undo" => app.undo(),
                "redo" => app.redo(),
                _ => return Err("Unknown history action".into()),
            }
            json!({"dirty": app.project_dirty})
        }
        "scene_import" => {
            let path = local_path(&args, &["obj", "ply", "stl", "gltf", "glb"])?;
            if !path.is_file() {
                return Err("Mesh file does not exist".into());
            }
            app.asset_import_path = path.to_str().ok_or("Expected a UTF-8 path")?.to_owned();
            app.import_asset(true);
            json!({"queued": path})
        }
        "project_open" => {
            if app.play_state != PlayState::Editing {
                return Err("Stop testing before opening another project".into());
            }
            if app.project_dirty && !optional(&args, "discard_dirty")?.unwrap_or(false) {
                return Err(
                    "Project has unsaved edits; save it or explicitly set discard_dirty=true"
                        .into(),
                );
            }
            if !app.asset_loading.is_empty() {
                return Err("Wait for pending imports before opening another project".into());
            }
            let path = local_path(&args, &["zfp"])?;
            if !app.load_project_from(path.clone()) {
                return Err(app
                    .logs
                    .last()
                    .map(|log| log.message.clone())
                    .unwrap_or("Project load failed".into()));
            }
            json!({"opened": path, "pending_imports": app.asset_loading})
        }
        "project_save" => {
            if !app.asset_loading.is_empty() {
                return Err("Wait for pending imports before saving".into());
            }
            let path = local_path(&args, &["zfp"])?;
            if fs::symlink_metadata(&path).is_ok()
                && !optional(&args, "overwrite")?.unwrap_or(false)
            {
                return Err(
                    "File already exists; choose a different path or set overwrite=true".into(),
                );
            }
            let (project, assets) = app.project_bundle();
            save_zfp(&path, &project?, &assets).map_err(error_string)?;
            app.project_path = path.clone();
            app.project_has_destination = true;
            app.project_dirty = false;
            json!({"saved": path})
        }
        "workspace_set" => {
            let name = field::<String>(&args, "workspace")?;
            let previous = app.workspace_tab;
            app.workspace_tab = match name.as_str() {
                "scene" => WorkspaceTab::Scene,
                "object" => WorkspaceTab::Object,
                "compositor" => WorkspaceTab::Compositing,
                "workflow" => WorkspaceTab::Workflow,
                _ => return Err("Unknown workspace".into()),
            };
            if app.workspace_tab == WorkspaceTab::Scene
                && matches!(previous, WorkspaceTab::Object | WorkspaceTab::Compositing)
            {
                app.apply_compositor();
            }
            json!({"workspace": name})
        }
        "tetrahedralize" => {
            let id = selection()?;
            let resolution = field(&args, "resolution")?;
            if !VOXEL_RESOLUTIONS
                .iter()
                .any(|&(value, _)| value == resolution)
            {
                return Err("Unsupported voxel resolution".into());
            }
            app.voxel_resolution = resolution;
            let previous_log_count = app.logs.len();
            app.compute_selected_voxels();
            // The editor always logs one outcome, even if a previous preview remains.
            let log = app
                .logs
                .get(previous_log_count)
                .ok_or("Missing tetrahedralization result")?;
            if !log.message.starts_with("Voxelized ") {
                return Err(log.message.clone());
            }
            let mesh = &app
                .voxel_preview
                .as_ref()
                .ok_or("No tetrahedral result")?
                .tetrahedral;
            json!({"object": id, "particles": mesh.positions.len(), "tetrahedra": mesh.tetrahedra.len()})
        }
        "soft_body" => configure_soft_body(app, selection()?, &args)?,
        "soft_body_stats" => json!({
            "rigid_colliders": app.soft_body_scene_colliders().count(),
            "soft_bodies": app.scene.tree.iter().filter_map(|(id, node)| {
                let state = app.dynamics_soft_body.get(&id)?;
                Some(json!({
                    "object": id, "name": node.name, "render_vertices": state.render_vertex_count(),
                    "backend": if app.gpu_soft_bodies.contains_key(&id) { "gpu" } else { "cpu" },
                    "gpu_adapter": app.gpu_soft_bodies.get(&id).map(|body| body.adapter_name()),
                    "cage_particles": state.particle_count(), "cage_tetrahedra": state.tetrahedron_count(),
                    "contact_points": state.collision_point_count(),
                    "contacting_points": (!app.gpu_soft_bodies.contains_key(&id)).then(|| state.contacting_point_count()),
                    "collision_tests_last_step": (!app.gpu_soft_bodies.contains_key(&id)).then(|| state.collision_tests()),
                }))
            }).collect::<Vec<_>>(),
        }),
        "soft_body_contact_forces" => {
            let id = if args.get("object").is_some() {
                object_id(app, &args, "object")?
            } else {
                selection()?
            };
            let state = app
                .dynamics_soft_body
                .get(&id)
                .ok_or("Object has no active soft body")?;
            if app.gpu_soft_bodies.contains_key(&id) {
                return Err(
                    "Per-particle contact telemetry is available in the CPU backend".into(),
                );
            }
            let points = state.contact_forces();
            let offset = optional::<usize>(&args, "offset")?.unwrap_or(0);
            let limit = optional::<usize>(&args, "limit")?.unwrap_or(64);
            if !(1..=128).contains(&limit) {
                return Err("limit must be between 1 and 128".into());
            }
            json!({"object": id, "simulation_time": app.dynamics_time, "total": points.len(),
                "contacts": points.iter().skip(offset).take(limit).map(|p| json!({
                    "particle": p.particle, "position": p.position, "normal_force": p.normal_force,
                    "friction_force": p.friction_force,
                })).collect::<Vec<_>>(),
            })
        }
        "simulation" => {
            let action = field::<String>(&args, "action")?;
            match action.as_str() {
                "run" => app.set_dynamics_running(true),
                "pause" => app.set_dynamics_running(false),
                "reset" => {
                    app.set_dynamics_running(false);
                    app.reset_dynamics();
                }
                "replay" => app.replay_dynamics(),
                "step" => {
                    app.set_dynamics_running(false);
                    app.dynamics_single_step = true;
                    app.tick_dynamics(ctx);
                }
                _ => return Err("Unknown simulation action".into()),
            }
            json!({"action": action, "time": app.dynamics_time})
        }
        "graph_catalog" => json!({"kinds": (0..=35).filter_map(|kind| {
            let settings = match kind {
                17 => NodeSettings::ObjectTransform { object_index: 0 },
                18 => NodeSettings::ObjectMesh { object_index: 0 },
                28 => NodeSettings::ForceOutput { object_index: 0, force: [0.; 3] },
                _ => NodeSettings::default_for_kind(kind)?,
            };
            Some(graph_kind(kind, &settings))
        }).collect::<Vec<_>>()}),
        "graph_list" => json!({
            "nodes": app.compositor_nodes.iter().map(|node| json!({"id": node.id,
                "object": node.object_name, "spec": graph_kind(node.settings.kind(), &node.settings)})).collect::<Vec<_>>(),
            "links": app.compositor_links
        }),
        "graph_add" => {
            selection()?;
            let kind = field(&args, "kind")?;
            if matches!(kind, 17 | 18 | 28 | 29) {
                return Err("This node is managed by the editor; use graph_list to find it".into());
            }
            if NodeSettings::default_for_kind(kind).is_none() {
                return Err("Unknown graph node kind".into());
            }
            app.activate_compositor_node(kind);
            let count = app
                .compositor_nodes
                .iter()
                .filter(|node| Some(node.object_index) == app.selected_object_index())
                .count();
            if let Some(node) = app.compositor_nodes.last_mut() {
                node.position = Vec2::new(
                    80. + ((count % 3) as f32) * 340.,
                    400. + ((count / 3) as f32) * 440.,
                );
            }
            app.compositor_pending_spawn = None;
            json!({"node": app.compositor_selected_node})
        }
        "graph_connect" => connect_graph(app, &args)?,
        "graph_simulator" => configure_simulator(app, &args)?,
        "collider_set" => set_collider(app, &args)?,
        "graph_apply" => {
            app.apply_compositor();
            json!({"requested": true})
        }
        "workflow_catalog" => json!({"kinds": workflow::NodeKind::ALL.iter().map(|kind| {
            let (inputs, outputs) = kind.ports();
            json!({"kind": kind, "label": kind.label(), "inputs": inputs, "outputs": outputs})
        }).collect::<Vec<_>>()}),
        "workflow_list" => json!(app.workflow.graph),
        "workflow_add" | "workflow_connect" | "workflow_remove" => {
            if app.play_state != PlayState::Editing {
                return Err("Stop testing before editing the Workflow graph".into());
            }
            let graph = &mut app.workflow.graph;
            let edited = match name {
                "workflow_add" => {
                    let kind = field(&args, "kind")?;
                    let position = optional::<[f32; 2]>(&args, "position")?.unwrap_or([80., 80.]);
                    if !position.iter().all(|value| value.is_finite()) {
                        return Err("Position must be finite".into());
                    }
                    json!({"node": graph.add(kind, position)})
                }
                "workflow_connect" => {
                    graph.connect(
                        field(&args, "source")?,
                        field(&args, "output")?,
                        field(&args, "target")?,
                        field(&args, "input")?,
                    )?;
                    json!({"connected": true})
                }
                _ => {
                    let id = field(&args, "node")?;
                    if !graph.nodes.iter().any(|node| node.id == id) {
                        return Err("Unknown Workflow node".into());
                    }
                    graph.remove(id);
                    json!({"removed": id})
                }
            };
            app.project_dirty = true;
            edited
        }
        "workflow_test" => {
            match field::<String>(&args, "action")?.as_str() {
                "start" if app.play_state == PlayState::Editing => app.start_workflow_test(),
                "stop" if app.workflow_test_mode => app.stop_play(),
                _ => return Err("Workflow test cannot make that transition".into()),
            }
            json!({"testing": app.workflow_test_mode})
        }
        _ => return Err("Unknown ZeroFPS tool".into()),
    };
    Ok(result)
}

fn number_arg(args: &Value, key: &str, min: f32, max: f32) -> Result<Option<f32>, String> {
    let value = optional::<f32>(args, key)?;
    if value.is_some_and(|value| !(min..=max).contains(&value)) {
        return Err(format!("{key} must be between {min} and {max}"));
    }
    Ok(value)
}

fn configure_soft_body(app: &mut EditorApp, id: NodeId, args: &Value) -> Reply {
    let mut settings = app.soft_body_settings.clone();
    let enabled = optional::<bool>(args, "enabled")?;
    let gravity = optional::<bool>(args, "gravity")?;
    let spring_force = number_arg(args, "spring_force", 0., MAX_SOFT_BODY_SPRING_FORCE)?;
    let spring_damping = number_arg(args, "spring_damping", 0., MAX_SOFT_BODY_SPRING_DAMPING)?;
    settings.anchor_bottom = optional(args, "anchor_bottom")?.unwrap_or(settings.anchor_bottom);
    settings.particle_mass =
        number_arg(args, "mass", 0.0001, 100.)?.unwrap_or(settings.particle_mass);
    settings.damping = number_arg(args, "damping", 0., 1.)?.unwrap_or(settings.damping);
    settings.edge_compliance =
        number_arg(args, "edge_compliance", 0., 0.01)?.unwrap_or(settings.edge_compliance);
    settings.volume_compliance =
        number_arg(args, "volume_compliance", 0., 0.01)?.unwrap_or(settings.volume_compliance);
    if let Some(iterations) = optional::<usize>(args, "iterations")? {
        if !(1..=24).contains(&iterations) {
            return Err("iterations must be between 1 and 24".into());
        }
        settings.iterations = iterations;
    }
    let direction = vector(args, "force_direction")?.unwrap_or(app.soft_body_force_direction);
    let strength =
        number_arg(args, "force_strength", 0., 1000.)?.unwrap_or(app.soft_body_force_strength);

    if enabled == Some(true) && !app.dynamics_soft_body.contains_key(&id) {
        app.enable_soft_body_for(id)?;
    } else if enabled == Some(false) {
        app.disable_soft_body_for(id);
    }
    app.soft_body_settings = settings;
    if let Some(gravity) = gravity {
        app.set_object_gravity(id, gravity);
    }
    if let Some(force) = spring_force {
        app.set_soft_body_parameter(id, SOFT_BODY_SPRING_FORCE, force);
    }
    if let Some(damping) = spring_damping {
        app.set_soft_body_parameter(id, SOFT_BODY_SPRING_DAMPING, damping);
    }
    app.soft_body_force_direction = direction;
    app.soft_body_force_strength = strength;
    app.project_dirty = true;
    let effective = EditorApp::soft_body_settings_for_node(
        app.scene.tree.node(id).map_err(error_string)?,
        &app.soft_body_settings,
    );
    Ok(json!({
        "object": id, "enabled": app.dynamics_soft_body.contains_key(&id),
        "gravity": effective.gravity, "anchor_bottom": app.soft_body_settings.anchor_bottom,
        "spring_force": effective.edge_compliance.recip().clamp(0.0, MAX_SOFT_BODY_SPRING_FORCE),
        "spring_damping": effective.spring_damping,
        "mass": app.soft_body_settings.particle_mass, "iterations": app.soft_body_settings.iterations
    }))
}

fn graph_kind(kind: usize, settings: &NodeSettings) -> Value {
    const NAMES: &[&str] = &[
        "Object Texture",
        "Image Asset",
        "Constant Value",
        "Remap",
        "Texture Math",
        "Sharp Threshold",
        "Smooth Threshold",
        "Image Filter",
        "Output",
        "Texture Combine",
        "Color Space Convert",
        "Color Decoder",
        "Grayscale",
        "Color Encoder",
        "Object Handle",
        "Time",
        "Debug",
        "Object Transform",
        "Object Mesh",
        "Painted Mask",
        "Mass Density",
        "Spring Mesh",
        "Force Field",
        "Velocity Field",
        "Simulator",
        "Position",
        "Rotation",
        "Object Simulator",
        "Force Output",
        "Engine",
        "Algebra",
        "Key Input",
        "Mouse Input",
        "Accumulator",
        "Broadcast",
        "3D Character",
    ];
    let variant = compositor_socket_variant(settings);
    json!({
        "kind": kind, "name": NAMES.get(kind).copied().unwrap_or("Node"),
        "description": compositor_node_description(kind),
        "inputs": (0..compositor_input_count(kind, variant)).map(|i| compositor_input_label(kind, i)).collect::<Vec<_>>(),
        "outputs": (0..compositor_output_count(kind, variant)).map(|i| compositor_output_label(kind, i)).collect::<Vec<_>>(),
    })
}

fn connect_graph(app: &mut EditorApp, args: &Value) -> Reply {
    let target: usize = field(args, "target")?;
    let input: usize = field(args, "input")?;
    let source: Option<usize> = optional(args, "source")?;
    let find = |id| {
        app.compositor_nodes
            .iter()
            .find(|node| node.id == id)
            .ok_or("Unknown graph node")
    };
    let to = find(target)?;
    if input >= compositor_input_count(to.settings.kind(), compositor_socket_variant(&to.settings))
    {
        return Err("Input socket out of range".into());
    }
    let link = if let Some(source) = source {
        let from = find(source)?;
        let output = optional(args, "output")?.unwrap_or(0);
        if output
            >= compositor_output_count(
                from.settings.kind(),
                compositor_socket_variant(&from.settings),
            )
        {
            return Err("Output socket out of range".into());
        }
        let mut pending = vec![target];
        let mut seen = HashSet::new();
        while let Some(node) = pending.pop() {
            if node == source {
                return Err("Link would create a graph cycle".into());
            }
            if seen.insert(node) {
                pending.extend(
                    app.compositor_links
                        .iter()
                        .filter_map(|&(from, _, to, _)| (from == node).then_some(to)),
                );
            }
        }
        Some((source, output, target, input))
    } else {
        None
    };
    app.compositor_links
        .retain(|&(_, _, node, socket)| node != target || socket != input);
    app.compositor_links.extend(link);
    graph_changed(app);
    Ok(json!({"target": target, "input": input, "link": link}))
}

fn graph_changed(app: &mut EditorApp) {
    app.project_dirty = true;
    app.compositor_eval_cache.clear();
    app.compositor_gpu_cache.clear();
    app.scene_revision = app.scene_revision.wrapping_add(1);
}

fn configure_simulator(app: &mut EditorApp, args: &Value) -> Reply {
    if app.dynamics_running {
        return Err("Pause simulation before editing simulator settings".into());
    }
    let id: usize = field(args, "node")?;
    let node = app
        .compositor_nodes
        .iter_mut()
        .find(|node| node.id == id)
        .ok_or("Unknown graph node")?;
    let NodeSettings::ObjectSimulator {
        mass,
        gravity,
        linear_velocity,
        angular_velocity,
        linear_damping,
        angular_damping,
        ..
    } = &mut node.settings
    else {
        return Err("Expected an Object Simulator node".into());
    };
    let next_mass = number_arg(args, "mass", 0.0001, 100000.)?.unwrap_or(*mass);
    let next_gravity = optional(args, "gravity")?.unwrap_or(*gravity);
    let next_linear = optional(args, "linear_velocity")?.unwrap_or(*linear_velocity);
    let next_angular = optional(args, "angular_velocity")?.unwrap_or(*angular_velocity);
    if !next_linear
        .iter()
        .chain(&next_angular)
        .all(|value| value.is_finite())
    {
        return Err("Velocities must be finite".into());
    }
    let next_ld = number_arg(args, "linear_damping", 0., 1.)?.unwrap_or(*linear_damping);
    let next_ad = number_arg(args, "angular_damping", 0., 1.)?.unwrap_or(*angular_damping);
    (
        *mass,
        *gravity,
        *linear_velocity,
        *angular_velocity,
        *linear_damping,
        *angular_damping,
    ) = (
        next_mass,
        next_gravity,
        next_linear,
        next_angular,
        next_ld,
        next_ad,
    );
    graph_changed(app);
    Ok(json!({"node": id, "mass": next_mass, "gravity": next_gravity}))
}

fn set_collider(app: &mut EditorApp, args: &Value) -> Reply {
    let id = object_id(app, args, "object")?;
    let shape = match field::<String>(args, "shape")?.as_str() {
        "box" => ColliderShape::Box,
        "sphere" => ColliderShape::Sphere,
        "flat" => ColliderShape::Flat,
        _ => return Err("Unknown collider shape".into()),
    };
    let collider = app.best_fit_collider(id, shape);
    let before = app.scene.tree.clone();
    let components = &mut app
        .scene
        .tree
        .node_mut(id)
        .map_err(error_string)?
        .components;
    if let Some(existing) = components
        .iter_mut()
        .find(|component| matches!(component, Component::Collider { .. }))
    {
        *existing = collider.clone();
    } else {
        app.scene
            .tree
            .add_component(id, collider.clone())
            .map_err(error_string)?;
    }
    app.record_undo(before);
    Ok(json!({"object": id, "collider": collider}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_ui_press_uses_the_same_toolbar_widget_as_a_pointer_click() {
        let ctx = egui::Context::default();
        let mut app = EditorApp::new(&eframe::CreationContext::_new_kittest(ctx.clone()));
        let frame = |app: &mut EditorApp, events: Vec<egui::Event>, request: Option<Request>| {
            let mut request = request;
            let _ = ctx.run(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        Vec2::new(1200., 800.),
                    )),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    if let Some(request) = request.take() {
                        let running_before = app.dynamics_running;
                        app.mcp_ui.press(ctx, request);
                        assert_eq!(app.dynamics_running, running_before);
                    }
                    app.mcp_ui.clear_visible();
                    app.top_bar(ctx);
                    app.mcp_ui
                        .finish_press(app.dynamics_running, app.dynamics_time);
                },
            );
        };
        frame(&mut app, vec![], None);
        frame(&mut app, vec![], None);
        let position = app.mcp_ui.visible["simulation.toggle"].rect.center();
        let pointer = |pressed| egui::Event::PointerButton {
            pos: position,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        frame(
            &mut app,
            vec![egui::Event::PointerMoved(position), pointer(true)],
            None,
        );
        frame(&mut app, vec![pointer(false)], None);
        assert!(app.dynamics_running, "mouse click did not start simulation");
        assert_eq!(app.mcp_ui.presses.back().unwrap()["source"], "editor_input");

        let (reply, result) = mpsc::sync_channel(1);
        frame(
            &mut app,
            vec![],
            Some(Request {
                name: "ui_press".into(),
                arguments: json!({"control": "simulation.toggle"}),
                deadline: Instant::now() + REQUEST_TIMEOUT,
                reply,
            }),
        );
        assert!(!app.dynamics_running, "MCP click did not pause simulation");
        let receipt = result.try_recv().unwrap().unwrap();
        assert_eq!(receipt["clicked"], true);
        let click = app.mcp_ui.presses.back().unwrap();
        assert_eq!(click["sequence"], receipt["sequence"]);
        assert_eq!(click["source"], "mcp_accesskit");
    }

    #[test]
    fn mcp_live_bridge_builds_steps_and_saves_editor_scene() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("zf-mcp-{}-{nonce}", std::process::id()));
        DirBuilder::new().mode(0o700).create(&dir).unwrap();
        let socket = dir.join("editor.sock");
        let project_file = dir.join("drop.zfp");
        let ctx = egui::Context::default();
        // An abrupt process exit can leave a stale socket entry.
        drop(UnixListener::bind(&socket).unwrap());
        let log_root = dir.join("sessions");
        let mut bridge = Bridge::start_at(socket.clone(), ctx.clone(), &log_root).unwrap();
        assert!(Bridge::start_at(socket.clone(), ctx.clone(), &log_root).is_err());
        let mut app = EditorApp::new(&eframe::CreationContext::_new_kittest(ctx.clone()));

        std::thread::scope(|scope| {
            let client = scope.spawn(|| {
                let mut initialized = false;
                let request = json!({"jsonrpc":"2.0", "id":1, "method":"initialize",
                    "params":{"protocolVersion":"2025-11-25"}});
                let hello = dispatch(request, &mut initialized, |_, _| unreachable!()).unwrap();
                assert_eq!(hello["result"]["protocolVersion"], "2025-11-25");
                let request = json!({"jsonrpc":"2.0", "id":2, "method":"tools/list"});
                let list = dispatch(request, &mut initialized, |_, _| unreachable!()).unwrap();
                assert!(
                    list["result"]["tools"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|tool| tool["name"] == "simulation")
                );

                let mut call = |name, args, expect_error| {
                    let request = json!({"jsonrpc":"2.0", "id":3, "method":"tools/call",
                        "params":{"name":name, "arguments":args}});
                    let response = dispatch(request, &mut initialized, |name, arguments| {
                        call_editor_at(&socket, name, arguments)
                    })
                    .unwrap();
                    assert_eq!(response["result"]["isError"], expect_error, "{response}");
                    serde_json::from_str::<Value>(
                        response["result"]["content"][0]["text"].as_str().unwrap(),
                    )
                    .unwrap_or_default()
                };

                let plane = call("scene_add", json!({"kind":"floor", "name":"Plane"}), false);
                call(
                    "collider_set",
                    json!({"object":plane["object"], "shape":"flat"}),
                    false,
                );
                let sphere = call("scene_add", json!({"kind":"sphere"}), false);
                call(
                    "scene_transform",
                    json!({"object":sphere["object"], "translation":[0,0,2], "scale":[1,1,1]}),
                    false,
                );
                let catalog = call("graph_catalog", json!({}), false);
                assert!(
                    catalog["kinds"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|kind| kind["name"] == "Object Simulator")
                );
                let node = call("graph_add", json!({"kind":27}), false);
                call(
                    "graph_simulator",
                    json!({"node":node["node"], "gravity":true}),
                    false,
                );
                let graph = call("graph_list", json!({}), false);
                let transform = graph["nodes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|n| n["object"] == "Sphere" && n["spec"]["kind"] == 17)
                    .unwrap();
                call(
                    "graph_connect",
                    json!({"source":node["node"], "output":0, "target":transform["id"], "input":0}),
                    false,
                );
                let step = call("simulation", json!({"action":"step"}), false);
                assert!(step["time"].as_f64().unwrap() > 0.);
                call("simulation", json!({"action":"reset"}), false);
                call("project_save", json!({"path":project_file}), false);
                call("project_save", json!({"path":project_file}), true);
                let session = call("mcp_session_log", json!({}), false);
                assert!(
                    session["recent"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|entry| { entry["tool"] == "project_save" && entry["ok"] == false })
                );
                let contents = fs::read_to_string(session["file"].as_str().unwrap()).unwrap();
                assert!(contents.lines().any(|line| {
                    let entry: Value = serde_json::from_str(line).unwrap();
                    entry["tool"] == "project_save" && entry["ok"] == false
                }));
            });

            while !client.is_finished() {
                let _ = ctx.run(egui::RawInput::default(), |ctx| bridge.poll(&mut app, ctx));
                std::thread::sleep(Duration::from_millis(1));
            }
            client.join().unwrap();
        });
        let saved = load_zfp(&project_file, dir.join("assets")).unwrap();
        assert_eq!(saved.project.scene.geometry.roots().len(), 2);
        drop(bridge);
        assert!(!socket.exists());
        drop(Bridge::start_at(socket.clone(), ctx, &log_root).unwrap());
        assert!(!socket.exists());
        fs::remove_file(socket.with_extension("lock")).unwrap();
        fs::remove_file(project_file).unwrap();
        // The bundle has only built-in assets, so extraction creates no asset files.
        let _ = fs::remove_dir(dir.join("assets"));
        for session in fs::read_dir(&log_root).unwrap() {
            let session = session.unwrap().path();
            fs::remove_file(session.join("events.jsonl")).unwrap();
            fs::remove_dir(session).unwrap();
        }
        fs::remove_dir(log_root).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
