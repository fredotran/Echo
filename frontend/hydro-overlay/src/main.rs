use tauri::{AppHandle, LogicalSize, Manager, WebviewUrl, WebviewWindow, WebviewWindowBuilder};

struct HydroPort(u16);

#[tauri::command]
fn coder_task_token(window: WebviewWindow, app: AppHandle) -> Result<String, String> {
    if window.label() != "tasks" {
        return Err("Task access is not available in this window".into());
    }
    let home = std::env::var_os("HOME").ok_or("Home directory unavailable")?;
    let path = std::path::PathBuf::from(home)
        .join(".openjarvis")
        .join(format!("hydro-ui-token-{}", app.state::<HydroPort>().0));
    let token = std::fs::read_to_string(path).map_err(|error| error.to_string())?;
    if token.len() != 43 || !token.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_') {
        return Err("Invalid task access token".into());
    }
    Ok(token)
}

struct Overlay {
    label: &'static str,
    title: &'static str,
    query: &'static str,
    size: (f64, f64),
    min_size: (f64, f64),
}

const VOICE: Overlay = Overlay {
    label: "voice",
    title: "Hydro",
    query: "voice_overlay=1",
    size: (280.0, 200.0),
    min_size: (260.0, 180.0),
};

const DEBUG: Overlay = Overlay {
    label: "debug",
    title: "Hydro Debug",
    query: "debug_overlay=1",
    size: (440.0, 520.0),
    min_size: (320.0, 260.0),
};

const TASKS: Overlay = Overlay {
    label: "tasks",
    title: "Hydro Tasks",
    query: "tasks_overlay=1",
    size: (380.0, 440.0),
    min_size: (300.0, 220.0),
};

fn open_overlay(app: &AppHandle, overlay: &Overlay) -> tauri::Result<()> {
    let port = app.state::<HydroPort>().0;
    let create_window = |transparent| {
        WebviewWindowBuilder::new(
            app,
            overlay.label,
            WebviewUrl::App(format!("index.html?{}&voice_port={port}", overlay.query).into()),
        )
        .title(overlay.title)
        .inner_size(overlay.size.0, overlay.size.1)
        .min_inner_size(overlay.min_size.0, overlay.min_size.1)
        .transparent(transparent)
        .decorations(false)
        .always_on_top(true)
        .build()
    };
    if let Err(error) = create_window(true) {
        eprintln!("Voice transparency unavailable: {error}; trying an opaque window");
        create_window(false)?;
    }
    Ok(())
}

const POPUP_LABEL: &str = "popup";
const POPUP_WIDTH: f64 = 320.0;
const POPUP_MARGIN: f64 = 16.0;

/// Show task pop-ups in the top-right corner of the caller's screen.
/// Does nothing when they, or the full task list, are already visible.
#[tauri::command]
async fn open_task_popup(app: AppHandle, window: WebviewWindow) -> Result<(), String> {
    if app.get_webview_window(POPUP_LABEL).is_some()
        || app.get_webview_window(TASKS.label).is_some()
    {
        return Ok(());
    }
    let monitor = match window.current_monitor() {
        Ok(Some(monitor)) => Some(monitor),
        _ => app.primary_monitor().ok().flatten(),
    };
    let port = app.state::<HydroPort>().0;
    let create_window = |transparent| {
        let builder = WebviewWindowBuilder::new(
            &app,
            POPUP_LABEL,
            WebviewUrl::App(format!("index.html?task_popup=1&voice_port={port}").into()),
        )
        .title("Hydro Task Pop-up")
        .inner_size(POPUP_WIDTH, 100.0)
        .transparent(transparent)
        .decorations(false)
        .shadow(false)
        .always_on_top(true)
        .visible_on_all_workspaces(true)
        .skip_taskbar(true)
        .focused(false);
        let builder = match &monitor {
            Some(monitor) => {
                let scale = monitor.scale_factor();
                let area = monitor.work_area();
                let right = (f64::from(area.position.x) + f64::from(area.size.width)) / scale;
                let top = f64::from(area.position.y) / scale;
                builder.position(right - POPUP_WIDTH - POPUP_MARGIN, top + POPUP_MARGIN)
            }
            None => builder,
        };
        builder.build()
    };
    if let Err(error) = create_window(true) {
        eprintln!("Pop-up transparency unavailable: {error}; trying an opaque window");
        create_window(false).map_err(|error| error.to_string())?;
    }
    Ok(())
}

#[tauri::command]
fn resize_task_popup(window: WebviewWindow, height: f64) -> Result<(), String> {
    if window.label() != POPUP_LABEL || !(1.0..=2000.0).contains(&height) {
        return Err("Invalid pop-up resize".into());
    }
    window
        .set_size(LogicalSize::new(POPUP_WIDTH, height))
        .map_err(|error| error.to_string())
}

// The process exits by itself once its last window is closed.
#[tauri::command]
fn close_overlay(window: WebviewWindow) -> Result<(), String> {
    window.close().map_err(|error| error.to_string())
}

// Async: creating a window from a synchronous command deadlocks on Windows.
#[tauri::command]
async fn toggle_overlay(app: AppHandle, label: String) -> Result<(), String> {
    let overlay = [&DEBUG, &TASKS]
        .into_iter()
        .find(|overlay| overlay.label == label)
        .ok_or_else(|| format!("Unknown overlay: {label}"))?;
    match app.get_webview_window(overlay.label) {
        Some(window) => window.close(),
        None => open_overlay(&app, overlay),
    }
    .map_err(|error| error.to_string())
}

fn parse_args(args: &[String]) -> Option<(u16, Vec<&'static Overlay>)> {
    let [flag, port, options @ ..] = args else {
        return None;
    };
    let port = port.parse().ok().filter(|port| flag == "--port" && *port != 0)?;
    let mut extra: Vec<&'static Overlay> = Vec::new();
    for option in options {
        let overlay: &'static Overlay = match option.as_str() {
            "--debug" => &DEBUG,
            "--tasks" => &TASKS,
            _ => return None,
        };
        if !extra.iter().any(|open| open.label == overlay.label) {
            extra.push(overlay);
        }
    }
    Some((port, extra))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (port, extra) = parse_args(&args).unwrap_or_else(|| {
        eprintln!("Usage: hydro-overlay --port <Hydro status port> [--debug] [--tasks]");
        std::process::exit(2);
    });

    tauri::Builder::default()
        .manage(HydroPort(port))
        .setup(move |app| {
            open_overlay(app.handle(), &VOICE)?;
            for overlay in &extra {
                open_overlay(app.handle(), overlay)?;
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            close_overlay,
            toggle_overlay,
            open_task_popup,
            resize_task_popup,
            coder_task_token
        ])
        .run(tauri::generate_context!())
        .expect("error while running Hydro Overlay");
}
