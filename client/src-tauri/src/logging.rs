use tracing_subscriber::{fmt, layer::SubscriberExt, util::SubscriberInitExt, EnvFilter};

pub(crate) fn init() {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info,app_core=debug,client_lib=debug"));
    let registry = tracing_subscriber::registry()
        .with(filter)
        .with(fmt::layer());

    let log_dir = app_core::default_nightingale_dir();
    match app_core::open_rotating_log_file(&log_dir) {
        Some(writer) => {
            let _ = registry
                .with(
                    fmt::layer()
                        .with_target(true)
                        .with_ansi(false)
                        .with_writer(move || writer.clone()),
                )
                .try_init();
        }
        None => {
            let _ = registry.try_init();
        }
    }
}
