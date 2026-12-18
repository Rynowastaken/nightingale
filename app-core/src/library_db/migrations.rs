//! Schema migrations + one-shot data migrations.
//!
//! Schema DDL and connection PRAGMAs remain SQL because Diesel migrations are SQL too.
//! Runtime reads and writes use Diesel's typed query builder.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use diesel::connection::SimpleConnection;
use diesel::prelude::*;
use diesel::sql_types::{Integer, Text};
use diesel::sqlite::SqliteConnection;

use crate::cache::songs_path;
use crate::error::NightingaleError;
use crate::library_model::SongsStore;
use crate::song::{Song, SongOrigin};

use super::connection::{with_conn, with_conn_mut};
use super::schema::songs;
use super::songs::{append_songs, update_library_meta};

const SCHEMA_VERSION: i32 = 5;

static MIGRATING: AtomicBool = AtomicBool::new(false);
static MIGRATION_TOTAL: AtomicUsize = AtomicUsize::new(0);
static MIGRATION_DONE: AtomicUsize = AtomicUsize::new(0);

#[derive(QueryableByName)]
struct UserVersion {
    #[diesel(sql_type = Integer)]
    user_version: i32,
}

#[derive(QueryableByName)]
struct TableInfoRow {
    #[diesel(sql_type = Text)]
    name: String,
}

pub(super) fn is_song_migration_in_progress() -> bool {
    MIGRATING.load(Ordering::Acquire)
}

pub(super) fn song_migration_total() -> usize {
    MIGRATION_TOTAL.load(Ordering::Acquire)
}

pub(super) fn song_migration_done() -> usize {
    MIGRATION_DONE.load(Ordering::Acquire)
}

pub(super) fn configure(conn: &mut SqliteConnection) -> Result<(), NightingaleError> {
    conn.batch_execute(
        "
        PRAGMA busy_timeout = 5000;
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        PRAGMA foreign_keys = ON;
        PRAGMA cache_size = -64000;
        PRAGMA mmap_size = 268435456;
    ",
    )?;
    Ok(())
}

fn column_exists(
    conn: &mut SqliteConnection,
    table: &str,
    column: &str,
) -> Result<bool, NightingaleError> {
    let rows =
        diesel::sql_query(format!("PRAGMA table_info({table})")).load::<TableInfoRow>(conn)?;
    Ok(rows.iter().any(|row| row.name == column))
}

fn add_column_if_missing(
    conn: &mut SqliteConnection,
    table: &str,
    column: &str,
    column_def: &str,
) -> Result<(), NightingaleError> {
    if !column_exists(conn, table, column)? {
        conn.batch_execute(&format!(
            "ALTER TABLE {table} ADD COLUMN {column} {column_def};"
        ))?;
    }
    Ok(())
}

pub(super) fn run_migrations(conn: &mut SqliteConnection) -> Result<(), NightingaleError> {
    let mut version = diesel::sql_query("PRAGMA user_version")
        .get_result::<UserVersion>(conn)?
        .user_version;

    if version > SCHEMA_VERSION {
        return Err(NightingaleError::from(format!(
            "database schema version {version} is newer than supported version {SCHEMA_VERSION}"
        )));
    }
    if version == SCHEMA_VERSION {
        return Ok(());
    }

    if version == 0 {
        conn.transaction::<_, NightingaleError, _>(|conn| {
            conn.batch_execute(
                "
                CREATE TABLE IF NOT EXISTS library_meta (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    folder TEXT NOT NULL DEFAULT '',
                    scan_count INTEGER NOT NULL DEFAULT 0
                );
                INSERT OR IGNORE INTO library_meta (id, folder, scan_count) VALUES (1, '', 0);

                CREATE TABLE IF NOT EXISTS songs (
                    id INTEGER PRIMARY KEY,
                    path TEXT NOT NULL UNIQUE,
                    file_hash TEXT NOT NULL,
                    title TEXT NOT NULL,
                    artist TEXT NOT NULL,
                    album TEXT NOT NULL,
                    duration_secs REAL NOT NULL,
                    album_art_path TEXT,
                    is_analyzed INTEGER NOT NULL,
                    language TEXT,
                    transcript_source TEXT,
                    is_video INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_songs_file_hash ON songs(file_hash);
                CREATE INDEX IF NOT EXISTS idx_songs_artist_title ON songs(artist COLLATE NOCASE, title COLLATE NOCASE);
                CREATE INDEX IF NOT EXISTS idx_songs_album ON songs(album COLLATE NOCASE);

                CREATE TABLE IF NOT EXISTS analysis_queue (
                    file_hash TEXT PRIMARY KEY,
                    status TEXT NOT NULL CHECK (status IN ('queued', 'analyzing', 'failed')),
                    analyzing_pct INTEGER,
                    failed_message TEXT
                );
                PRAGMA user_version = 1;
            ",
            )?;
            Ok(())
        })?;
        version = 1;
    }

    if version < 2 {
        conn.transaction::<_, NightingaleError, _>(|conn| {
            conn.batch_execute(
                "
                CREATE TABLE IF NOT EXISTS playlists (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS playlist_songs (
                    playlist_id TEXT NOT NULL REFERENCES playlists(id) ON DELETE CASCADE,
                    song_id INTEGER NOT NULL REFERENCES songs(id) ON DELETE CASCADE,
                    position INTEGER NOT NULL,
                    PRIMARY KEY (playlist_id, song_id)
                );
                CREATE INDEX IF NOT EXISTS idx_playlist_songs_order
                    ON playlist_songs(playlist_id, position);
                CREATE INDEX IF NOT EXISTS idx_playlist_songs_song
                    ON playlist_songs(song_id);
                PRAGMA user_version = 2;
            ",
            )?;
            Ok(())
        })?;
        version = 2;
    }

    if version < 3 {
        conn.transaction::<_, NightingaleError, _>(|conn| {
            add_column_if_missing(conn, "songs", "genre", "TEXT")?;
            conn.batch_execute("PRAGMA user_version = 3;")?;
            Ok(())
        })?;
        version = 3;
    }

    if version < 4 {
        conn.transaction::<_, NightingaleError, _>(|conn| {
            add_column_if_missing(conn, "songs", "source_id", "TEXT")?;
            conn.batch_execute("CREATE INDEX IF NOT EXISTS idx_songs_source ON songs(source_id);")?;
            add_column_if_missing(conn, "playlists", "source_id", "TEXT NOT NULL DEFAULT ''")?;
            add_column_if_missing(conn, "library_meta", "scan_source_id", "TEXT")?;
            conn.batch_execute("PRAGMA user_version = 4;")?;
            Ok(())
        })?;
        version = 4;
    }

    if version < 5 {
        conn.transaction::<_, NightingaleError, _>(|conn| {
            add_column_if_missing(
                conn,
                "songs",
                "origin_kind",
                "TEXT NOT NULL DEFAULT 'local_file'",
            )?;
            add_column_if_missing(conn, "songs", "origin_item_id", "TEXT")?;
            add_column_if_missing(conn, "songs", "online_platform", "TEXT")?;
            add_column_if_missing(conn, "songs", "online_video_id", "TEXT")?;
            add_column_if_missing(conn, "songs", "online_page", "INTEGER")?;
            add_column_if_missing(conn, "songs", "is_temporary", "INTEGER NOT NULL DEFAULT 0")?;
            add_column_if_missing(conn, "songs", "custom_background_id", "TEXT")?;
            add_column_if_missing(conn, "songs", "has_usdx", "INTEGER NOT NULL DEFAULT 0")?;

            conn.batch_execute(
                "
                UPDATE songs SET
                    origin_kind = COALESCE(json_extract(payload, '$.origin.kind'), 'local_file'),
                    origin_item_id = json_extract(payload, '$.origin.item_id'),
                    online_platform = json_extract(payload, '$.origin.platform'),
                    online_video_id = json_extract(payload, '$.origin.video_id'),
                    online_page = json_extract(payload, '$.origin.page'),
                    is_temporary = CASE
                        WHEN json_extract(payload, '$.origin.temporary') IN (1, 'true') THEN 1
                        ELSE 0
                    END,
                    custom_background_id = json_extract(payload, '$.custom_background_id'),
                    has_usdx = CASE
                        WHEN json_extract(payload, '$.usdx') IS NOT NULL THEN 1
                        ELSE 0
                    END,
                    source_id = COALESCE(source_id, json_extract(payload, '$.source_id')),
                    genre = COALESCE(genre, json_extract(payload, '$.genre')),
                    transcript_source = COALESCE(
                        transcript_source,
                        lower(json_extract(payload, '$.transcript_source'))
                    );

                DROP TABLE IF EXISTS songs_fts;

                CREATE INDEX IF NOT EXISTS idx_songs_source_origin_item
                    ON songs(source_id, origin_kind, origin_item_id)
                    WHERE origin_item_id IS NOT NULL;
                CREATE INDEX IF NOT EXISTS idx_songs_online_lookup
                    ON songs(online_platform, online_video_id, online_page)
                    WHERE online_video_id IS NOT NULL;
                CREATE INDEX IF NOT EXISTS idx_songs_temporary
                    ON songs(is_temporary)
                    WHERE is_temporary = 1;
                CREATE INDEX IF NOT EXISTS idx_songs_custom_background
                    ON songs(custom_background_id)
                    WHERE custom_background_id IS NOT NULL;
                CREATE INDEX IF NOT EXISTS idx_songs_analyzed_video
                    ON songs(is_analyzed, is_video);
                CREATE INDEX IF NOT EXISTS idx_songs_has_usdx
                    ON songs(has_usdx)
                    WHERE has_usdx = 1;
                CREATE INDEX IF NOT EXISTS idx_songs_album_art
                    ON songs(album_art_path)
                    WHERE album_art_path IS NOT NULL;

                PRAGMA user_version = 5;
            ",
            )?;
            Ok(())
        })?;
    }

    Ok(())
}

pub(super) fn maybe_start_songs_json_migration() {
    let json_path = songs_path();
    if !json_path.is_file() {
        return;
    }
    let count = match with_conn(|conn| Ok(songs::table.count().get_result::<i64>(conn)?)) {
        Ok(count) => count,
        Err(_) => return,
    };
    if count > 0 {
        return;
    }

    let Ok(data) = std::fs::read_to_string(&json_path) else {
        return;
    };
    let Ok(store) = serde_json::from_str::<SongsStore>(&data) else {
        return;
    };
    let total = store.processed.len();
    if total == 0 {
        let _ = update_library_meta(&store.folder, store.count);
        let _ = std::fs::rename(&json_path, json_path.with_extension("json.bak"));
        return;
    }

    MIGRATING.store(true, Ordering::Release);
    MIGRATION_TOTAL.store(total, Ordering::Release);
    MIGRATION_DONE.store(0, Ordering::Release);

    let folder = store.folder.clone();
    let scan_count = store.count;
    let processed = store.processed;

    std::thread::spawn(move || {
        const BATCH: usize = 50;
        let _ = update_library_meta(&folder, scan_count);
        let success = migrate_song_batches(&processed, BATCH, append_songs);
        MIGRATING.store(false, Ordering::Release);
        if success {
            let _ = std::fs::rename(&json_path, json_path.with_extension("json.bak"));
        }
    });
}

fn migrate_song_batches<F>(processed: &[Song], batch: usize, mut append_fn: F) -> bool
where
    F: FnMut(&[Song]) -> Result<(), NightingaleError>,
{
    for chunk in processed.chunks(batch) {
        if append_fn(chunk).is_err() {
            return false;
        }
        MIGRATION_DONE.fetch_add(chunk.len(), Ordering::AcqRel);
    }
    true
}

/// One-shot startup migration for legacy Jellyfin pseudo paths.
pub(crate) fn rewrite_legacy_jellyfin_paths(cache_dir: &Path) -> Result<(), NightingaleError> {
    let candidates = with_conn(|conn| {
        Ok(songs::table
            .filter(songs::origin_kind.eq("jellyfin"))
            .filter(songs::path.like("jellyfin://%"))
            .select((songs::file_hash, songs::payload))
            .load::<(String, String)>(conn)?)
    })?;

    if candidates.is_empty() {
        return Ok(());
    }

    let sources_dir = cache_dir.join("sources");

    with_conn_mut(|conn| {
        conn.transaction::<_, NightingaleError, _>(|conn| {
            for (file_hash, payload) in candidates {
                let Ok(mut song) = serde_json::from_str::<Song>(&payload) else {
                    continue;
                };
                let container = match &song.origin {
                    SongOrigin::Jellyfin { container, .. } => container.clone(),
                    _ => None,
                };
                let ext = container.as_deref().unwrap_or("bin");
                let new_path = sources_dir.join(format!("{file_hash}.{ext}"));
                song.path = new_path.clone();
                let Ok(new_payload) = serde_json::to_string(&song) else {
                    continue;
                };
                diesel::update(songs::table.filter(songs::file_hash.eq(&file_hash)))
                    .set((
                        songs::path.eq(new_path.to_string_lossy().as_ref()),
                        songs::payload.eq(new_payload),
                    ))
                    .execute(conn)?;
            }
            Ok(())
        })
    })
}

#[cfg(test)]
#[allow(clippy::panic_in_result_fn)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::config::{LibrarySource, LibrarySourceEntry};
    use crate::library_db::playlists::{
        PlaylistDefinition, PlaylistSongKeyKind, replace_all_playlists_on_conn,
    };
    use crate::library_db::queries::load_meta_on_conn;
    use crate::library_db::schema::{playlist_songs, playlists};
    use crate::library_db::songs::{
        NewSongRow, backfill_source_ids_on_conn, clear_song_background_id_on_conn,
        find_online_video_song_on_conn, insert_song_row, load_temporary_online_songs_on_conn,
    };
    use crate::online_import::OnlineVideoPlatform;
    use crate::song::TranscriptSource;
    use crate::usdx::UsdxBundle;

    fn sample_song(
        path: &str,
        hash: &str,
        source_id: Option<&str>,
        origin: SongOrigin,
        custom_bg: Option<&str>,
        with_usdx: bool,
    ) -> Song {
        Song {
            path: PathBuf::from(path),
            file_hash: hash.to_string(),
            source_id: source_id.map(str::to_string),
            title: format!("Title {hash}"),
            artist: "Artist".to_string(),
            album: "Album".to_string(),
            genre: Some("Rock".to_string()),
            duration_secs: 200.0,
            album_art_path: None,
            is_analyzed: true,
            language: Some("en".to_string()),
            transcript_source: Some(TranscriptSource::Lyrics),
            key: None,
            override_key: None,
            tempo: 1.0,
            key_offset: 0,
            is_video: false,
            usdx: with_usdx.then(|| UsdxBundle {
                txt_path: PathBuf::from("/tmp/song.txt"),
                audio: PathBuf::from(path),
                vocals: None,
                instrumental: None,
                video: None,
            }),
            origin,
            no_stems: false,
            custom_background_id: custom_bg.map(str::to_string),
        }
    }

    fn seed_v1_schema(conn: &mut SqliteConnection) -> Result<(), Box<dyn std::error::Error>> {
        conn.batch_execute(
            "
            CREATE TABLE library_meta (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                folder TEXT NOT NULL DEFAULT '',
                scan_count INTEGER NOT NULL DEFAULT 0
            );
            INSERT INTO library_meta (id, folder, scan_count) VALUES (1, '/music', 1);
            CREATE TABLE songs (
                id INTEGER PRIMARY KEY,
                path TEXT NOT NULL UNIQUE,
                file_hash TEXT NOT NULL,
                title TEXT NOT NULL,
                artist TEXT NOT NULL,
                album TEXT NOT NULL,
                duration_secs REAL NOT NULL,
                album_art_path TEXT,
                is_analyzed INTEGER NOT NULL,
                language TEXT,
                transcript_source TEXT,
                is_video INTEGER NOT NULL,
                payload TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE songs_fts USING fts5(title, artist, album, content = 'songs', content_rowid = 'id');
            CREATE TABLE analysis_queue (
                file_hash TEXT PRIMARY KEY,
                status TEXT NOT NULL CHECK (status IN ('queued', 'analyzing', 'failed')),
                analyzing_pct INTEGER,
                failed_message TEXT
            );
            PRAGMA user_version = 1;
        ",
        )?;
        Ok(())
    }

    #[test]
    fn future_schema_version_fails_fast() -> Result<(), Box<dyn std::error::Error>> {
        let mut conn = SqliteConnection::establish(":memory:")?;
        configure(&mut conn)?;
        conn.batch_execute("PRAGMA user_version = 99;")?;

        let err = run_migrations(&mut conn)
            .err()
            .ok_or("expected future schema version to error")?;
        assert!(err.to_string().contains("99"));
        Ok(())
    }

    #[test]
    fn migrations_from_v1_v2_v3_v4_to_v5_preserve_rows_and_backfill_columns()
    -> Result<(), Box<dyn std::error::Error>> {
        for start_version in [1_i32, 2, 3, 4] {
            let mut conn = SqliteConnection::establish(":memory:")?;
            configure(&mut conn)?;
            seed_v1_schema(&mut conn)?;

            if start_version >= 2 {
                conn.batch_execute(
                    "
                    CREATE TABLE playlists (id TEXT PRIMARY KEY, name TEXT NOT NULL);
                    CREATE TABLE playlist_songs (
                        playlist_id TEXT NOT NULL REFERENCES playlists(id) ON DELETE CASCADE,
                        song_id INTEGER NOT NULL REFERENCES songs(id) ON DELETE CASCADE,
                        position INTEGER NOT NULL,
                        PRIMARY KEY (playlist_id, song_id)
                    );
                    PRAGMA user_version = 2;
                ",
                )?;
            }
            if start_version >= 3 {
                conn.batch_execute(
                    "ALTER TABLE songs ADD COLUMN genre TEXT; PRAGMA user_version = 3;",
                )?;
            }
            if start_version >= 4 {
                conn.batch_execute(
                    "
                    ALTER TABLE songs ADD COLUMN source_id TEXT;
                    ALTER TABLE playlists ADD COLUMN source_id TEXT NOT NULL DEFAULT '';
                    ALTER TABLE library_meta ADD COLUMN scan_source_id TEXT;
                    PRAGMA user_version = 4;
                ",
                )?;
            }

            let online_song = sample_song(
                "/cache/yt1.mp4",
                "hash_yt",
                Some("online-youtube"),
                SongOrigin::OnlineVideo {
                    platform: OnlineVideoPlatform::YouTube,
                    video_id: "dQw4w9WgXcQ".to_string(),
                    source_url: "https://youtu.be/dQw4w9WgXcQ".to_string(),
                    page: Some(2),
                    temporary: true,
                },
                Some("bg-123"),
                true,
            );
            let jf_song = sample_song(
                "/cache/jf1.flac",
                "hash_jf",
                None,
                SongOrigin::Jellyfin {
                    item_id: "jf-item-7".to_string(),
                    container: Some("flac".to_string()),
                    cover_tag: Some("tag1".to_string()),
                },
                None,
                false,
            );

            for s in [&online_song, &jf_song] {
                let payload = serde_json::to_string(s)?;
                diesel::sql_query(
                    "INSERT INTO songs (path, file_hash, title, artist, album, duration_secs, is_analyzed, is_video, payload) \
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                )
                .bind::<Text, _>(s.path.to_string_lossy().as_ref())
                .bind::<Text, _>(&s.file_hash)
                .bind::<Text, _>(&s.title)
                .bind::<Text, _>(&s.artist)
                .bind::<Text, _>(&s.album)
                .bind::<diesel::sql_types::Double, _>(s.duration_secs)
                .bind::<Integer, _>(1)
                .bind::<Integer, _>(0)
                .bind::<Text, _>(&payload)
                .execute(&mut conn)?;
            }

            if start_version >= 2 {
                conn.batch_execute(
                    "INSERT INTO playlists (id, name) VALUES ('pl1', 'Favorites'); \
                     INSERT INTO playlist_songs (playlist_id, song_id, position) VALUES ('pl1', 1, 0);",
                )?;
            }

            run_migrations(&mut conn)?;

            let final_ver = diesel::sql_query("PRAGMA user_version")
                .get_result::<UserVersion>(&mut conn)?
                .user_version;
            assert_eq!(final_ver, SCHEMA_VERSION);

            // All songs preserved
            let count = songs::table.count().get_result::<i64>(&mut conn)?;
            assert_eq!(count, 2);

            // Playlists preserved across v2/v3/v4 -> v5 (no destructive DELETE FROM playlists)
            if start_version >= 2 {
                let pl_count = playlists::table.count().get_result::<i64>(&mut conn)?;
                let ps_count = playlist_songs::table.count().get_result::<i64>(&mut conn)?;
                assert_eq!(pl_count, 1);
                assert_eq!(ps_count, 1);
            }

            // Promoted columns backfilled accurately
            let found_online = find_online_video_song_on_conn(
                &mut conn,
                OnlineVideoPlatform::YouTube,
                "dQw4w9WgXcQ",
                Some(2),
            )?;
            assert!(found_online.is_some());

            let temps = load_temporary_online_songs_on_conn(&mut conn)?;
            assert_eq!(temps.len(), 1);
            assert_eq!(temps[0].file_hash, "hash_yt");

            let has_usdx_val = songs::table
                .filter(songs::file_hash.eq("hash_yt"))
                .select(songs::has_usdx)
                .first::<bool>(&mut conn)?;
            assert!(has_usdx_val);

            let (jf_kind, jf_item) = songs::table
                .filter(songs::file_hash.eq("hash_jf"))
                .select((songs::origin_kind, songs::origin_item_id))
                .first::<(String, Option<String>)>(&mut conn)?;
            assert_eq!(jf_kind, "jellyfin");
            assert_eq!(jf_item.as_deref(), Some("jf-item-7"));

            let cleared = clear_song_background_id_on_conn(&mut conn, "bg-123")?;
            assert_eq!(cleared, 1);
            assert_eq!(clear_song_background_id_on_conn(&mut conn, "bg-123")?, 0);
        }
        Ok(())
    }

    #[test]
    fn backfill_source_ids_works_for_remote_and_folder_sources_and_meta_counts_match()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut conn = SqliteConnection::establish(":memory:")?;
        configure(&mut conn)?;
        run_migrations(&mut conn)?;

        let local_song = sample_song(
            "/music/track1.mp3",
            "h_local",
            None,
            SongOrigin::LocalFile,
            None,
            false,
        );
        let mut remote_song = sample_song(
            "/cache/sources/h_remote.flac",
            "h_remote",
            None,
            SongOrigin::Jellyfin {
                item_id: "item-42".to_string(),
                container: Some("flac".to_string()),
                cover_tag: None,
            },
            None,
            false,
        );
        remote_song.is_video = true;

        insert_song_row(&mut conn, &NewSongRow::from_song(&local_song)?)?;
        insert_song_row(&mut conn, &NewSongRow::from_song(&remote_song)?)?;

        let sources = vec![
            LibrarySourceEntry {
                id: "src-folder".to_string(),
                label: "Music".to_string(),
                source: LibrarySource::Folder {
                    path: PathBuf::from("/music"),
                },
            },
            LibrarySourceEntry {
                id: "src-jf".to_string(),
                label: "Jellyfin".to_string(),
                source: LibrarySource::Jellyfin {
                    base_url: "https://jf.example".to_string(),
                    user_id: "u1".to_string(),
                    username: "user".to_string(),
                    access_token: "tok".to_string(),
                    device_id: "dev1".to_string(),
                    library_ids: vec!["l1".to_string()],
                },
            },
        ];

        let updated = backfill_source_ids_on_conn(&mut conn, &sources)?;
        assert_eq!(updated, 2);

        let local_src = songs::table
            .filter(songs::file_hash.eq("h_local"))
            .select(songs::source_id)
            .first::<Option<String>>(&mut conn)?;
        let remote_src = songs::table
            .filter(songs::file_hash.eq("h_remote"))
            .select(songs::source_id)
            .first::<Option<String>>(&mut conn)?;
        assert_eq!(local_src.as_deref(), Some("src-folder"));
        assert_eq!(remote_src.as_deref(), Some("src-jf"));

        // Verify N+1-free replace_all_playlists_on_conn on remote item IDs
        replace_all_playlists_on_conn(
            &mut conn,
            "src-jf",
            &[PlaylistDefinition {
                id: "p1".to_string(),
                name: "Remote Mix".to_string(),
                song_keys: vec!["item-42".to_string(), "missing-item".to_string()],
            }],
            PlaylistSongKeyKind::RemoteItemId {
                origin_kind: "jellyfin",
            },
        )?;
        let linked = playlist_songs::table.count().get_result::<i64>(&mut conn)?;
        assert_eq!(linked, 1);

        // Verify single-query load_meta_on_conn aggregation
        let meta = load_meta_on_conn(&mut conn)?;
        assert_eq!(meta.processed_count, 2);
        assert_eq!(meta.songs_count, 1);
        assert_eq!(meta.videos_count, 1);
        assert_eq!(meta.analyzed_count, 2);

        Ok(())
    }
}
