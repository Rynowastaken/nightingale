//! Read-only playlist storage shared by local and remote media sources.

use std::collections::{HashMap, HashSet};

use diesel::prelude::*;

use crate::error::NightingaleError;

use super::connection::with_conn_mut;
use super::schema::{playlist_songs, playlists, songs};

#[derive(Debug, Clone)]
pub(crate) struct PlaylistDefinition {
    pub id: String,
    pub name: String,
    /// Local song paths or remote media item ids, depending on `key_kind`.
    pub song_keys: Vec<String>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum PlaylistSongKeyKind<'a> {
    LocalPath,
    RemoteItemId { origin_kind: &'a str },
}

pub(super) fn replace_all_playlists_on_conn(
    conn: &mut SqliteConnection,
    source_id: &str,
    definitions: &[PlaylistDefinition],
    key_kind: PlaylistSongKeyKind<'_>,
) -> Result<(), NightingaleError> {
    conn.transaction::<_, NightingaleError, _>(|conn| {
        diesel::delete(
            playlists::table.filter(
                playlists::source_id
                    .eq(source_id)
                    .or(playlists::source_id.eq("")),
            ),
        )
        .execute(conn)?;

        // Preload key -> song_id in a single query to avoid N+1 lookups.
        let key_to_song_id: HashMap<String, i64> = match key_kind {
            PlaylistSongKeyKind::LocalPath => songs::table
                .filter(songs::source_id.eq(source_id))
                .select((songs::path, songs::id))
                .load::<(String, i64)>(conn)?
                .into_iter()
                .collect(),
            PlaylistSongKeyKind::RemoteItemId { origin_kind } => songs::table
                .filter(songs::source_id.eq(source_id))
                .filter(songs::origin_kind.eq(origin_kind))
                .filter(songs::origin_item_id.is_not_null())
                .select((songs::origin_item_id, songs::id))
                .load::<(Option<String>, i64)>(conn)?
                .into_iter()
                .filter_map(|(item_id, id)| item_id.map(|k| (k, id)))
                .collect(),
        };

        for playlist in definitions {
            if playlist.id.is_empty() || playlist.name.trim().is_empty() {
                continue;
            }
            let playlist_id = format!("{source_id}:{}", playlist.id);
            diesel::insert_into(playlists::table)
                .values((
                    playlists::id.eq(&playlist_id),
                    playlists::name.eq(playlist.name.trim()),
                    playlists::source_id.eq(source_id),
                ))
                .execute(conn)?;

            let mut seen_song_ids = HashSet::new();
            let mut batch_rows = Vec::with_capacity(playlist.song_keys.len());
            for (position, key) in playlist.song_keys.iter().enumerate() {
                let Some(&song_id) = key_to_song_id.get(key) else {
                    continue;
                };
                if !seen_song_ids.insert(song_id) {
                    continue;
                }
                batch_rows.push((
                    playlist_songs::playlist_id.eq(playlist_id.as_str()),
                    playlist_songs::song_id.eq(song_id),
                    playlist_songs::position.eq(position as i64),
                ));
            }
            if !batch_rows.is_empty() {
                diesel::insert_into(playlist_songs::table)
                    .values(&batch_rows)
                    .execute(conn)?;
            }
        }
        Ok(())
    })
}

/// Atomically replace playlist navigation data for the active library source.
/// Entries not present in the scanned song catalogue are ignored.
pub(crate) fn replace_all_playlists(
    source_id: &str,
    definitions: &[PlaylistDefinition],
    key_kind: PlaylistSongKeyKind<'_>,
) -> Result<(), NightingaleError> {
    with_conn_mut(|conn| replace_all_playlists_on_conn(conn, source_id, definitions, key_kind))
}

pub(crate) fn delete_playlists_for_source(source_id: &str) -> Result<(), NightingaleError> {
    with_conn_mut(|conn| {
        diesel::delete(
            playlists::table.filter(
                playlists::source_id
                    .eq(source_id)
                    .or(playlists::source_id.eq("")),
            ),
        )
        .execute(conn)?;
        Ok(())
    })
}
