import { useInfiniteQuery, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useRef } from 'react';
import { listen } from '@/bridge/runtime';

import { onAnalysisProgress } from '@/bridge/analysis';
import { getPreloadedSongsMeta, loadAnalysisQueue, loadSongs, loadSongsMeta } from '@/bridge/songs';
import {
  applyProgressSnapshot,
  loadPersistedAnalysisProgress,
  persistAnalysisProgress,
  rehydrateAnalysisQueue,
} from '@/features/library/lib/analysis-progress';
import { useLibraryFilter } from '@/features/menu/hooks/use-library-filter';
import { useSearch } from '@/features/menu/hooks/use-search';
import { useConfig } from '@/shared/config/use-config';
import { POLL_INTERVAL_FAST_MS, POLL_INTERVAL_IDLE_MS } from '@/shared/constants/polling';
import { ANALYSIS_QUEUE, SONGS, SONGS_META, MENU } from '@/shared/query-keys';
import type { AnalysisQueue } from '@/types/AnalysisQueue';
import type { LibraryMenuFilters } from '@/types/LibraryMenuFilters';
import type { LoadSongsParams } from '@/types/LoadSongsParams';
import type { SongsMeta } from '@/types/SongsMeta';

const PAGE_SIZE = 25;

type RawLibraryFilter = Pick<
  ReturnType<typeof useLibraryFilter>,
  | 'artist'
  | 'album'
  | 'genre'
  | 'playlist'
  | 'folder'
  | 'query'
  | 'status'
  | 'transcript_source'
  | 'source_id'
>;

const buildLibraryMenuFilters = (filter: RawLibraryFilter): LibraryMenuFilters => ({
  artist: filter.artist ?? null,
  album: filter.album ?? null,
  genre: filter.genre ?? null,
  playlist: filter.playlist ?? null,
  folder: filter.folder,
  query: filter.query ?? null,
  status: filter.status ?? null,
  transcript_source: filter.transcript_source ?? null,
  source_id: filter.source_id ?? null,
  search: null,
});

export const useSongsMeta = () => {
  const queryClient = useQueryClient();
  const prevMetaRef = useRef<{ count: number; processed: number } | null>(null);
  useEffect(() => {
    let disposed = false;
    let stop: (() => void) | undefined;
    void listen('online-queue-library-changed', () => {
      for (const queryKey of [SONGS, SONGS_META, MENU, ANALYSIS_QUEUE]) {
        void queryClient.invalidateQueries({ queryKey });
      }
    }).then((unlisten) => {
      if (disposed) unlisten(); else stop = unlisten;
    }).catch(() => {});
    return () => { disposed = true; stop?.(); };
  }, [queryClient]);
  const preloaded = getPreloadedSongsMeta();

  return useQuery({
    queryKey: SONGS_META,
    queryFn: loadSongsMeta,
    refetchInterval: (data) =>
      data && data.count === data.processed_count ? POLL_INTERVAL_IDLE_MS : POLL_INTERVAL_FAST_MS,
    ...(preloaded !== undefined ? { initialData: preloaded } : {}),
    onSuccess: ({ count, processed_count }: SongsMeta) => {
      const prev = prevMetaRef.current;
      prevMetaRef.current = { count, processed: processed_count };
      if (prev !== null && (prev.processed !== processed_count || prev.count !== count)) {
        void queryClient.invalidateQueries({ queryKey: SONGS });
        void queryClient.invalidateQueries({ queryKey: MENU });
      }
    },
  });
};

export const useSongs = (enabled = true) => {
  const { data: config } = useConfig();
  const { search } = useSearch();
  const filter = useLibraryFilter();
  const { artist, album, genre, playlist, folder, query, status, transcript_source, source_id } =
    filter;
  const sort = config?.song_list_sort ?? [];

  return useInfiniteQuery({
    enabled,
    queryKey: [
      ...SONGS,
      search,
      artist,
      album,
      genre,
      playlist,
      folder,
      query,
      status,
      transcript_source,
      source_id,
      sort,
    ],
    queryFn: ({ pageParam = 0 }: { pageParam?: number }) => {
      const params: LoadSongsParams = {
        search: search || null,
        filters: buildLibraryMenuFilters(filter),
        sort: sort.length === 0 ? null : sort,
        skip: pageParam,
        take: PAGE_SIZE,
      };
      return loadSongs(params);
    },
    getNextPageParam: (lastPage, allPages) => {
      const loaded = allPages.reduce((sum, page) => sum + page.processed.length, 0);
      return loaded < lastPage.processed_count ? loaded : undefined;
    },
  });
};

export const useAnalysisQueue = () => {
  const queryClient = useQueryClient();
  const prevEntriesRef = useRef<string | null>(null);

  useEffect(() => {
    let disposed = false;
    let stop: (() => void) | undefined;

    void onAnalysisProgress((snapshot) => {
      queryClient.setQueryData<AnalysisQueue>(ANALYSIS_QUEUE, (previous) => {
        const next = applyProgressSnapshot(previous, snapshot);
        persistAnalysisProgress(next.progress);
        return next;
      });
      if (
        snapshot.status === 'completed' ||
        snapshot.status === 'failed' ||
        snapshot.status === 'cancelled'
      ) {
        void queryClient.invalidateQueries({ queryKey: SONGS });
        void queryClient.invalidateQueries({ queryKey: MENU });
        void queryClient.invalidateQueries({ queryKey: SONGS_META });
        void queryClient.invalidateQueries({ queryKey: ANALYSIS_QUEUE });
      }
    })
      .then((unlisten) => {
        if (disposed) {
          unlisten();
        } else {
          stop = unlisten;
        }
      })
      .catch(() => {});

    return () => {
      disposed = true;
      stop?.();
    };
  }, [queryClient]);

  return useQuery({
    queryKey: ANALYSIS_QUEUE,
    queryFn: async () => {
      const backendQueue = await loadAnalysisQueue();
      const cached = queryClient.getQueryData<AnalysisQueue>(ANALYSIS_QUEUE)?.progress;
      const merged = rehydrateAnalysisQueue(
        backendQueue,
        cached ?? loadPersistedAnalysisProgress(),
      );
      persistAnalysisProgress(merged.progress);
      return merged;
    },
    refetchInterval: POLL_INTERVAL_FAST_MS,
    refetchOnMount: 'always',
    refetchOnWindowFocus: true,
    onSuccess: (data: AnalysisQueue) => {
      const entries = Object.entries(data.entries)
        .toSorted(([a], [b]) => a.localeCompare(b))
        .map(([hash, status]) => `${hash}:${JSON.stringify(status)}`)
        .join('|');
      const previous = prevEntriesRef.current;

      if (previous !== null && previous !== entries) {
        void queryClient.invalidateQueries({ queryKey: SONGS });
        void queryClient.invalidateQueries({ queryKey: MENU });
        void queryClient.invalidateQueries({ queryKey: SONGS_META });
      }

      prevEntriesRef.current = entries;
    },
  });
};

