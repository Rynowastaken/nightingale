import './app.css';

import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query';
import { lazy, Suspense, useEffect } from 'react';
import { BrowserRouter, Routes, Route } from 'react-router';

import { UPDATES_SUPPORTED } from '@/bridge/platform';
import { loadInterfaceLanguage } from '@/bridge/remote-control';
import { isTauri } from '@/bridge/runtime';
import { MenuFocusProvider } from '@/features/menu/providers/menu-focus-context';
import { HostAdminSetup } from '@/features/remote/host-admin-setup';
import { ToolBootstrapIndicator } from '@/features/settings/components/tool-bootstrap-indicator';
import { useUpdate } from '@/features/updates/queries/use-update';
import { syncLanguagePreference, useTranslation } from '@/i18n';
import { Toaster } from '@/shared/components/ui/sonner';
import { TooltipProvider } from '@/shared/components/ui/tooltip';
import { TauriAppShell } from '@/shared/components/window/title-bar';
import { useConfig } from '@/shared/config/use-config';
import { REMOTE_LANGUAGE } from '@/shared/query-keys';

import { NavInputProvider } from './providers/nav-input-context';
import { ThemeProvider } from './providers/theme-context';

const LibraryPage = lazy(() =>
  import('@/features/library/library-page').then((m) => ({ default: m.LibraryPage })),
);
const MenuLayout = lazy(() =>
  import('@/features/menu/menu').then((m) => ({ default: m.MenuLayout })),
);
const Playback = lazy(() =>
  import('@/features/playback/playback').then((m) => ({ default: m.Playback })),
);
const SettingsPage = lazy(() =>
  import('@/features/settings/settings').then((m) => ({ default: m.SettingsPage })),
);
const RemoteQueuePage = lazy(() =>
  import('@/features/remote/remote-queue').then((m) => ({ default: m.RemoteQueuePage })),
);
const RemoteAdminPage = lazy(() =>
  import('@/features/remote/remote-admin').then((m) => ({ default: m.RemoteAdminPage })),
);

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 30_000,
      refetchOnWindowFocus: false,
    },
  },
});

/**
 * The phone page skips the desktop shell: it has no host config, no window
 * chrome, and no business loading library or playback state.
 */
const isRemoteQueue = (): boolean => ['/q', '/admin'].includes(window.location.pathname.replace(/\/+$/, ''));

const UpdateAutoCheck = () => {
  useUpdate();

  return null;
};

const InnerWrapper = () => (
  <>
    {isTauri && window.location.pathname !== '/playback' && <HostAdminSetup />}
    <MenuFocusProvider>
      <BrowserRouter>
        <TauriAppShell>
          <Suspense fallback={null}>
            <Routes>
              <Route path="/" element={<MenuLayout />}>
                <Route index element={<LibraryPage />} />
                <Route path="settings" element={<SettingsPage />} />
              </Route>
              <Route path="/playback" element={<Playback />} />
            </Routes>
          </Suspense>
        </TauriAppShell>
      </BrowserRouter>
    </MenuFocusProvider>
    <ToolBootstrapIndicator />
    <Toaster />
    {UPDATES_SUPPORTED && <UpdateAutoCheck />}
  </>
);

/**
 * The phone is served by the LAN router, so it never receives the host's
 * bootstrap payload. Ask for the interface language so the remote reads the
 * same language the host selected.
 */
const RemoteLanguageSync = () => {
  const { data } = useQuery({
    queryKey: REMOTE_LANGUAGE,
    queryFn: loadInterfaceLanguage,
    retry: false,
  });

  useEffect(() => {
    if (data !== undefined) {
      syncLanguagePreference(data);
    }
  }, [data]);

  return null;
};

const RemoteShell = () => (
  <ThemeProvider defaultTheme="dark">
    <RemoteLanguageSync />
    <TooltipProvider>
      <BrowserRouter>
        <Suspense fallback={null}>
          <Routes>
            <Route path="/q" element={<RemoteQueuePage />} />
            <Route path="/admin" element={<RemoteAdminPage />} />
          </Routes>
        </Suspense>
      </BrowserRouter>
      <Toaster />
    </TooltipProvider>
  </ThemeProvider>
);

const ThemeWrapper = () => {
  const { data: config } = useConfig();

  useEffect(() => {
    if (config !== undefined) {
      syncLanguagePreference(config.language);
    }
  }, [config]);

  return (
    <ThemeProvider defaultTheme={config?.dark_mode === false ? 'light' : 'dark'}>
      <TooltipProvider>
        <InnerWrapper />
      </TooltipProvider>
    </ThemeProvider>
  );
};

export const App = () => {
  useTranslation();

  return (
    <NavInputProvider>
      <QueryClientProvider client={queryClient}>
        {isRemoteQueue() ? <RemoteShell /> : <ThemeWrapper />}
      </QueryClientProvider>
    </NavInputProvider>
  );
};
