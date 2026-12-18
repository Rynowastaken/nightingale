import { useQueryClient } from '@tanstack/react-query';
import {
  AlertTriangleIcon,
  CheckCircle2Icon,
  DownloadIcon,
  TerminalIcon,
  XIcon,
} from 'lucide-react';
import { useEffect, useState } from 'react';

import type { UnlistenFn } from '@/bridge/runtime';
import {
  cancelToolOperation,
  ensureToolReady,
  subscribeToolProgress,
} from '@/bridge/tools';
import { t } from '@/i18n';
import { Alert, AlertDescription, AlertTitle } from '@/shared/components/ui/alert';
import { Badge } from '@/shared/components/ui/badge';
import { Button } from '@/shared/components/ui/button';
import { Spinner } from '@/shared/components/ui/spinner';
import { ONLINE_AUTH_OVERVIEW, TOOLS_OVERVIEW } from '@/shared/query-keys';
import type { JsRuntimeKind } from '@/types/JsRuntimeKind';
import type { JsRuntimeStatus } from '@/types/JsRuntimeStatus';
import type { ToolProgressEvent } from '@/types/ToolProgressEvent';

function formatJsRuntimeName(kind: JsRuntimeKind): string {
  switch (kind) {
    case 'deno': {
      return 'Deno';
    }
    case 'node': {
      return 'Node.js';
    }
  }
}

function formatJsRuntimeSource(source: string): string {
  switch (source) {
    case 'configured': {
      return t('onlineAuth.jsRuntime.sourceConfigured');
    }
    case 'bundled': {
      return t('onlineAuth.jsRuntime.sourceBundled');
    }
    case 'managed': {
      return t('onlineAuth.jsRuntime.sourceManaged');
    }
    case 'vendor': {
      return t('onlineAuth.jsRuntime.sourceVendor');
    }
    case 'env_override': {
      return t('onlineAuth.jsRuntime.sourceEnvOverride');
    }
    case 'path': {
      return t('onlineAuth.jsRuntime.sourcePath');
    }
    case 'user_install': {
      return t('onlineAuth.jsRuntime.sourceUserInstall');
    }
    case 'system': {
      return t('onlineAuth.jsRuntime.sourceSystem');
    }
    default: {
      return source;
    }
  }
}


function YoutubeJsRuntimeMissingCard() {
  const queryClient = useQueryClient();
  const [downloading, setDownloading] = useState(false);
  const [progress, setProgress] = useState<ToolProgressEvent | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const unsubPromise = subscribeToolProgress((event: ToolProgressEvent) => {
      if (!active || event.tool !== 'deno') {
        return;
      }
      setProgress(event);
      if (event.state === 'ready') {
        setDownloading(false);
        setDownloadError(null);
        void queryClient.invalidateQueries({ queryKey: ONLINE_AUTH_OVERVIEW });
        void queryClient.invalidateQueries({ queryKey: TOOLS_OVERVIEW });
      } else if (event.state === 'failed' || event.state === 'cancelled') {
        setDownloading(false);
        if (event.error?.message) {
          setDownloadError(event.error.message);
        }
      }
    });
    return () => {
      active = false;
      void unsubPromise.then((unsub: UnlistenFn) => unsub());
    };
  }, [queryClient]);

  const handleDownloadDeno = () => {
    setDownloading(true);
    setDownloadError(null);
    void ensureToolReady('deno')
      .then(() => {
        void queryClient.invalidateQueries({ queryKey: ONLINE_AUTH_OVERVIEW });
        void queryClient.invalidateQueries({ queryKey: TOOLS_OVERVIEW });
      })
      .catch((error: unknown) => {
        setDownloadError(error instanceof Error ? error.message : String(error));
      })
      .finally(() => {
        setDownloading(false);
      });
  };

  return (
    <div className="flex flex-col gap-2 rounded-lg border bg-muted/20 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-xs font-semibold">
          <TerminalIcon className="size-3.5 text-muted-foreground" aria-hidden="true" />
          <span>{t('onlineAuth.jsRuntime.title')}</span>
        </div>
        <div className="flex items-center gap-2">
          <Badge
            variant="outline"
            className="border-amber-500/30 bg-amber-500/15 text-amber-700 dark:text-amber-300"
          >
            <AlertTriangleIcon aria-hidden="true" />
            {t('onlineAuth.jsRuntime.statusMissing')}
          </Badge>
          {downloading ? (
            <Button
              size="xs"
              variant="outline"
              onClick={() => void cancelToolOperation('deno')}
            >
              <XIcon className="size-3" aria-hidden="true" />
              {t('common.actions.cancel')}
            </Button>
          ) : (
            <Button size="xs" variant="secondary" onClick={handleDownloadDeno}>
              <DownloadIcon className="size-3" aria-hidden="true" />
              {t('onlineAuth.jsRuntime.downloadDeno')}
            </Button>
          )}
        </div>
      </div>

      {downloading && progress !== null ? (
        <div className="flex items-center gap-2 text-xs text-muted-foreground">
          <Spinner className="size-3.5" />
          <span>
            {progress.message ?? t(`tools.state.${progress.state}`)}
            {progress.percent !== null ? ` (${Math.round(progress.percent)}%)` : ''}
          </span>
        </div>
      ) : null}

      <Alert className="border-amber-500/30 bg-amber-500/10 py-2 text-amber-800 dark:text-amber-200">
        <AlertTriangleIcon
          className="size-4 text-amber-600 dark:text-amber-400"
          aria-hidden="true"
        />
        <AlertTitle>{t('onlineAuth.jsRuntime.missingTitle')}</AlertTitle>
        <AlertDescription className="text-amber-800/90 dark:text-amber-200/90">
          {downloadError ?? t('onlineAuth.jsRuntime.missingDescription')}
        </AlertDescription>
      </Alert>
    </div>
  );
}

function YoutubeJsRuntimeStatusBadge({ outdated }: { outdated: boolean }) {
  if (outdated) {
    return (
      <Badge
        variant="outline"
        className="border-amber-500/30 bg-amber-500/15 text-amber-700 dark:text-amber-300"
      >
        <AlertTriangleIcon aria-hidden="true" />
        {t('onlineAuth.jsRuntime.statusOutdated')}
      </Badge>
    );
  }
  return (
    <Badge
      variant="outline"
      className="border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
    >
      <CheckCircle2Icon aria-hidden="true" />
      {t('onlineAuth.jsRuntime.statusAvailable')}
    </Badge>
  );
}

export function YoutubeJsRuntimeSection({ status }: { status: JsRuntimeStatus }) {
  const { available, selected, warning } = status;
  if (!available || selected === null) {
    return <YoutubeJsRuntimeMissingCard />;
  }

  const trimmedWarning = warning?.trim() ?? '';
  const showWarning = !selected.meets_recommended_version || trimmedWarning !== '';
  const warningText =
    trimmedWarning !== '' ? trimmedWarning : t('onlineAuth.jsRuntime.outdatedFallback');

  return (
    <div className="flex flex-col gap-2 rounded-lg border bg-muted/20 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          <TerminalIcon className="size-3.5 text-muted-foreground" aria-hidden="true" />
          <span className="font-semibold">{t('onlineAuth.jsRuntime.title')}</span>
          <span className="text-muted-foreground">·</span>
          <span className="font-medium text-foreground">{formatJsRuntimeName(selected.kind)}</span>
          {selected.version !== null && selected.version !== '' && (
            <span className="font-mono text-muted-foreground">{selected.version}</span>
          )}
          <Badge variant="secondary">{formatJsRuntimeSource(selected.source)}</Badge>
        </div>

        <YoutubeJsRuntimeStatusBadge outdated={showWarning} />
      </div>

      {showWarning && (
        <Alert className="border-amber-500/30 bg-amber-500/10 py-2 text-amber-800 dark:text-amber-200">
          <AlertTriangleIcon
            className="size-4 text-amber-600 dark:text-amber-400"
            aria-hidden="true"
          />
          <AlertTitle>{t('onlineAuth.jsRuntime.warningTitle')}</AlertTitle>
          <AlertDescription className="text-amber-800/90 dark:text-amber-200/90">
            {warningText}
          </AlertDescription>
        </Alert>
      )}
    </div>
  );
}

