import { AlertCircleIcon, AlertTriangleIcon, CheckCircle2Icon } from 'lucide-react';

import { parseOnlineImportError, type ParsedOnlineImportError } from '@/bridge/online-auth';
import { formatDate, t } from '@/i18n';
import { Alert, AlertDescription, AlertTitle } from '@/shared/components/ui/alert';
import { Badge } from '@/shared/components/ui/badge';
import type { BilibiliQrPollStatus } from '@/types/BilibiliQrPollStatus';
import type { OnlineAuthStatus } from '@/types/OnlineAuthStatus';
import type { OnlineAuthTestResult } from '@/types/OnlineAuthTestResult';
import type { OnlineVideoPlatform } from '@/types/OnlineVideoPlatform';
import type { PlatformAuthRecord } from '@/types/PlatformAuthRecord';

import { POLL_INTERVAL_REALTIME_MS } from '@/shared/constants/polling';

export const QR_POLL_INTERVAL_MS = POLL_INTERVAL_REALTIME_MS;

export type UploadFeedback =
  | { kind: 'success'; cookieCount: number | null }
  | { kind: 'error'; message: string }
  | null;

export function isOnlineVideoPlatform(value: string): value is OnlineVideoPlatform {
  return value === 'youtube' || value === 'bilibili';
}

export function isQrPollingActive(status: BilibiliQrPollStatus | null): boolean {
  return status === 'waiting_scan' || status === 'scanned_waiting_confirm';
}

export function formatUnixTimestamp(unixSeconds: number | null): string | null {
  if (unixSeconds === null || !Number.isFinite(unixSeconds)) {
    return null;
  }
  return formatDate(new Date(unixSeconds * 1000), {
    dateStyle: 'medium',
    timeStyle: 'short',
  });
}

export function formatMethodLabel(record: PlatformAuthRecord): string {
  switch (record.method) {
    case 'none': {
      return t('onlineAuth.method.none');
    }
    case 'browser_cookies': {
      const browserName = record.browser ?? t('onlineAuth.method.browserFallback');
      if (record.profile !== null && record.profile !== '') {
        return t('onlineAuth.method.browserWithProfile', {
          browser: browserName,
          profile: record.profile,
        });
      }
      return t('onlineAuth.method.browser', { browser: browserName });
    }
    case 'cookies_file': {
      if (record.cookie_count !== null) {
        return t('onlineAuth.method.cookiesFileWithCount', { count: record.cookie_count });
      }
      return t('onlineAuth.method.cookiesFile');
    }
    case 'bilibili_qr': {
      return t('onlineAuth.method.bilibiliQr');
    }
  }
}

export function formatCountdown(seconds: number): string {
  const clamped = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(clamped / 60);
  const secs = clamped % 60;
  return `${mins}:${secs.toString().padStart(2, '0')}`;
}

export function parseTestFailure(
  testResult: OnlineAuthTestResult | null,
  platform: OnlineVideoPlatform,
): ParsedOnlineImportError | null {
  if (testResult === null || testResult.ok) {
    return null;
  }
  const message = testResult.error_message ?? '';
  const raw =
    testResult.error_code !== null ? `[${testResult.error_code}] ${message}` : message;
  return parseOnlineImportError(raw, platform);
}

export function StatusBadge({ status }: { status: OnlineAuthStatus }) {
  switch (status) {
    case 'signed_in': {
      return (
        <Badge
          variant="outline"
          className="border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
        >
          <CheckCircle2Icon aria-hidden="true" />
          {t('onlineAuth.status.signedIn')}
        </Badge>
      );
    }
    case 'expired': {
      return (
        <Badge
          variant="outline"
          className="border-amber-500/30 bg-amber-500/15 text-amber-700 dark:text-amber-300"
        >
          <AlertTriangleIcon aria-hidden="true" />
          {t('onlineAuth.status.expired')}
        </Badge>
      );
    }
    case 'error': {
      return (
        <Badge variant="destructive">
          <AlertCircleIcon aria-hidden="true" />
          {t('onlineAuth.status.error')}
        </Badge>
      );
    }
    case 'not_configured': {
      return <Badge variant="secondary">{t('onlineAuth.status.notConfigured')}</Badge>;
    }
  }
}

export function TabStatusDot({ status }: { status: OnlineAuthStatus }) {
  if (status === 'signed_in') {
    return <span className="size-1.5 rounded-full bg-emerald-500" aria-hidden="true" />;
  }
  if (status === 'expired') {
    return <span className="size-1.5 rounded-full bg-amber-500" aria-hidden="true" />;
  }
  if (status === 'error') {
    return <span className="size-1.5 rounded-full bg-destructive" aria-hidden="true" />;
  }
  return <span className="size-1.5 rounded-full bg-muted-foreground/40" aria-hidden="true" />;
}


export function TestWarningsAlert({ warnings }: { warnings: string[] }) {
  const uniqueWarnings = [...new Set(warnings.filter((item) => item.trim() !== ''))];
  if (uniqueWarnings.length === 0) {
    return null;
  }

  return (
    <Alert className="border-amber-500/30 bg-amber-500/10 py-2 text-amber-800 dark:text-amber-200">
      <AlertTriangleIcon className="size-4 text-amber-600 dark:text-amber-400" aria-hidden="true" />
      <AlertTitle>{t('onlineAuth.testWarningsTitle')}</AlertTitle>
      <AlertDescription className="text-amber-800/90 dark:text-amber-200/90">
        {uniqueWarnings.length === 1 ? (
          uniqueWarnings[0]
        ) : (
          <ul className="list-disc space-y-1 pl-4">
            {uniqueWarnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        )}
      </AlertDescription>
    </Alert>
  );
}

