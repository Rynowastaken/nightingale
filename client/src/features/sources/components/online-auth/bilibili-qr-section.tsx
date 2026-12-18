import {
  AlertCircleIcon,
  AlertTriangleIcon,
  CheckCircle2Icon,
  QrCodeIcon,
  RefreshCwIcon,
  XIcon,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

import {
  cancelBilibiliQrLogin,
  pollBilibiliQrLogin,
  startBilibiliQrLogin,
} from '@/bridge/online-auth';
import { t } from '@/i18n';
import { Alert, AlertDescription, AlertTitle } from '@/shared/components/ui/alert';
import { Badge } from '@/shared/components/ui/badge';
import { Button } from '@/shared/components/ui/button';
import { Spinner } from '@/shared/components/ui/spinner';
import { cn } from '@/shared/utils/cn';
import type { BilibiliQrPollStatus } from '@/types/BilibiliQrPollStatus';
import type { BilibiliQrStart } from '@/types/BilibiliQrStart';
import type { PlatformAuthRecord } from '@/types/PlatformAuthRecord';

import { formatCountdown, isQrPollingActive, QR_POLL_INTERVAL_MS } from './shared';

function BilibiliQrStatusPill({
  status,
  secondsLeft,
}: {
  status: BilibiliQrPollStatus;
  secondsLeft: number;
}) {
  switch (status) {
    case 'waiting_scan': {
      return (
        <Badge variant="secondary">
          <Spinner className="size-3" />
          {t('onlineAuth.bilibiliQr.statusWaiting', { time: formatCountdown(secondsLeft) })}
        </Badge>
      );
    }
    case 'scanned_waiting_confirm': {
      return (
        <Badge
          variant="outline"
          className="border-amber-500/30 bg-amber-500/15 text-amber-700 dark:text-amber-300"
        >
          <Spinner className="size-3" />
          {t('onlineAuth.bilibiliQr.statusScanned')}
        </Badge>
      );
    }
    case 'confirmed': {
      return (
        <Badge
          variant="outline"
          className="border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
        >
          <CheckCircle2Icon aria-hidden="true" />
          {t('onlineAuth.bilibiliQr.statusConfirmed')}
        </Badge>
      );
    }
    case 'expired': {
      return (
        <Badge variant="destructive">
          <AlertTriangleIcon aria-hidden="true" />
          {t('onlineAuth.bilibiliQr.statusExpired')}
        </Badge>
      );
    }
    case 'cancelled': {
      return <Badge variant="secondary">{t('onlineAuth.bilibiliQr.statusCancelled')}</Badge>;
    }
    case 'error': {
      return (
        <Badge variant="destructive">
          <AlertCircleIcon aria-hidden="true" />
          {t('onlineAuth.bilibiliQr.statusError')}
        </Badge>
      );
    }
  }
}

function BilibiliQrActiveCard({
  session,
  pollStatus,
  pollMessage,
  secondsLeft,
  starting,
  onCancel,
  onRegenerate,
}: {
  session: BilibiliQrStart;
  pollStatus: BilibiliQrPollStatus | null;
  pollMessage: string | null;
  secondsLeft: number;
  starting: boolean;
  onCancel: () => void;
  onRegenerate: () => void;
}) {
  const polling = isQrPollingActive(pollStatus);
  const dimmed = !polling && pollStatus !== 'confirmed';

  return (
    <div className="flex flex-col items-center gap-2.5 rounded-md border bg-background/80 p-3">
      {session.qr_svg !== null && session.qr_svg !== '' && (
        <img
          src={`data:image/svg+xml;utf8,${encodeURIComponent(session.qr_svg)}`}
          alt={t('onlineAuth.bilibiliQr.qrAlt')}
          className={cn('size-44 rounded-md bg-white p-2 shadow-xs', dimmed && 'opacity-45')}
        />
      )}

      {pollStatus !== null && (
        <BilibiliQrStatusPill status={pollStatus} secondsLeft={secondsLeft} />
      )}

      {pollMessage !== null && (
        <p className="text-center text-xs text-muted-foreground">{pollMessage}</p>
      )}

      <div className="flex items-center gap-2">
        {polling ? (
          <Button type="button" variant="outline" size="sm" onClick={onCancel}>
            <XIcon aria-hidden="true" />
            {t('common.actions.cancel')}
          </Button>
        ) : (
          <Button type="button" size="sm" disabled={starting} onClick={onRegenerate}>
            {starting ? <Spinner className="size-3.5" /> : <RefreshCwIcon aria-hidden="true" />}
            {t('onlineAuth.bilibiliQr.regenerateButton')}
          </Button>
        )}
      </div>
    </div>
  );
}

export function BilibiliQrSection({
  supported,
  onConfirmed,
}: {
  supported: boolean;
  onConfirmed: (record: PlatformAuthRecord) => void;
}) {
  const [session, setSession] = useState<BilibiliQrStart | null>(null);
  const [pollStatus, setPollStatus] = useState<BilibiliQrPollStatus | null>(null);
  const [pollMessage, setPollMessage] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [secondsLeft, setSecondsLeft] = useState(0);

  const activeSessionRef = useRef<string | null>(null);
  const onConfirmedRef = useRef(onConfirmed);
  onConfirmedRef.current = onConfirmed;

  useEffect(() => {
    activeSessionRef.current =
      session !== null && isQrPollingActive(pollStatus) ? session.session_id : null;
  }, [session, pollStatus]);

  useEffect(() => {
    return () => {
      const pendingId = activeSessionRef.current;
      if (pendingId !== null) {
        void cancelBilibiliQrLogin(pendingId).catch(() => {});
      }
    };
  }, []);

  useEffect(() => {
    if (session === null || !isQrPollingActive(pollStatus)) {
      return undefined;
    }

    const updateRemaining = () => {
      setSecondsLeft(Math.max(0, session.expires_at_unix - Math.floor(Date.now() / 1000)));
    };

    updateRemaining();
    const timer = window.setInterval(updateRemaining, 1000);
    return () => window.clearInterval(timer);
  }, [session, pollStatus]);

  useEffect(() => {
    if (session === null || !isQrPollingActive(pollStatus)) {
      return undefined;
    }

    let cancelled = false;
    const sessionId = session.session_id;

    const pollOnce = async () => {
      try {
        const result = await pollBilibiliQrLogin(sessionId);
        if (cancelled) {
          return;
        }
        setPollStatus(result.status);
        setPollMessage(result.message !== '' ? result.message : null);
        if (result.status === 'confirmed' && result.record !== null) {
          onConfirmedRef.current(result.record);
        }
      } catch (error) {
        if (cancelled) {
          return;
        }
        setPollStatus('error');
        setErrorMessage(error instanceof Error ? error.message : String(error));
      }
    };

    const interval = window.setInterval(() => {
      void pollOnce();
    }, QR_POLL_INTERVAL_MS);

    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, [session, pollStatus]);

  if (!supported) {
    return null;
  }

  const handleStartQr = async () => {
    if (starting) {
      return;
    }
    const previousId = activeSessionRef.current;
    if (previousId !== null) {
      void cancelBilibiliQrLogin(previousId).catch(() => {});
    }

    setStarting(true);
    setErrorMessage(null);
    setPollMessage(null);

    try {
      const started = await startBilibiliQrLogin();
      setSession(started);
      setPollStatus('waiting_scan');
      setSecondsLeft(Math.max(0, started.expires_at_unix - Math.floor(Date.now() / 1000)));
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : String(error));
    } finally {
      setStarting(false);
    }
  };

  const handleCancelQr = async () => {
    const currentId = session?.session_id ?? null;
    setPollStatus('cancelled');
    if (currentId !== null) {
      await cancelBilibiliQrLogin(currentId).catch(() => {});
    }
  };

  return (
    <div className="flex flex-col gap-3 rounded-lg border bg-muted/20 p-3">
      <div className="flex flex-col gap-0.5">
        <div className="flex items-center gap-1.5">
          <QrCodeIcon className="size-4 text-primary" aria-hidden="true" />
          <h4 className="text-xs font-semibold">{t('onlineAuth.bilibiliQr.title')}</h4>
          <Badge variant="secondary">{t('onlineAuth.bilibiliQr.recommendedBadge')}</Badge>
        </div>
        <p className="text-xs text-muted-foreground">{t('onlineAuth.bilibiliQr.description')}</p>
      </div>

      {session === null ? (
        <div>
          <Button
            type="button"
            size="sm"
            disabled={starting}
            onClick={() => {
              void handleStartQr();
            }}
          >
            {starting ? <Spinner className="size-3.5" /> : <QrCodeIcon aria-hidden="true" />}
            {t('onlineAuth.bilibiliQr.generateButton')}
          </Button>
        </div>
      ) : (
        <BilibiliQrActiveCard
          session={session}
          pollStatus={pollStatus}
          pollMessage={pollMessage}
          secondsLeft={secondsLeft}
          starting={starting}
          onCancel={() => {
            void handleCancelQr();
          }}
          onRegenerate={() => {
            void handleStartQr();
          }}
        />
      )}

      {errorMessage !== null && (
        <Alert variant="destructive" className="py-2">
          <AlertCircleIcon className="size-4" aria-hidden="true" />
          <AlertTitle>{t('onlineAuth.bilibiliQr.errorTitle')}</AlertTitle>
          <AlertDescription>{errorMessage}</AlertDescription>
        </Alert>
      )}
    </div>
  );
}

