import { AlertCircleIcon, CheckCircle2Icon, ShieldCheckIcon, Trash2Icon } from 'lucide-react';

import { t } from '@/i18n';
import { Alert, AlertDescription, AlertTitle } from '@/shared/components/ui/alert';
import { Button } from '@/shared/components/ui/button';
import { Spinner } from '@/shared/components/ui/spinner';
import type { OnlineAuthTestResult } from '@/types/OnlineAuthTestResult';
import type { PlatformAuthRecord } from '@/types/PlatformAuthRecord';

import {
  formatMethodLabel,
  formatUnixTimestamp,
  parseTestFailure,
  StatusBadge,
  TestWarningsAlert,
} from './shared';

function PlatformStatusAlerts({
  record,
  testResult,
}: {
  record: PlatformAuthRecord;
  testResult: OnlineAuthTestResult | null;
}) {
  const parsedTestError = parseTestFailure(testResult, record.platform);

  return (
    <>
      {record.status === 'expired' && (
        <p className="text-xs text-amber-700 dark:text-amber-300">
          {t('onlineAuth.expiredPrompt')}
        </p>
      )}

      {record.status === 'error' && record.last_error_message !== null && (
        <p className="text-xs text-destructive">{record.last_error_message}</p>
      )}

      {testResult !== null && testResult.ok && (
        <Alert className="py-2">
          <CheckCircle2Icon className="size-4" aria-hidden="true" />
          <AlertTitle>{t('onlineAuth.testSuccessTitle')}</AlertTitle>
          <AlertDescription>{t('onlineAuth.testSuccessDescription')}</AlertDescription>
        </Alert>
      )}

      {parsedTestError !== null && (
        <Alert variant="destructive" className="py-2">
          <AlertCircleIcon className="size-4" aria-hidden="true" />
          <AlertTitle>{t(parsedTestError.titleKey)}</AlertTitle>
          <AlertDescription>{t(parsedTestError.actionableHintKey)}</AlertDescription>
        </Alert>
      )}

      {testResult !== null && <TestWarningsAlert warnings={testResult.warnings} />}
    </>
  );
}

export function PlatformStatusHeader({
  record,
  busy,
  testing,
  testResult,
  onTest,
  onClear,
}: {
  record: PlatformAuthRecord;
  busy: boolean;
  testing: boolean;
  testResult: OnlineAuthTestResult | null;
  onTest: () => void;
  onClear: () => void;
}) {
  const verifiedText = formatUnixTimestamp(record.verified_at_unix);
  const hasConfig = record.method !== 'none';

  return (
    <div className="flex flex-col gap-3 rounded-lg border bg-muted/30 p-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex flex-col gap-1">
          <div className="flex flex-wrap items-center gap-2">
            <StatusBadge status={record.status} />
            <span className="text-xs font-medium text-foreground">{formatMethodLabel(record)}</span>
          </div>
          {record.account_label !== null && record.account_label !== '' && (
            <p className="text-xs text-muted-foreground">
              {t('onlineAuth.accountLabel', { account: record.account_label })}
            </p>
          )}
          {verifiedText !== null && (
            <p className="text-[11px] text-muted-foreground">
              {t('onlineAuth.verifiedAt', { time: verifiedText })}
            </p>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={busy || !hasConfig}
            onClick={onTest}
          >
            {testing ? <Spinner className="size-3.5" /> : <ShieldCheckIcon aria-hidden="true" />}
            {t('onlineAuth.actions.test')}
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            disabled={busy || !hasConfig}
            onClick={onClear}
          >
            <Trash2Icon aria-hidden="true" />
            {t('onlineAuth.actions.clear')}
          </Button>
        </div>
      </div>

      <PlatformStatusAlerts record={record} testResult={testResult} />
    </div>
  );
}

