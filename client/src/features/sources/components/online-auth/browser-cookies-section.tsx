import { CheckCircle2Icon, GlobeIcon, MonitorIcon } from 'lucide-react';
import { useState } from 'react';

import { t } from '@/i18n';
import { Alert, AlertDescription, AlertTitle } from '@/shared/components/ui/alert';
import { Badge } from '@/shared/components/ui/badge';
import { Button } from '@/shared/components/ui/button';
import { Spinner } from '@/shared/components/ui/spinner';
import { cn } from '@/shared/utils/cn';
import type { DetectedBrowser } from '@/types/DetectedBrowser';
import type { PlatformAuthRecord } from '@/types/PlatformAuthRecord';

function BrowserItemCard({
  browser,
  record,
  busy,
  onSelect,
}: {
  browser: DetectedBrowser;
  record: PlatformAuthRecord;
  busy: boolean;
  onSelect: (browserId: string, profileId: string | null) => void;
}) {
  const isSelectedBrowser = record.method === 'browser_cookies' && record.browser === browser.id;
  const isDefaultSelected = isSelectedBrowser && record.profile === null;

  return (
    <div className="flex flex-col gap-2 rounded-md border bg-background/60 p-2.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium">{browser.display_name}</span>
        {browser.profiles.length === 0 && (
          <Button
            type="button"
            size="sm"
            variant={isDefaultSelected ? 'default' : 'outline'}
            disabled={busy}
            onClick={() => onSelect(browser.id, null)}
          >
            {isDefaultSelected
              ? t('onlineAuth.browser.selected')
              : t('onlineAuth.browser.useBrowser')}
          </Button>
        )}
      </div>

      {browser.profiles.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {browser.profiles.map((profile) => {
            const isSelected = isSelectedBrowser && record.profile === profile.id;
            return (
              <Button
                key={`${browser.id}:${profile.id}`}
                type="button"
                size="sm"
                variant={isSelected ? 'default' : 'outline'}
                disabled={busy}
                onClick={() => onSelect(browser.id, profile.id)}
              >
                {profile.display_name}
              </Button>
            );
          })}
        </div>
      )}

      {browser.note !== null && browser.note !== '' && (
        <p className="text-[11px] text-muted-foreground">{browser.note}</p>
      )}
    </div>
  );
}

export function BrowserCookiesSection({
  platform,
  record,
  supported,
  browsers,
  loadingBrowsers,
  busy,
  onRefresh,
  onSelectBrowser,
}: {
  platform: OnlineVideoPlatform;
  record: PlatformAuthRecord;
  supported: boolean;
  browsers: DetectedBrowser[];
  loadingBrowsers: boolean;
  busy: boolean;
  onRefresh: () => void;
  onSelectBrowser: (browserId: string, profileId: string | null) => void;
}) {
  if (!supported) {
    return (
      <div className="flex flex-col gap-1.5 rounded-lg border border-dashed bg-muted/20 p-3">
        <div className="flex items-center gap-1.5 text-xs font-medium">
          <MonitorIcon className="size-3.5 text-muted-foreground" aria-hidden="true" />
          {t('onlineAuth.browser.title')}
        </div>
        <p className="text-xs text-muted-foreground">
          {platform === 'bilibili'
            ? t('onlineAuth.browser.webUnsupportedBilibili')
            : t('onlineAuth.browser.webUnsupportedYoutube')}
        </p>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <GlobeIcon className="size-3.5 text-muted-foreground" aria-hidden="true" />
          <h4 className="text-xs font-semibold">{t('onlineAuth.browser.title')}</h4>
        </div>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          disabled={loadingBrowsers || busy}
          onClick={onRefresh}
        >
          <RefreshCwIcon
            className={cn('size-3.5', loadingBrowsers && 'animate-spin')}
            aria-hidden="true"
          />
          {t('onlineAuth.browser.refresh')}
        </Button>
      </div>

      <p className="text-xs text-muted-foreground">{t('onlineAuth.browser.description')}</p>

      {loadingBrowsers && (
        <div className="flex items-center gap-2 py-2 text-xs text-muted-foreground">
          <Spinner className="size-3.5" />
          {t('onlineAuth.browser.detecting')}
        </div>
      )}

      {!loadingBrowsers && browsers.length === 0 && (
        <p className="rounded-md border border-dashed p-3 text-xs text-muted-foreground">
          {t('onlineAuth.browser.noneDetected')}
        </p>
      )}

      {!loadingBrowsers && browsers.length > 0 && (
        <div className="flex flex-col gap-2">
          {browsers.map((browser) => (
            <BrowserItemCard
              key={browser.id}
              browser={browser}
              record={record}
              busy={busy}
              onSelect={onSelectBrowser}
            />
          ))}
        </div>
      )}
    </div>
  );
}

