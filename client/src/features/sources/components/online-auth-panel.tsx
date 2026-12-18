import { useQuery, useQueryClient } from '@tanstack/react-query';
import { AlertCircleIcon, InfoIcon, KeyRoundIcon, RefreshCwIcon } from 'lucide-react';
import { useEffect, useState } from 'react';

import {
  clearPlatformAuth,
  detectOnlineAuthBrowsers,
  getOnlineAuthOverview,
  parseOnlineImportError,
  setPlatformBrowserAuth,
  testPlatformAuth,
  uploadCookiesFile,
} from '@/bridge/online-auth';
import { t, useTranslation } from '@/i18n';
import { Alert, AlertDescription, AlertTitle } from '@/shared/components/ui/alert';
import { Button } from '@/shared/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/shared/components/ui/dialog';
import { Separator } from '@/shared/components/ui/separator';
import { Spinner } from '@/shared/components/ui/spinner';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/shared/components/ui/tabs';
import { ONLINE_AUTH_BROWSERS, ONLINE_AUTH_OVERVIEW } from '@/shared/query-keys';
import { cn } from '@/shared/utils/cn';
import type { DetectedBrowser } from '@/types/DetectedBrowser';
import type { OnlineAuthOverview } from '@/types/OnlineAuthOverview';
import type { OnlineAuthTestResult } from '@/types/OnlineAuthTestResult';
import type { OnlineVideoPlatform } from '@/types/OnlineVideoPlatform';
import type { PlatformAuthRecord } from '@/types/PlatformAuthRecord';

import { BilibiliQrSection } from './online-auth/bilibili-qr-section';
import { BrowserCookiesSection } from './online-auth/browser-cookies-section';
import { CookiesFileSection } from './online-auth/cookies-file-section';
import { PlatformStatusHeader } from './online-auth/platform-status-header';
import { isOnlineVideoPlatform, TabStatusDot, type UploadFeedback } from './online-auth/shared';
import { YoutubeJsRuntimeSection } from './online-auth/youtube-js-runtime-section';

type PlatformTabProps = {
  overview: OnlineAuthOverview;
  browsers: DetectedBrowser[];
  loadingBrowsers: boolean;
  busyPlatform: OnlineVideoPlatform | null;
  testingPlatform: OnlineVideoPlatform | null;
  testResults: Partial<Record<OnlineVideoPlatform, OnlineAuthTestResult>>;
  uploadFeedback: Partial<Record<OnlineVideoPlatform, UploadFeedback>>;
  onRefreshBrowsers: () => void;
  onSelectBrowser: (
    platform: OnlineVideoPlatform,
    browserId: string,
    profileId: string | null,
  ) => void;
  onUploadFile: (platform: OnlineVideoPlatform, file: File) => void;
  onTest: (platform: OnlineVideoPlatform) => void;
  onClear: (platform: OnlineVideoPlatform) => void;
  onBilibiliQrConfirmed: (record: PlatformAuthRecord) => void;
};

function OnlineAuthTabsView({
  activePlatform,
  onPlatformChange,
  tabProps,
}: {
  activePlatform: OnlineVideoPlatform;
  onPlatformChange: (platform: OnlineVideoPlatform) => void;
  tabProps: PlatformTabProps;
}) {
  const { youtube, bilibili, capabilities } = tabProps.overview;

  return (
    <Tabs
      value={activePlatform}
      onValueChange={(value) => {
        if (isOnlineVideoPlatform(value)) {
          onPlatformChange(value);
        }
      }}
    >
      <TabsList className="grid w-full grid-cols-2">
        <TabsTrigger value="youtube" className="gap-2">
          <TabStatusDot status={youtube.status} />
          {t('onlineImport.platformYoutube')}
        </TabsTrigger>
        <TabsTrigger value="bilibili" className="gap-2">
          <TabStatusDot status={bilibili.status} />
          {t('onlineImport.platformBilibili')}
        </TabsTrigger>
      </TabsList>

      <TabsContent value="youtube" className="mt-3 flex flex-col gap-4">
        <PlatformStatusHeader
          record={youtube}
          busy={tabProps.busyPlatform === 'youtube'}
          testing={tabProps.testingPlatform === 'youtube'}
          testResult={tabProps.testResults.youtube ?? null}
          onTest={() => tabProps.onTest('youtube')}
          onClear={() => tabProps.onClear('youtube')}
        />

        <YoutubeJsRuntimeSection status={capabilities.js_runtime} />

        <Alert className="py-2.5">
          <InfoIcon className="size-4" aria-hidden="true" />
          <AlertTitle>{t('onlineAuth.youtubeNotice.title')}</AlertTitle>
          <AlertDescription>{t('onlineAuth.youtubeNotice.description')}</AlertDescription>
        </Alert>

        <BrowserCookiesSection
          platform="youtube"
          record={youtube}
          supported={capabilities.browser_cookies_supported}
          browsers={tabProps.browsers}
          loadingBrowsers={tabProps.loadingBrowsers}
          busy={tabProps.busyPlatform === 'youtube'}
          onRefresh={tabProps.onRefreshBrowsers}
          onSelectBrowser={(browserId, profileId) =>
            tabProps.onSelectBrowser('youtube', browserId, profileId)
          }
        />

        <Separator />

        <CookiesFileSection
          platform="youtube"
          busy={tabProps.busyPlatform === 'youtube'}
          feedback={tabProps.uploadFeedback.youtube ?? null}
          onFileSelected={(file) => tabProps.onUploadFile('youtube', file)}
        />
      </TabsContent>

      <TabsContent value="bilibili" className="mt-3 flex flex-col gap-4">
        <PlatformStatusHeader
          record={bilibili}
          busy={tabProps.busyPlatform === 'bilibili'}
          testing={tabProps.testingPlatform === 'bilibili'}
          testResult={tabProps.testResults.bilibili ?? null}
          onTest={() => tabProps.onTest('bilibili')}
          onClear={() => tabProps.onClear('bilibili')}
        />

        <BilibiliQrSection
          supported={capabilities.bilibili_qr_supported}
          onConfirmed={tabProps.onBilibiliQrConfirmed}
        />

        <Separator />

        <BrowserCookiesSection
          platform="bilibili"
          record={bilibili}
          supported={capabilities.browser_cookies_supported}
          browsers={tabProps.browsers}
          loadingBrowsers={tabProps.loadingBrowsers}
          busy={tabProps.busyPlatform === 'bilibili'}
          onRefresh={tabProps.onRefreshBrowsers}
          onSelectBrowser={(browserId, profileId) =>
            tabProps.onSelectBrowser('bilibili', browserId, profileId)
          }
        />

        <Separator />

        <CookiesFileSection
          platform="bilibili"
          busy={tabProps.busyPlatform === 'bilibili'}
          feedback={tabProps.uploadFeedback.bilibili ?? null}
          onFileSelected={(file) => tabProps.onUploadFile('bilibili', file)}
        />
      </TabsContent>
    </Tabs>
  );
}

export function OnlineAuthPanel({
  initialPlatform = 'youtube',
  onAuthChanged,
  compact = false,
}: {
  initialPlatform?: OnlineVideoPlatform;
  onAuthChanged?: (platform: OnlineVideoPlatform, record: PlatformAuthRecord) => void;
  compact?: boolean;
}) {
  useTranslation();
  const queryClient = useQueryClient();

  const [activePlatform, setActivePlatform] = useState<OnlineVideoPlatform>(initialPlatform);
  const [busyPlatform, setBusyPlatform] = useState<OnlineVideoPlatform | null>(null);
  const [testingPlatform, setTestingPlatform] = useState<OnlineVideoPlatform | null>(null);
  const [testResults, setTestResults] = useState<
    Partial<Record<OnlineVideoPlatform, OnlineAuthTestResult>>
  >({});
  const [uploadFeedback, setUploadFeedback] = useState<
    Partial<Record<OnlineVideoPlatform, UploadFeedback>>
  >({});
  const [actionError, setActionError] = useState<string | null>(null);

  useEffect(() => {
    setActivePlatform(initialPlatform);
  }, [initialPlatform]);

  const overviewQuery = useQuery({
    queryKey: ONLINE_AUTH_OVERVIEW,
    queryFn: getOnlineAuthOverview,
  });

  const browserSupported = overviewQuery.data?.capabilities.browser_cookies_supported === true;

  const browsersQuery = useQuery({
    queryKey: ONLINE_AUTH_BROWSERS,
    queryFn: detectOnlineAuthBrowsers,
    enabled: browserSupported,
  });

  const notifyRecordChange = (platform: OnlineVideoPlatform, record: PlatformAuthRecord) => {
    void queryClient.invalidateQueries({ queryKey: ONLINE_AUTH_OVERVIEW });
    onAuthChanged?.(platform, record);
  };

  const handleSelectBrowser = async (
    platform: OnlineVideoPlatform,
    browserId: string,
    profileId: string | null,
  ) => {
    setBusyPlatform(platform);
    setActionError(null);
    setTestResults((prev) => ({ ...prev, [platform]: undefined }));

    try {
      const record = await setPlatformBrowserAuth(platform, browserId, profileId);
      notifyRecordChange(platform, record);
    } catch (error) {
      setActionError(error instanceof Error ? error.message : String(error));
    } finally {
      setBusyPlatform(null);
    }
  };

  const handleUploadFile = async (platform: OnlineVideoPlatform, file: File) => {
    setBusyPlatform(platform);
    setActionError(null);
    setTestResults((prev) => ({ ...prev, [platform]: undefined }));

    try {
      const record = await uploadCookiesFile(platform, file);
      setUploadFeedback((prev) => ({
        ...prev,
        [platform]: { kind: 'success', cookieCount: record.cookie_count },
      }));
      notifyRecordChange(platform, record);
    } catch (error) {
      const raw = error instanceof Error ? error.message : String(error);
      const parsed = parseOnlineImportError(raw, platform);
      setUploadFeedback((prev) => ({
        ...prev,
        [platform]: {
          kind: 'error',
          message: parsed.code === 'unknown' ? raw : t(parsed.actionableHintKey),
        },
      }));
    } finally {
      setBusyPlatform(null);
    }
  };

  const handleTest = async (platform: OnlineVideoPlatform) => {
    setBusyPlatform(platform);
    setTestingPlatform(platform);
    setActionError(null);

    try {
      const result = await testPlatformAuth(platform);
      setTestResults((prev) => ({ ...prev, [platform]: result }));
      notifyRecordChange(platform, result.record);
    } catch (error) {
      setActionError(error instanceof Error ? error.message : String(error));
    } finally {
      setBusyPlatform(null);
      setTestingPlatform(null);
    }
  };

  const handleClear = async (platform: OnlineVideoPlatform) => {
    setBusyPlatform(platform);
    setActionError(null);
    setTestResults((prev) => ({ ...prev, [platform]: undefined }));
    setUploadFeedback((prev) => ({ ...prev, [platform]: null }));

    try {
      const record = await clearPlatformAuth(platform);
      notifyRecordChange(platform, record);
    } catch (error) {
      setActionError(error instanceof Error ? error.message : String(error));
    } finally {
      setBusyPlatform(null);
    }
  };

  if (overviewQuery.isLoading) {
    return (
      <div className="flex items-center gap-2 py-6 text-xs text-muted-foreground">
        <Spinner className="size-4" />
        {t('onlineAuth.loading')}
      </div>
    );
  }

  if (overviewQuery.isError || overviewQuery.data === undefined) {
    const loadErrorText =
      overviewQuery.error instanceof Error
        ? overviewQuery.error.message
        : t('onlineAuth.loadErrorDescription');
    return (
      <Alert variant="destructive">
        <AlertCircleIcon className="size-4" aria-hidden="true" />
        <AlertTitle>{t('onlineAuth.loadErrorTitle')}</AlertTitle>
        <AlertDescription className="flex flex-col gap-2">
          <span>{loadErrorText}</span>
          <div>
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => {
                void overviewQuery.refetch();
              }}
            >
              <RefreshCwIcon aria-hidden="true" />
              {t('onlineImport.retry')}
            </Button>
          </div>
        </AlertDescription>
      </Alert>
    );
  }

  return (
    <div className={cn('flex flex-col', compact ? 'gap-3' : 'gap-4')}>
      {actionError !== null && (
        <Alert variant="destructive" className="py-2">
          <AlertCircleIcon className="size-4" aria-hidden="true" />
          <AlertTitle>{t('onlineAuth.actionErrorTitle')}</AlertTitle>
          <AlertDescription>{actionError}</AlertDescription>
        </Alert>
      )}

      <OnlineAuthTabsView
        activePlatform={activePlatform}
        onPlatformChange={setActivePlatform}
        tabProps={{
          overview: overviewQuery.data,
          browsers: browsersQuery.data ?? [],
          loadingBrowsers: browsersQuery.isFetching,
          busyPlatform,
          testingPlatform,
          testResults,
          uploadFeedback,
          onRefreshBrowsers: () => {
            void browsersQuery.refetch();
          },
          onSelectBrowser: (platform, browserId, profileId) => {
            void handleSelectBrowser(platform, browserId, profileId);
          },
          onUploadFile: (platform, file) => {
            void handleUploadFile(platform, file);
          },
          onTest: (platform) => {
            void handleTest(platform);
          },
          onClear: (platform) => {
            void handleClear(platform);
          },
          onBilibiliQrConfirmed: (record) => notifyRecordChange('bilibili', record),
        }}
      />
    </div>
  );
}

export function OnlineAuthDialog({
  open,
  onOpenChange,
  initialPlatform = 'youtube',
  onAuthChanged,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  initialPlatform?: OnlineVideoPlatform;
  onAuthChanged?: (platform: OnlineVideoPlatform, record: PlatformAuthRecord) => void;
}) {
  useTranslation();

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[85vh] overflow-y-auto sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <KeyRoundIcon className="size-4" aria-hidden="true" />
            {t('onlineAuth.dialogTitle')}
          </DialogTitle>
          <DialogDescription>{t('onlineAuth.dialogDescription')}</DialogDescription>
        </DialogHeader>

        <OnlineAuthPanel initialPlatform={initialPlatform} onAuthChanged={onAuthChanged} />
      </DialogContent>
    </Dialog>
  );
}
