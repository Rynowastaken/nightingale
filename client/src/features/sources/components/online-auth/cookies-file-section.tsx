import { AlertCircleIcon, CheckCircle2Icon, FileUpIcon } from 'lucide-react';
import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';

import { t } from '@/i18n';
import { Alert, AlertDescription, AlertTitle } from '@/shared/components/ui/alert';
import { Button } from '@/shared/components/ui/button';
import { Spinner } from '@/shared/components/ui/spinner';
import { cn } from '@/shared/utils/cn';
import type { OnlineVideoPlatform } from '@/types/OnlineVideoPlatform';

import type { UploadFeedback } from './shared';

function CookiesUploadAlert({ feedback }: { feedback: UploadFeedback }) {
  if (feedback === null) {
    return null;
  }
  if (feedback.kind === 'success') {
    return (
      <Alert className="py-2">
        <CheckCircle2Icon className="size-4" aria-hidden="true" />
        <AlertTitle>{t('onlineAuth.cookiesFile.successTitle')}</AlertTitle>
        <AlertDescription>
          {feedback.cookieCount !== null
            ? t('onlineAuth.cookiesFile.successWithCount', { count: feedback.cookieCount })
            : t('onlineAuth.cookiesFile.successGeneric')}
        </AlertDescription>
      </Alert>
    );
  }
  return (
    <Alert variant="destructive" className="py-2">
      <AlertCircleIcon className="size-4" aria-hidden="true" />
      <AlertTitle>{t('onlineAuth.cookiesFile.errorTitle')}</AlertTitle>
      <AlertDescription>{feedback.message}</AlertDescription>
    </Alert>
  );
}

export function CookiesFileSection({
  platform,
  busy,
  feedback,
  onFileSelected,
}: {
  platform: OnlineVideoPlatform;
  busy: boolean;
  feedback: UploadFeedback;
  onFileSelected: (file: File) => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const handleInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.item(0) ?? null;
    event.target.value = '';
    if (file !== null) {
      onFileSelected(file);
    }
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (!busy) {
      setDragging(true);
    }
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    if (busy) {
      return;
    }
    const file = event.dataTransfer.files.item(0);
    if (file !== null) {
      onFileSelected(file);
    }
  };

  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex items-center gap-1.5">
        <FileUpIcon className="size-3.5 text-muted-foreground" aria-hidden="true" />
        <h4 className="text-xs font-semibold">{t('onlineAuth.cookiesFile.title')}</h4>
      </div>
      <p className="text-xs text-muted-foreground">
        {platform === 'bilibili'
          ? t('onlineAuth.cookiesFile.descriptionBilibili')
          : t('onlineAuth.cookiesFile.descriptionYoutube')}
      </p>

      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={cn(
          'flex flex-col items-center justify-center gap-2 rounded-lg border-2 border-dashed p-4 text-center transition-colors',
          dragging ? 'border-primary bg-primary/5' : 'border-border bg-muted/20',
        )}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".txt,text/plain"
          className="sr-only"
          disabled={busy}
          onChange={handleInputChange}
        />
        <FileUpIcon className="size-5 text-muted-foreground" aria-hidden="true" />
        <p className="text-xs text-muted-foreground">{t('onlineAuth.cookiesFile.dropHint')}</p>
        <Button
          type="button"
          variant="outline"
          size="sm"
          disabled={busy}
          onClick={() => inputRef.current?.click()}
        >
          {t('onlineAuth.cookiesFile.chooseFile')}
        </Button>
        <p className="text-[11px] text-muted-foreground">
          {t('onlineAuth.cookiesFile.privacyNote')}
        </p>
      </div>

      <CookiesUploadAlert feedback={feedback} />
    </div>
  );
}

