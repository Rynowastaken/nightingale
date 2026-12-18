import { useCallback, type RefObject } from 'react';

const BORDER_PADDING = 3;

export function useScrollToSong(scrollRef: RefObject<HTMLElement | null>) {
  return useCallback(
    (index: number) => {
      const container = scrollRef.current;
      if (!container) {
        return;
      }

      const card = container.querySelector<HTMLElement>(`[data-song-index="${index}"]`);
      if (!card) {
        return;
      }

      const cardRect = card.getBoundingClientRect();
      const containerRect = container.getBoundingClientRect();
      const cardTop = cardRect.top - containerRect.top + container.scrollTop;
      const cardBottom = cardTop + cardRect.height;

      if (cardTop < container.scrollTop) {
        container.scrollTop = cardTop - BORDER_PADDING;
      } else if (cardBottom > container.scrollTop + containerRect.height) {
        container.scrollTop = cardBottom - containerRect.height + BORDER_PADDING;
      }
    },
    [scrollRef],
  );
}
