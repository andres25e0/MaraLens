import { useCallback, useEffect, useLayoutEffect, useRef, type RefObject } from "react";

/**
 * Returns a function whose identity never changes but always runs the latest `fn`. Lets memoized
 * panels skip re-renders without their handlers ever seeing an outdated recipe or selection.
 */
export function useEvent<A extends unknown[], R>(fn: (...args: A) => R): (...args: A) => R {
  const latest = useRef(fn);
  useLayoutEffect(() => {
    latest.current = fn;
  });
  return useCallback((...args: A) => latest.current(...args), []);
}

/** Runs `action` once, `delayMs` after the last `schedule()`; `flush()` runs a pending one now. */
export function useDeferred(action: () => void, delayMs: number) {
  const run = useEvent(action);
  const timer = useRef<number | null>(null);

  const cancel = useCallback(() => {
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = null;
  }, []);

  const flush = useCallback(() => {
    if (timer.current === null) return;
    cancel();
    run();
  }, [cancel, run]);

  const schedule = useCallback(() => {
    cancel();
    timer.current = window.setTimeout(() => {
      timer.current = null;
      run();
    }, delayMs);
  }, [cancel, delayMs, run]);

  // Never lose a pending action when the control disappears.
  useEffect(() => flush, [flush]);

  return { schedule, flush, cancel };
}

/** Reports the `data-photo-id` of each child as it scrolls into (or near) view of the container. */
export function useVisiblePhotos(
  container: RefObject<HTMLElement | null>,
  photos: { id: string }[],
  onVisible: (ids: string[]) => void
) {
  // Editing a photo replaces the array but not the ids: do not observe everything again.
  const idsRef = useRef<string[]>([]);
  const sameIds =
    idsRef.current.length === photos.length && photos.every((p, i) => p.id === idsRef.current[i]);
  if (!sameIds) idsRef.current = photos.map((p) => p.id);
  const ids = idsRef.current;

  useEffect(() => {
    const root = container.current;
    if (!root) return;
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .map((entry) => (entry.target as HTMLElement).dataset.photoId ?? "")
          .filter(Boolean);
        if (visible.length > 0) onVisible(visible);
      },
      { root, rootMargin: "300px" }
    );
    root.querySelectorAll("[data-photo-id]").forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, [container, ids, onVisible]);
}
