import React, { useEffect, useRef, useState } from "react";
import { useDeferred, useEvent } from "../utils/hooks";

interface DevelopSliderProps {
  id: string;
  label: string;
  value: number;
  defaultValue?: number;
  min: number;
  max: number;
  step: number;
  unit?: string;
  decimals?: number;
  trackVariant?:
    | "neutral"
    | "temp"
    | "tint"
    | "white"
    | "red"
    | "orange"
    | "yellow"
    | "green"
    | "aqua"
    | "blue"
    | "purple"
    | "magenta";
  dotColor?: string;
  disabled?: boolean;
  onPreviewChange: (next: number) => void;
  onCommitChange: (next: number) => void;
}

export const DevelopSlider: React.FC<DevelopSliderProps> = ({
  id,
  label,
  value,
  defaultValue = 0,
  min,
  max,
  step,
  unit = "",
  decimals = 0,
  trackVariant = "neutral",
  dotColor,
  disabled = false,
  onPreviewChange,
  onCommitChange,
}) => {
  const [text, setText] = useState<string>(formatDisplay(value, decimals));
  const [isEditingText, setIsEditingText] = useState(false);
  /** Last value previewed but not saved yet. */
  const pendingRef = useRef<number | null>(null);
  const cancelTextRef = useRef(false);
  const draggingRef = useRef(false);

  useEffect(() => {
    if (!isEditingText) {
      setText(formatDisplay(value, decimals));
    }
  }, [value, decimals, isEditingText]);

  const clampAndRound = (raw: number) => {
    const clamped = Math.max(min, Math.min(max, raw));
    const snapped = Math.round(clamped / step) * step;
    return Number(snapped.toFixed(Math.max(decimals, 2)));
  };

  const preview = (raw: number) => {
    const next = clampAndRound(raw);
    pendingRef.current = next;
    onPreviewChange(next);
    return next;
  };

  const commitPending = useEvent(() => {
    if (pendingRef.current === null) return;
    const next = pendingRef.current;
    pendingRef.current = null;
    onCommitChange(next);
  });

  // Holding an arrow key is one history step, not one per repetition.
  const keyboardCommit = useDeferred(commitPending, 400);

  const commitValue = (raw: number) => {
    keyboardCommit.cancel();
    preview(raw);
    commitPending();
  };

  const nudge = (direction: 1 | -1, large: boolean) => {
    const next = preview((pendingRef.current ?? value) + direction * step * (large ? 10 : 1));
    keyboardCommit.schedule();
    return next;
  };

  const startDrag = () => {
    draggingRef.current = true;
    const finish = () => {
      window.removeEventListener("pointerup", finish);
      window.removeEventListener("pointercancel", finish);
      draggingRef.current = false;
      commitPending();
    };
    // On the window: the button can be released, or the gesture cancelled, anywhere.
    window.addEventListener("pointerup", finish);
    window.addEventListener("pointercancel", finish);
  };

  /** Number typed by the user, or null when it is not one. */
  const parseText = (): number | null => {
    const clean = text.trim().replace(",", ".");
    const parsed = Number(clean);
    return clean !== "" && Number.isFinite(parsed) ? parsed : null;
  };

  const handleReset = () => {
    if (disabled) return;
    if (Math.abs(value - defaultValue) < 1e-6) return;
    commitValue(defaultValue);
  };

  const handleNumberKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    // Page 5: While editing numeric fields, arrows modify the value and NEVER switch photo!
    e.stopPropagation();
    if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      setText(formatDisplay(nudge(e.key === "ArrowUp" ? 1 : -1, e.shiftKey), decimals));
    } else if (e.key === "Enter") {
      e.preventDefault();
      e.currentTarget.blur(); // Leaving the field saves it.
    } else if (e.key === "Escape") {
      e.preventDefault();
      cancelTextRef.current = true;
      e.currentTarget.blur();
    } else if ((e.altKey && e.key === "Backspace") || (e.ctrlKey && e.key === "0")) {
      e.preventDefault();
      handleReset();
    }
  };

  const handleRangeKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    // Allow Left/Right/Up/Down on focused slider without switching photos (RF11)
    if (
      e.key === "ArrowLeft" ||
      e.key === "ArrowRight" ||
      e.key === "ArrowUp" ||
      e.key === "ArrowDown"
    ) {
      e.stopPropagation();
      e.preventDefault();
      const dir = e.key === "ArrowRight" || e.key === "ArrowUp" ? 1 : -1;
      nudge(dir, e.shiftKey);
    } else if (e.key === "Delete" || (e.altKey && e.key === "Backspace")) {
      // Page 7: Keyboard reset of ONLY this control
      e.stopPropagation();
      e.preventDefault();
      handleReset();
    }
  };

  const isModified = Math.abs(value - defaultValue) > 1e-5;
  const ariaValueText = `${value > 0 && min < 0 ? "+" : ""}${value.toFixed(decimals)}${unit ? ` ${unit}` : ""}`;
  const trackClass = trackVariant === "neutral" ? "ml-range" : `ml-range track-${trackVariant}`;

  return (
    <div className="ml-slider-row">
      <div className="ml-slider-top">
        <button
          type="button"
          className={`ml-slider-label ${isModified ? "modified" : ""}`}
          onDoubleClick={handleReset}
          onKeyDown={(e) => {
            if (e.key === "Delete" || (e.altKey && e.key === "Backspace")) {
              e.preventDefault();
              handleReset();
            }
          }}
          title="Doble clic o tecla Supr en el control para restablecer solo este ajuste"
          disabled={disabled}
          style={{ display: "inline-flex", alignItems: "center", gap: 6 }}
        >
          {dotColor && (
            <span
              aria-hidden="true"
              style={{
                width: 8,
                height: 8,
                borderRadius: "50%",
                background: dotColor,
                display: "inline-block",
                flexShrink: 0,
              }}
            />
          )}
          {label}
        </button>

        <div style={{ display: "inline-flex", alignItems: "center", gap: 3 }}>
          <input
            id={`${id}-num`}
            type="text"
            inputMode="decimal"
            className="ml-slider-num"
            aria-label={`${label} (valor exacto${unit ? ` en ${unit}` : ""})`}
            value={isEditingText ? text : `${value > 0 && min < 0 ? "+" : ""}${formatDisplay(value, decimals)}`}
            disabled={disabled}
            onFocus={(e) => {
              setIsEditingText(true);
              setText(formatDisplay(value, decimals));
              e.currentTarget.select();
            }}
            onChange={(e) => setText(e.target.value)}
            onBlur={() => {
              const parsed = cancelTextRef.current ? null : parseText();
              cancelTextRef.current = false;
              if (parsed !== null && formatDisplay(parsed, decimals) !== formatDisplay(value, decimals)) {
                commitValue(parsed);
              } else {
                keyboardCommit.flush();
              }
              setIsEditingText(false);
            }}
            onKeyDown={handleNumberKeyDown}
          />
          {unit && (
            <span style={{ fontSize: 11, color: "var(--text-muted)", minWidth: 18 }}>
              {unit}
            </span>
          )}
        </div>
      </div>

      <input
        id={id}
        type="range"
        className={trackClass}
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        aria-label={label}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuenow={value}
        aria-valuetext={ariaValueText}
        onDoubleClick={handleReset}
        onPointerDown={startDrag}
        onChange={(e) => {
          preview(Number(e.target.value));
          if (!draggingRef.current) keyboardCommit.schedule();
        }}
        onBlur={keyboardCommit.flush}
        onKeyDown={handleRangeKeyDown}
      />
    </div>
  );
};

function formatDisplay(val: number, decimals: number): string {
  const clean = Math.abs(val) < 1e-6 ? 0 : val;
  return clean.toFixed(decimals);
}
