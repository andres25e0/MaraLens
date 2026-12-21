import React, { useEffect, useState } from "react";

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
  const [isDragging, setIsDragging] = useState(false);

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

  const commitValue = (raw: number) => {
    const next = clampAndRound(raw);
    onPreviewChange(next);
    onCommitChange(next);
  };

  const handleReset = () => {
    if (disabled) return;
    if (Math.abs(value - defaultValue) < 1e-6) return;
    commitValue(defaultValue);
  };

  const handleNumberKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    // Page 5: While editing numeric fields, arrows modify the value and NEVER switch photo!
    e.stopPropagation();
    if (e.key === "ArrowUp" || e.key === "ArrowRight") {
      e.preventDefault();
      const mult = e.shiftKey ? 10 : 1;
      commitValue(value + step * mult);
    } else if (e.key === "ArrowDown" || e.key === "ArrowLeft") {
      e.preventDefault();
      const mult = e.shiftKey ? 10 : 1;
      commitValue(value - step * mult);
    } else if (e.key === "Enter") {
      e.preventDefault();
      const parsed = Number(text.replace(",", "."));
      if (Number.isFinite(parsed)) {
        commitValue(parsed);
      } else {
        setText(formatDisplay(value, decimals));
      }
      setIsEditingText(false);
      e.currentTarget.blur();
    } else if (e.key === "Escape") {
      e.preventDefault();
      setText(formatDisplay(value, decimals));
      setIsEditingText(false);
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
      const mult = e.shiftKey ? 10 : 1;
      commitValue(value + dir * step * mult);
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
              const parsed = Number(text.replace(",", "."));
              if (Number.isFinite(parsed) && Math.abs(parsed - value) > 1e-6) {
                commitValue(parsed);
              } else {
                setText(formatDisplay(value, decimals));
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
        onPointerDown={() => setIsDragging(true)}
        onChange={(e) => {
          const next = clampAndRound(Number(e.target.value));
          onPreviewChange(next);
          if (!isDragging) {
            onCommitChange(next);
          }
        }}
        onPointerUp={(e) => {
          if (isDragging) {
            setIsDragging(false);
            const next = clampAndRound(Number(e.currentTarget.value));
            onCommitChange(next);
          }
        }}
        onKeyDown={handleRangeKeyDown}
      />
    </div>
  );
};

function formatDisplay(val: number, decimals: number): string {
  const clean = Math.abs(val) < 1e-6 ? 0 : val;
  return clean.toFixed(decimals);
}
