import React, { useEffect, useMemo, useRef } from "react";
import { Heart, Link2Off, Star } from "lucide-react";
import type { PhotoFilter, PhotoRecord } from "../types/maralens";
import { useVisiblePhotos } from "../utils/hooks";

interface FilmstripProps {
  photos: PhotoRecord[];
  totalPhotoCount: number;
  activePhotoId: string | null;
  selectedIds: string[];
  thumbUrls: Record<string, string>;
  filter: PhotoFilter;
  onChangeFilter: (next: PhotoFilter) => void;
  onSelectPhoto: (photo: PhotoRecord, multi: boolean, range: boolean) => void;
  onThumbsVisible: (photoIds: string[]) => void;
}

interface StripItemProps {
  photo: PhotoRecord;
  thumb: string | undefined;
  isActive: boolean;
  isSelected: boolean;
  onSelectPhoto: FilmstripProps["onSelectPhoto"];
}

/** Memoized: selecting or editing a photo only re-renders the items that change. */
const StripItem: React.FC<StripItemProps> = React.memo(({
  photo,
  thumb,
  isActive,
  isSelected,
  onSelectPhoto,
}) => (
  <button
    data-photo-id={photo.id}
    type="button"
    role="option"
    aria-selected={isActive}
    className={`ml-strip-item ${isActive ? "active" : ""} ${
      isSelected ? "in-selection" : ""
    }`}
    onClick={(e) => onSelectPhoto(photo, e.ctrlKey || e.metaKey, e.shiftKey)}
    title={`${photo.file_name} (${photo.stars}★)`}
  >
    <div className="ml-strip-thumb">
      {thumb ? (
        <img src={thumb} alt={photo.file_name} decoding="async" />
      ) : (
        <span style={{ fontSize: 10, color: "var(--text-muted)" }}>
          {photo.is_missing ? "Ausente" : "…"}
        </span>
      )}
    </div>
    <div className="ml-strip-footer">
      <span
        style={{
          overflow: "hidden",
          textOverflow: "ellipsis",
          whiteSpace: "nowrap",
          maxWidth: 56,
        }}
      >
        {photo.file_name}
      </span>
      <span style={{ display: "inline-flex", alignItems: "center", gap: 2 }}>
        {photo.is_missing && <Link2Off size={10} color="var(--danger-red)" />}
        {photo.is_favorite && (
          <Heart size={10} color="var(--fav-rose)" fill="var(--fav-rose)" />
        )}
        {photo.stars > 0 && (
          <span className="tabular" style={{ color: "var(--star-gold)", display: "inline-flex", alignItems: "center" }}>
            {photo.stars}
            <Star size={9} fill="currentColor" />
          </span>
        )}
      </span>
    </div>
  </button>
));

export const Filmstrip: React.FC<FilmstripProps> = React.memo(({
  photos,
  totalPhotoCount,
  activePhotoId,
  selectedIds,
  thumbUrls,
  filter,
  onChangeFilter,
  onSelectPhoto,
  onThumbsVisible,
}) => {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const selected = useMemo(() => new Set(selectedIds), [selectedIds]);
  useVisiblePhotos(trackRef, photos, onThumbsVisible);

  // Keep the active photo in view when it changes with the keyboard or from the grid.
  useEffect(() => {
    if (!activePhotoId) return;
    trackRef.current
      ?.querySelector(`[data-photo-id="${CSS.escape(activePhotoId)}"]`)
      ?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [activePhotoId]);

  return (
    <section className="ml-filmstrip" aria-label="Tira de miniaturas">
      <div className="ml-filmstrip-bar">
        <span className="tabular">
          Tira de miniaturas: <strong style={{ color: "var(--text-primary)" }}>{photos.length}</strong> de{" "}
          {totalPhotoCount} fotografías
          {selectedIds.length > 1 ? ` · ${selectedIds.length} seleccionadas` : ""}
        </span>

        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <button
            type="button"
            className={`ml-btn ml-btn-sm ${filter.favorites_only ? "ml-btn-active" : "ml-btn-ghost"}`}
            style={{ height: 20 }}
            onClick={() => onChangeFilter({ ...filter, favorites_only: !filter.favorites_only })}
          >
            Favoritas
          </button>
          <button
            type="button"
            className={`ml-btn ml-btn-sm ${filter.edited_only ? "ml-btn-active" : "ml-btn-ghost"}`}
            style={{ height: 20 }}
            onClick={() => onChangeFilter({ ...filter, edited_only: !filter.edited_only })}
          >
            Editadas
          </button>
          <button
            type="button"
            className={`ml-btn ml-btn-sm ${filter.missing_only ? "ml-btn-active" : "ml-btn-ghost"}`}
            style={{ height: 20 }}
            onClick={() => onChangeFilter({ ...filter, missing_only: !filter.missing_only })}
          >
            Sin vínculo
          </button>
        </div>
      </div>

      <div ref={trackRef} className="ml-filmstrip-track" role="listbox" aria-label="Fotografías del catálogo">
        {photos.map((photo) => (
          <StripItem
            key={photo.id}
            photo={photo}
            thumb={thumbUrls[photo.id]}
            isActive={photo.id === activePhotoId}
            isSelected={selected.has(photo.id)}
            onSelectPhoto={onSelectPhoto}
          />
        ))}
        {photos.length === 0 && (
          <span style={{ fontSize: 12, color: "var(--text-muted)", paddingLeft: 8 }}>
            Sin miniaturas en el filtro actual.
          </span>
        )}
      </div>
    </section>
  );
});
