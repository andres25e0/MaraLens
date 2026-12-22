import React, { useMemo, useRef } from "react";
import {
  CheckSquare,
  Copy,
  Download,
  FolderPlus,
  Heart,
  Image as ImageIcon,
  Link2Off,
  Star,
  Trash2,
} from "lucide-react";
import type { PhotoRecord } from "../types/maralens";
import { useVisiblePhotos } from "../utils/hooks";

interface LibraryGridProps {
  photos: PhotoRecord[];
  totalPhotoCount: number;
  selectedIds: string[];
  activePhotoId: string | null;
  thumbUrls: Record<string, string>;
  onSelectPhoto: (photo: PhotoRecord, multi: boolean, range: boolean) => void;
  onOpenInDevelop: (photo: PhotoRecord) => void;
  onSelectAll: () => void;
  onSetStars: (photoId: string, stars: number) => void;
  onToggleFavorite: (photoId: string, fav: boolean) => void;
  onOpenRelink: (photo: PhotoRecord) => void;
  onRequestRemove: (photoIds: string[], trigger: HTMLElement | null) => void;
  onOpenBatchSync: (trigger: HTMLElement | null) => void;
  onOpenExport: (trigger: HTMLElement | null) => void;
  onOpenImport: (trigger: HTMLElement | null) => void;
  onThumbsVisible: (photoIds: string[]) => void;
}

interface PhotoCardProps
  extends Pick<
    LibraryGridProps,
    "onSelectPhoto" | "onOpenInDevelop" | "onSetStars" | "onToggleFavorite" | "onOpenRelink"
  > {
  photo: PhotoRecord;
  thumb: string | undefined;
  isActive: boolean;
  isSelected: boolean;
}

/** Memoized: selecting or rating a photo only re-renders the cards that change. */
const PhotoCard: React.FC<PhotoCardProps> = React.memo(({
  photo,
  thumb,
  isActive,
  isSelected,
  onSelectPhoto,
  onOpenInDevelop,
  onSetStars,
  onToggleFavorite,
  onOpenRelink,
}) => (
  <div
    data-photo-id={photo.id}
    role="gridcell"
    tabIndex={0}
    aria-selected={isSelected}
    className={`ml-photo-card ${isSelected ? "selected" : ""}`}
    style={{
      outline: isActive ? "1px solid var(--accent)" : undefined,
    }}
    onClick={(e) => onSelectPhoto(photo, e.ctrlKey || e.metaKey, e.shiftKey)}
    onDoubleClick={() => onOpenInDevelop(photo)}
    onKeyDown={(e) => {
      // Enter on the stars, heart or relink button belongs to that button.
      if (e.key === "Enter" && e.target === e.currentTarget) {
        e.preventDefault();
        onOpenInDevelop(photo);
      }
    }}
  >
    <div className="ml-photo-thumb-box">
      {thumb ? (
        <img src={thumb} alt={photo.file_name} decoding="async" />
      ) : (
        <span style={{ fontSize: 11, color: "var(--text-muted)" }}>
          {photo.is_missing ? "Sin archivo" : "Generando…"}
        </span>
      )}

      <div className="ml-card-badges">
        <span className="ml-badge">
          {photo.is_raw ? "RAW" : photo.format}
          {photo.is_edited ? " · ±" : ""}
        </span>
        {photo.is_missing && (
          <button
            type="button"
            className="ml-badge ml-badge-missing"
            onClick={(e) => {
              e.stopPropagation();
              onOpenRelink(photo);
            }}
            title="Original movido o unidad desconectada: clic para volver a vincular (RF06)"
          >
            <Link2Off size={10} style={{ verticalAlign: "middle", marginRight: 3 }} />
            Vincular
          </button>
        )}
      </div>
    </div>

    <div className="ml-card-meta">
      <div className="ml-card-name" title={photo.path}>
        {photo.file_name}
      </div>
      <div className="ml-card-actions">
        <div className="ml-stars">
          {[1, 2, 3, 4, 5].map((n) => (
            <button
              key={n}
              type="button"
              className={`ml-star-btn ${photo.stars >= n ? "filled" : ""}`}
              aria-label={`Asignar ${n} estrellas a ${photo.file_name}`}
              onClick={(e) => {
                e.stopPropagation();
                onSetStars(photo.id, photo.stars === n ? 0 : n);
              }}
            >
              <Star size={12} fill={photo.stars >= n ? "currentColor" : "none"} />
            </button>
          ))}
        </div>

        <button
          type="button"
          className="ml-icon-btn"
          style={{ width: 22, height: 22 }}
          aria-label={`Favorita: ${photo.file_name}`}
          aria-pressed={photo.is_favorite}
          onClick={(e) => {
            e.stopPropagation();
            onToggleFavorite(photo.id, !photo.is_favorite);
          }}
        >
          <Heart
            size={13}
            color={photo.is_favorite ? "var(--fav-rose)" : "currentColor"}
            fill={photo.is_favorite ? "var(--fav-rose)" : "none"}
          />
        </button>
      </div>
    </div>
  </div>
));

export const LibraryGrid: React.FC<LibraryGridProps> = React.memo(({
  photos,
  totalPhotoCount,
  selectedIds,
  activePhotoId,
  thumbUrls,
  onSelectPhoto,
  onOpenInDevelop,
  onSelectAll,
  onSetStars,
  onToggleFavorite,
  onOpenRelink,
  onRequestRemove,
  onOpenBatchSync,
  onOpenExport,
  onOpenImport,
  onThumbsVisible,
}) => {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const selected = useMemo(() => new Set(selectedIds), [selectedIds]);
  useVisiblePhotos(scrollRef, photos, onThumbsVisible);

  if (totalPhotoCount === 0) {
    return (
      <div
        style={{
          flex: 1,
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          gap: 14,
          padding: 32,
          textAlign: "center",
        }}
      >
        <div
          style={{
            width: 64,
            height: 64,
            borderRadius: 14,
            background: "var(--bg-panel)",
            border: "1px solid var(--border-strong)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            color: "var(--accent)",
          }}
        >
          <ImageIcon size={30} />
        </div>
        <h1 style={{ margin: 0, fontSize: 20, fontWeight: 600 }}>Bienvenido a MaraLens</h1>
        <p style={{ margin: 0, maxWidth: 460, color: "var(--text-secondary)" }}>
          Editor fotográfico no destructivo 100 % local para Windows. Tus archivos originales nunca se modifican; todos los ajustes se guardan en tu catálogo SQLite.
        </p>
        <div style={{ display: "flex", gap: 10 }}>
          <button
            type="button"
            className="ml-btn ml-btn-primary"
            style={{ height: 34, padding: "0 16px" }}
            onClick={(e) => onOpenImport(e.currentTarget)}
          >
            <FolderPlus size={15} />
            Importar fotografías o carpeta…
          </button>
        </div>
        <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
          También puedes arrastrar archivos o carpetas directamente sobre esta ventana (JPEG, PNG, TIFF 8/16 bits, DNG, NEF, CR2).
        </div>
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", flex: 1, minHeight: 0 }}>
      {/* Grid Action Toolbar */}
      <div className="ml-grid-toolbar">
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span className="tabular" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
            Mostrando <strong style={{ color: "var(--text-primary)" }}>{photos.length}</strong> de{" "}
            {totalPhotoCount} · Seleccionadas: {selectedIds.length}
          </span>
          <button type="button" className="ml-btn ml-btn-sm" onClick={onSelectAll}>
            <CheckSquare size={12} />
            Seleccionar visibles
          </button>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <button
            type="button"
            className="ml-btn ml-btn-sm"
            disabled={selectedIds.length < 2 || !activePhotoId}
            onClick={(e) => onOpenBatchSync(e.currentTarget)}
            title="Copiar grupos seleccionados desde la foto activa a toda la selección (RF33)"
          >
            <Copy size={12} />
            Sincronizar ajustes ({selectedIds.length})
          </button>
          <button
            type="button"
            className="ml-btn ml-btn-sm ml-btn-primary"
            disabled={selectedIds.length === 0}
            onClick={(e) => onOpenExport(e.currentTarget)}
          >
            <Download size={12} />
            Exportar ({selectedIds.length})
          </button>
          <button
            type="button"
            className="ml-btn ml-btn-sm ml-btn-danger"
            disabled={selectedIds.length === 0}
            onClick={(e) => onRequestRemove(selectedIds, e.currentTarget)}
            title="Quitar del catálogo (los archivos originales en disco no se borran, RF07)"
          >
            <Trash2 size={12} />
            Quitar del catálogo
          </button>
        </div>
      </div>

      {/* Contact Sheet Grid */}
      <div ref={scrollRef} className="ml-grid-scroll">
        {photos.length === 0 ? (
          <div style={{ textAlign: "center", color: "var(--text-muted)", marginTop: 48 }}>
            Ninguna fotografía coincide con los filtros activos.
          </div>
        ) : (
          <div className="ml-photo-grid" role="grid" aria-label="Cuadrícula de biblioteca">
            {photos.map((photo) => (
              <PhotoCard
                key={photo.id}
                photo={photo}
                thumb={thumbUrls[photo.id]}
                isActive={photo.id === activePhotoId}
                isSelected={selected.has(photo.id)}
                onSelectPhoto={onSelectPhoto}
                onOpenInDevelop={onOpenInDevelop}
                onSetStars={onSetStars}
                onToggleFavorite={onToggleFavorite}
                onOpenRelink={onOpenRelink}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  );
});
