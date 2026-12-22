import { useEffect, useMemo, useRef, useState } from "react";
import { backend } from "../api/backend";
import {
  MAX_REMOVALS,
  type PhotoRecord,
  type Recipe,
  type RemovableObject,
  type RemovalLayer,
} from "../types/maralens";
import { orientedPhotoDims } from "./geometry";
import { useEvent } from "./hooks";
import {
  combineShapes,
  coveredBy,
  growShape,
  paintShape,
  pixelsOf,
  shapeContains,
  shapeSize,
  withoutPieceAt,
  type RemovalShape,
} from "./removalShapes";

export type RemovalTool = "object" | "brush" | "eraser";

const MAX_STEPS = 60;

/** Objects found in a photo as it looks after some removals (`key`). */
interface Search {
  key: string;
  photoId: string;
  objects: RemovableObject[];
}

interface RemovalDeps {
  /** Photo whose recipe is loaded and can be edited, or null. */
  photo: PhotoRecord | null;
  removals: RemovalLayer[];
  /** Whether the removal panel is open. */
  active: boolean;
  currentRecipe: () => Recipe;
  commitFor: (photoId: string, label: string, update: (r: Recipe) => Recipe) => Promise<boolean>;
  notify: (message: string, tone?: "info" | "warn" | "error") => void;
}

/** What is marked on the photo and what can be done with it, until it is erased. */
export function useRemoval({ photo, removals, active, currentRecipe, commitFor, notify }: RemovalDeps) {
  const photoId = photo?.id ?? null;
  const [tool, setTool] = useState<RemovalTool>("object");
  const [brushRadius, setBrushRadius] = useState(0.02);
  /** Every state of the selection, so that Ctrl+Z goes back one step at a time. */
  const [steps, setSteps] = useState<(RemovalShape | null)[]>([]);
  const [includeShadow, setIncludeShadow] = useState(true);
  const [found, setFound] = useState<Search | null>(null);
  const [searching, setSearching] = useState(false);
  const [selecting, setSelecting] = useState(false);
  const [removing, setRemoving] = useState(false);
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  const selection = steps[steps.length - 1] ?? null;
  const size = useMemo<[number, number]>(
    () => (photo ? shapeSize(...orientedPhotoDims(photo)) : [1, 1]),
    [photo]
  );
  const isCurrent = useEvent((id: string) => id === photoId);

  useEffect(() => {
    setSteps([]);
    setHoveredId(null);
  }, [photoId]);

  /** Reads the selection as it is by then, not as it was when the search began. */
  const addArea = useEvent((area: RemovalShape) => pushStep(combineShapes(selection, area, "add", size)));
  const pushStep = useEvent((next: RemovalShape | null) =>
    setSteps((prev) => (next === null && prev.length === 0 ? prev : [...prev.slice(-MAX_STEPS), next]))
  );

  const erased = useMemo(
    () =>
      removals
        .filter((r) => r.enabled)
        .reduce<RemovalShape | null>(
          (all, r) =>
            combineShapes(all, { width: r.mask_width, height: r.mask_height, rle: r.mask_rle }, "add", size),
          null
        ),
    [removals, size]
  );
  const searchKey =
    photoId && [photoId, ...removals.filter((r) => r.enabled).map((r) => r.id)].join("|");
  // Until the photo is searched again, whatever was just erased leaves the list.
  const objects = useMemo(() => {
    if (!found || found.photoId !== photoId) return [];
    if (found.key === searchKey) return found.objects;
    return found.objects.filter((o) => coveredBy(o.shape, erased) < 0.8);
  }, [found, photoId, searchKey, erased]);
  const selectedIds = useMemo(
    () => new Set(objects.filter((o) => coveredBy(o.shape, selection) > 0.8).map((o) => o.id)),
    [objects, selection]
  );

  const recent = useRef<Search[]>([]);
  const searchTurn = useRef(0);
  /** Lists what can be erased: quickly first, then with finer outlines. */
  const search = useEvent(async () => {
    if (!photoId || !searchKey) return;
    const turn = ++searchTurn.current;
    setSearching(true);
    try {
      for (const detailed of [false, true]) {
        const objects = await backend.detectRemovableObjects(photoId, detailed);
        if (turn !== searchTurn.current) return;
        const result = { key: searchKey, photoId, objects };
        setFound(result);
        if (detailed) recent.current = [result, ...recent.current.slice(0, 7)];
      }
    } catch (err) {
      if (turn !== searchTurn.current) return;
      // Clicking and painting still work without a list.
      setFound({ key: searchKey, photoId, objects: [] });
      notify(`No se pudieron buscar objetos: ${String(err)}`, "warn");
    } finally {
      if (turn === searchTurn.current) setSearching(false);
    }
  });

  // Opening the panel loads the model, so that it is ready when the first object is erased.
  useEffect(() => {
    if (active) void backend.warmUpRemoval().catch(() => {});
  }, [active]);

  // Erasing something can uncover what was behind it: the photo is searched again.
  useEffect(() => {
    if (!active || !searchKey) return;
    const known = recent.current.find((r) => r.key === searchKey);
    if (known) {
      searchTurn.current++;
      setSearching(false);
      setFound(known);
    } else {
      void search();
    }
  }, [active, searchKey, search]);

  const areaOf = (shape: RemovalShape, shadow: RemovalShape | null, withShadow = includeShadow) =>
    shadow && withShadow ? combineShapes(shape, shadow, "add", size)! : shape;

  const toggleObject = useEvent((object: RemovableObject) => {
    if (removing) return;
    const on = selectedIds.has(object.id);
    // Taking an object out takes its shadow too, even if the option was turned off in between.
    const area = areaOf(object.shape, object.shadow, on || includeShadow);
    pushStep(combineShapes(selection, area, on ? "subtract" : "add", size));
  });

  /** The detected object under a point; the smallest one when several overlap. */
  const objectAt = useEvent((u: number, v: number): RemovableObject | null =>
    objects
      .filter((o) => shapeContains(o.shape, u, v))
      .reduce<RemovableObject | null>(
        (best, o) => (best && pixelsOf(best.shape).area <= pixelsOf(o.shape).area ? best : o),
        null
      )
  );

  /** A click selects what is under it, or takes it out of the selection. */
  const click = useEvent((u: number, v: number) => {
    if (removing || selecting) return;
    const object = objectAt(u, v);
    if (object) toggleObject(object);
    else if (selection && shapeContains(selection, u, v)) pushStep(withoutPieceAt(selection, u, v));
    else void pick(u, v, 0, 0);
  });

  /** Object under a click, or inside a box when it has a size. */
  const pick = useEvent(async (x: number, y: number, boxW: number, boxH: number) => {
    if (!photoId || removing || selecting) return;
    setSelecting(true);
    try {
      const found = await backend.selectObjectToRemove(photoId, x, y, boxW, boxH);
      if (!isCurrent(photoId)) return;
      if (found) addArea(areaOf(found.shape, found.shadow));
      else notify("No se reconoció ningún objeto ahí. Prueba a encerrarlo en un recuadro o a pintarlo.", "warn");
    } catch (err) {
      notify(String(err), "error");
    } finally {
      setSelecting(false);
    }
  });

  const paint = useEvent((points: [number, number][]) => {
    if (!removing) pushStep(paintShape(selection, points, brushRadius, tool === "eraser", size));
  });

  const resize = useEvent((radius: number) => {
    if (selection && !removing) pushStep(growShape(selection, radius));
  });

  const clear = useEvent(() => {
    if (!removing) setSteps([]);
  });

  /** Returns false when there was nothing left to undo here. */
  const undoStep = useEvent((): boolean => {
    if (steps.length === 0 || removing) return false;
    setSteps((prev) => prev.slice(0, -1));
    return true;
  });

  const remove = useEvent(async () => {
    if (!photoId || !selection || removing || selecting) return;
    if (currentRecipe().removals.length >= MAX_REMOVALS) {
      notify(`Esta fotografía ya tiene el máximo de ${MAX_REMOVALS} zonas eliminadas.`, "warn");
      return;
    }
    const names = objects.filter((o) => selectedIds.has(o.id)).map((o) => o.label);
    const layer: RemovalLayer = {
      id: `rem_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
      name:
        names.length === 1
          ? names[0]
          : names.length > 1
            ? `${names.length} objetos`
            : `Zona ${currentRecipe().removals.length + 1}`,
      enabled: true,
      mask_width: selection.width,
      mask_height: selection.height,
      mask_rle: selection.rle,
    };
    const add = (r: Recipe): Recipe => ({ ...r, removals: [...r.removals, layer] });
    setRemoving(true);
    try {
      await backend.prepareRemovals(photoId, add(currentRecipe()));
      if ((await commitFor(photoId, `Eliminar: ${layer.name}`, add)) && isCurrent(photoId)) {
        setSteps([]);
        setHoveredId(null);
      }
    } catch (err) {
      notify(`No se pudo eliminar: ${String(err)}`, "error");
    } finally {
      setRemoving(false);
    }
  });

  const toggleLayer = useEvent((layer: RemovalLayer) => {
    if (!photoId) return;
    void commitFor(photoId, layer.enabled ? `Mostrar de nuevo: ${layer.name}` : `Eliminar: ${layer.name}`, (r) => ({
      ...r,
      removals: r.removals.map((l) => (l.id === layer.id ? { ...l, enabled: !layer.enabled } : l)),
    }));
  });

  const restoreLayer = useEvent((layer: RemovalLayer) => {
    if (!photoId) return;
    void commitFor(photoId, `Restaurar: ${layer.name}`, (r) => ({
      ...r,
      removals: r.removals.filter((l) => l.id !== layer.id),
    }));
  });

  return useMemo(
    () => ({
      tool,
      setTool,
      brushRadius,
      setBrushRadius,
      includeShadow,
      setIncludeShadow,
      selection,
      canUndoStep: steps.length > 0,
      objects,
      selectedIds,
      searched: found !== null && found.photoId === photoId,
      searching,
      selecting,
      removing,
      hoveredId,
      setHoveredId,
      search,
      toggleObject,
      objectAt,
      click,
      pick,
      paint,
      resize,
      clear,
      undoStep,
      remove,
      toggleLayer,
      restoreLayer,
    }),
    [
      tool, brushRadius, includeShadow, selection, steps.length, objects, selectedIds, found, photoId,
      searching, selecting, removing, hoveredId, search, toggleObject, objectAt, click, pick, paint,
      resize, clear, undoStep, remove, toggleLayer, restoreLayer,
    ]
  );
}

export type RemovalController = ReturnType<typeof useRemoval>;
