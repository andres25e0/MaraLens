//! What there is in a photo: the classes the networks know and how their answers are put together.
//!
//! Two networks look at every photo. The *detector* (D-FINE, 365 classes) returns boxes around things,
//! first on the whole photo and then zone by zone so that small ones are not missed. The *scene* network
//! (EoMT, panoptic) assigns every pixel to a thing or to a surface: sky, grass, wall... Everything here is
//! plain arithmetic on their outputs, so it can be tested without the models.

/// Classes are only used to name things, to order them and to know what belongs to a person.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Person,
    Animal,
    Vehicle,
    Thing,
    /// Clothing and accessories: part of whoever wears them.
    Worn,
    /// Tables, beds, sofas...: they hold the subject, they are not the subject.
    Furniture,
    Nature,
    Place,
    Sky,
}

impl Kind {
    pub fn category(self) -> &'static str {
        match self {
            Kind::Person => "person",
            Kind::Animal => "animal",
            Kind::Vehicle => "vehicle",
            Kind::Thing | Kind::Worn | Kind::Furniture => "object",
            Kind::Nature => "nature",
            Kind::Place => "architecture",
            Kind::Sky => "sky",
        }
    }
}

type Class = (&'static str, Kind);

/// Side of the square the detector and the scene network look at.
pub(crate) const VIEW_SIDE: usize = 640;
/// The scene network answers with one value per 4 x 4 pixels.
pub(crate) const SCENE_MASK_SIDE: usize = VIEW_SIDE / 4;

/// Confidence from which a detection is shown. Chosen on 200 labelled COCO/LVIS photos: 3 out of 4 are
/// right from here on. Zones see less context, so they need to be surer.
const WHOLE_CONFIDENCE: f32 = 0.40;
const ZONE_CONFIDENCE: f32 = 0.45;
/// The same for the classes that were wrong more often than right at that level.
const DOUBTFUL_CONFIDENCE: f32 = 0.55;
const DOUBTFUL: [usize; 4] = [12, 14, 82, 85];
/// Photos smaller than this are already seen whole with all their detail.
const ZONES_FROM_PX: u32 = 960;
const ZONE_FRACTION: f32 = 0.6;
/// More than this is a crowd or a pattern, not a list anybody goes through.
const MAX_THINGS: usize = 48;

/// Box as x0, y0, x1, y1, from 0 to 1.
pub(crate) type Rect = [f32; 4];

pub(crate) fn area(b: &Rect) -> f32 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}

fn common_area(a: &Rect, b: &Rect) -> f32 {
    area(&[a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])])
}

fn overlap(a: &Rect, b: &Rect) -> f32 {
    let both = common_area(a, b);
    both / (area(a) + area(b) - both).max(1e-9)
}

#[derive(Debug, Clone)]
pub(crate) struct Found {
    pub class: Class,
    pub score: f32,
    pub bbox: Rect,
}

/// Areas of the photo the detector looks at: all of it and, when there is more detail than it can take in
/// at once, also four overlapping zones.
pub(crate) fn views(width: u32, height: u32) -> Vec<Rect> {
    let mut out = vec![[0.0, 0.0, 1.0, 1.0]];
    if width.max(height) >= ZONES_FROM_PX {
        let far = 1.0 - ZONE_FRACTION;
        for (x, y) in [(0.0, 0.0), (far, 0.0), (0.0, far), (far, far)] {
            out.push([x, y, x + ZONE_FRACTION, y + ZONE_FRACTION]);
        }
    }
    out
}

/// Reads the answer of the detector for one view.
pub(crate) fn read_boxes(logits: &[f32], boxes: &[f32], view: &Rect, out: &mut Vec<Found>) {
    const EDGE: f32 = 0.012;
    let whole = area(view) > 0.99;
    let (vw, vh) = (view[2] - view[0], view[3] - view[1]);
    for (scores, b) in logits.chunks_exact(DETECTOR_CLASSES.len()).zip(boxes.chunks_exact(4)) {
        let Some((class, &best)) = scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)) else { continue };
        let score = 1.0 / (1.0 + (-best).exp());
        let needed = if DOUBTFUL.contains(&class) {
            DOUBTFUL_CONFIDENCE
        } else if whole {
            WHOLE_CONFIDENCE
        } else {
            ZONE_CONFIDENCE
        };
        if class == 0 || !(score >= needed) {
            continue;
        }
        let (x0, y0) = (b[0] - b[2] * 0.5, b[1] - b[3] * 0.5);
        let (x1, y1) = (b[0] + b[2] * 0.5, b[1] + b[3] * 0.5);
        // Cut by the edge of the zone: another view sees it whole.
        if (x0 < EDGE && view[0] > 0.0)
            || (y0 < EDGE && view[1] > 0.0)
            || (x1 > 1.0 - EDGE && view[2] < 0.999)
            || (y1 > 1.0 - EDGE && view[3] < 0.999)
        {
            continue;
        }
        let place = |v: f32, from: f32, len: f32| (from + v.clamp(0.0, 1.0) * len).clamp(0.0, 1.0);
        let bbox =
            [place(x0, view[0], vw), place(y0, view[1], vh), place(x1, view[0], vw), place(y1, view[1], vh)];
        if area(&bbox) > 0.0 {
            out.push(Found { class: DETECTOR_CLASSES[class], score, bbox });
        }
    }
}

/// Leaves one box per thing, the surest one.
pub(crate) fn without_repeats(mut found: Vec<Found>) -> Vec<Found> {
    found.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Found> = Vec::new();
    for f in found {
        if kept.iter().all(|k| overlap(&k.bbox, &f.bbox) < 0.6) {
            kept.push(f);
        }
    }
    kept
}

/// Values from 0 to 1 that cover the whole photo.
#[derive(Debug, Clone)]
pub(crate) struct SoftMask {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl SoftMask {
    fn bounds(&self) -> Option<Rect> {
        let (mut x0, mut y0, mut x1, mut y1) = (self.width, self.height, 0, 0);
        for (i, _) in self.data.iter().enumerate().filter(|(_, &v)| v > 0.5) {
            let (x, y) = (i % self.width, i / self.width);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
        }
        let (w, h) = (self.width as f32, self.height as f32);
        (x1 > x0).then(|| [x0 as f32 / w, y0 as f32 / h, x1 as f32 / w, y1 as f32 / h])
    }
}

/// Something found in the photo: a thing that can be told apart or a surface.
#[derive(Debug, Clone)]
pub(crate) struct Instance {
    pub label: &'static str,
    pub kind: Kind,
    pub is_thing: bool,
    pub confidence: f32,
    pub bbox: Rect,
    /// Approximate silhouette, when the scene network saw it.
    pub mask: Option<SoftMask>,
    /// Boxes of what it is wearing.
    pub worn: Vec<Rect>,
}

/// Reads the answer of the scene network. The photo occupies the top left `used_w` x `used_h` values of
/// each mask. Every pixel goes to the region that claims it with most conviction.
pub(crate) fn read_scene(class_logits: &[f32], mask_logits: &[f32], used_w: usize, used_h: usize) -> Vec<Instance> {
    const PLANE: usize = SCENE_MASK_SIDE * SCENE_MASK_SIDE;
    struct Claim {
        class: usize,
        score: f32,
        mask: Vec<f32>,
    }
    let (w, h) = (used_w.min(SCENE_MASK_SIDE), used_h.min(SCENE_MASK_SIDE));
    let mut claims = Vec::new();
    for (scores, mask) in class_logits.chunks_exact(SCENE_CLASSES.len() + 1).zip(mask_logits.chunks_exact(PLANE)) {
        let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let total: f32 = scores.iter().map(|v| (v - top).exp()).sum();
        let named = &scores[..SCENE_CLASSES.len()];
        let Some((class, best)) = named.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)) else { continue };
        let score = (best - top).exp() / total;
        if score < 0.5 {
            continue;
        }
        let mask = mask.chunks_exact(SCENE_MASK_SIDE).take(h).flat_map(|row| &row[..w]);
        claims.push(Claim { class, score, mask: mask.map(|&v| 1.0 / (1.0 + (-v).exp())).collect() });
    }
    let mut strongest = vec![0.0_f32; w * h];
    for c in &claims {
        for (s, &m) in strongest.iter_mut().zip(&c.mask) {
            *s = s.max(m * c.score);
        }
    }

    let mut out: Vec<Instance> = Vec::new();
    for c in claims {
        let claimed = c.mask.iter().filter(|&&m| m > 0.5).count();
        // Where another region wins the value fades instead of being cut, which keeps edges smooth.
        let data: Vec<f32> = c
            .mask
            .iter()
            .zip(&strongest)
            .map(|(&m, &s)| m * (m * c.score / s.max(1e-6)).min(1.0).powi(3))
            .collect();
        let won = c.mask.iter().zip(&strongest).filter(|(&m, &s)| m > 0.5 && m * c.score >= s).count();
        let (label, kind) = SCENE_CLASSES[c.class];
        let is_thing = c.class < SCENE_THINGS;
        // A region that lost most of its pixels repeats another one.
        if won * 10 < claimed * 6 || won * 1000 < w * h * if is_thing { 1 } else { 8 } {
            continue;
        }
        let mask = SoftMask { width: w, height: h, data };
        let same = |i: &&mut Instance| !is_thing && !i.is_thing && i.label == label;
        if let Some(known) = out.iter_mut().find(same) {
            let known_mask = known.mask.as_mut().expect("regions always have one");
            for (a, &b) in known_mask.data.iter_mut().zip(&mask.data) {
                *a = a.max(b);
            }
            known.confidence = known.confidence.max(c.score);
            known.bbox = known_mask.bounds().unwrap_or(known.bbox);
        } else if let Some(bbox) = mask.bounds() {
            out.push(Instance {
                label,
                kind,
                is_thing,
                confidence: c.score,
                bbox,
                mask: Some(mask),
                worn: Vec::new(),
            });
        }
    }
    out
}

/// Puts together what both networks saw, the most important things first.
pub(crate) fn combine(found: Vec<Found>, scene: Vec<Instance>) -> Vec<Instance> {
    let mut things: Vec<Instance> = found
        .into_iter()
        .map(|f| Instance {
            label: f.class.0,
            kind: f.class.1,
            is_thing: true,
            confidence: f.score,
            bbox: f.bbox,
            mask: None,
            worn: Vec::new(),
        })
        .collect();
    let mut surfaces = Vec::new();
    for region in scene {
        if !region.is_thing {
            surfaces.push(region);
            continue;
        }
        let closest = things
            .iter()
            .enumerate()
            .map(|(i, t)| (overlap(&t.bbox, &region.bbox), i))
            .max_by(|a, b| a.0.total_cmp(&b.0));
        match closest {
            Some((shared, i)) if shared > 0.5 => {
                let t = &mut things[i];
                if t.mask.is_some() {
                    continue;
                }
                // It knows fewer names but, when it is certain and the detector is not, it is right.
                if region.confidence >= 0.95 && t.confidence < 0.85 {
                    (t.label, t.kind) = (region.label, region.kind);
                }
                t.confidence = t.confidence.max(region.confidence);
                t.mask = region.mask;
            }
            _ if region.confidence >= 0.8 => things.push(region),
            _ => {}
        }
    }

    // What a person is wearing goes with the person.
    let people: Vec<(usize, Rect)> =
        things.iter().enumerate().filter(|(_, t)| t.kind == Kind::Person).map(|(i, t)| (i, t.bbox)).collect();
    let mut worn = Vec::new();
    for (i, t) in things.iter().enumerate().filter(|(_, t)| t.kind == Kind::Worn) {
        let wearer = people
            .iter()
            .filter(|(_, p)| common_area(p, &t.bbox) > 0.75 * area(&t.bbox) && area(&t.bbox) < 0.35 * area(p))
            .min_by(|a, b| area(&a.1).total_cmp(&area(&b.1)));
        if let Some(&(owner, _)) = wearer {
            worn.push((i, owner));
        }
    }
    for &(i, owner) in &worn {
        let bbox = things[i].bbox;
        things[owner].worn.push(bbox);
    }
    let mut i = 0;
    things.retain(|_| {
        i += 1;
        !worn.iter().any(|w| w.0 == i - 1)
    });

    let weight = |t: &Instance| area(&t.bbox).sqrt() * t.confidence;
    if things.len() > MAX_THINGS {
        things.sort_by(|a, b| weight(b).total_cmp(&weight(a)));
        things.truncate(MAX_THINGS);
    }
    let rank = |t: &Instance| match t.kind {
        Kind::Person => 0,
        Kind::Animal => 1,
        Kind::Vehicle => 2,
        _ => 3,
    };
    things.sort_by(|a, b| rank(a).cmp(&rank(b)).then(weight(b).total_cmp(&weight(a))));
    surfaces.sort_by(|a, b| (b.kind == Kind::Sky).cmp(&(a.kind == Kind::Sky)).then(b.confidence.total_cmp(&a.confidence)));
    things.extend(surfaces);
    things
}

/// The person, animal or vehicle around a point, the smallest if there are several.
pub(crate) fn whole_thing_at(instances: &[Instance], x: f32, y: f32) -> Option<&Instance> {
    instances
        .iter()
        .filter(|i| matches!(i.kind, Kind::Person | Kind::Animal | Kind::Vehicle))
        .filter(|i| i.bbox[0] <= x && x <= i.bbox[2] && i.bbox[1] <= y && y <= i.bbox[3])
        .min_by(|a, b| area(&a.bbox).total_cmp(&area(&b.bbox)))
}

/// The thing a box drawn by hand was meant for. Nobody draws it exactly: it cuts a bit off here and leaves
/// some ground there. But a box that stays inside a thing is for a part of it, like the shirt of a person,
/// unless it is almost as big. Measured with carelessly drawn boxes around 268 labelled objects.
pub(crate) fn meant_by_box<'a>(instances: &'a [Instance], drawn: &Rect) -> Option<&'a Instance> {
    let enough = |i: &Instance| {
        let inside = common_area(&i.bbox, drawn) / area(drawn).max(1e-9);
        0.4 + 0.5 * ((inside - 0.7) / 0.3).clamp(0.0, 1.0)
    };
    instances
        .iter()
        .filter(|i| i.is_thing && overlap(&i.bbox, drawn) > enough(i))
        .max_by(|a, b| overlap(&a.bbox, drawn).total_cmp(&overlap(&b.bbox, drawn)))
}

/// Marks the things whose silhouette turned out to be that of another one the networks were surer of:
/// the same table can be found as a table and as a desk.
pub(crate) fn repeated(things: &[&Instance], silhouettes: &[Vec<f32>]) -> Vec<bool> {
    let mut order: Vec<usize> = (0..things.len()).collect();
    order.sort_by(|&a, &b| things[b].confidence.total_cmp(&things[a].confidence));
    let mut out = vec![false; things.len()];
    for (rank, &i) in order.iter().enumerate() {
        out[i] = order[..rank].iter().any(|&j| {
            if out[j] || overlap(&things[i].bbox, &things[j].bbox) < 0.3 {
                return false;
            }
            let (mut both, mut either) = (0usize, 0usize);
            for (&a, &b) in silhouettes[i].iter().zip(&silhouettes[j]) {
                both += (a > 0.5 && b > 0.5) as usize;
                either += (a > 0.5 || b > 0.5) as usize;
            }
            both * 10 > either * 7
        });
    }
    out
}

/// What the photo is about: the people that stand out, or else the most prominent things.
pub(crate) fn main_subjects(instances: &[Instance]) -> Vec<&Instance> {
    let importance = |i: &Instance| {
        let (cx, cy) = ((i.bbox[0] + i.bbox[2]) * 0.5 - 0.5, (i.bbox[1] + i.bbox[3]) * 0.5 - 0.5);
        let kind = match i.kind {
            Kind::Person | Kind::Animal => 1.5,
            Kind::Vehicle => 1.1,
            Kind::Furniture => 0.25,
            _ => 0.8,
        };
        area(&i.bbox).sqrt() * i.confidence * kind * (1.0 - cx.hypot(cy))
    };
    let things: Vec<&Instance> = instances.iter().filter(|i| i.is_thing).collect();
    let people: Vec<&Instance> = things.iter().copied().filter(|i| i.kind == Kind::Person).collect();
    let pool = if people.is_empty() { &things } else { &people };
    let top = pool.iter().map(|i| importance(i)).fold(0.0, f32::max);
    let mut chosen: Vec<&Instance> = pool.iter().copied().filter(|i| importance(i) >= top * 0.45).collect();
    if !people.is_empty() {
        // The bicycle they ride, the dog in their arms, the guitar they play.
        let held: Vec<&Instance> = things
            .iter()
            .copied()
            .filter(|t| t.kind != Kind::Person && t.kind != Kind::Furniture && t.confidence > 0.6)
            .filter(|t| {
                chosen.iter().any(|p| {
                    common_area(&p.bbox, &t.bbox) > 0.5 * area(&t.bbox)
                        || (t.kind != Kind::Thing && common_area(&p.bbox, &t.bbox) > 0.35 * area(&p.bbox))
                })
            })
            .collect();
        chosen.extend(held);
    }
    chosen
}

/// Square area of the photo, in pixels, looked at up close for the sake of the listed objects.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CloseUp {
    pub x: f32,
    pub y: f32,
    pub side: f32,
    pub members: Vec<usize>,
}

/// Small objects share close-ups with their neighbours: looking at the photo again is the slow part.
pub(crate) fn plan_close_ups(boxes: &[Rect], width: u32, height: u32, limit: usize) -> Vec<CloseUp> {
    let (w, h) = (width as f32, height as f32);
    let (long, short) = (w.max(h), w.min(h));
    let px = |b: &Rect| [b[0] * w, b[1] * h, b[2] * w, b[3] * h];
    let size = |b: &[f32; 4]| (b[2] - b[0]).max(b[3] - b[1]);
    let mut pending: Vec<usize> = (0..boxes.len()).filter(|&i| size(&px(&boxes[i])) <= long * 0.4).collect();
    pending.sort_by(|&a, &b| size(&px(&boxes[b])).total_cmp(&size(&px(&boxes[a]))));
    let mut plan = Vec::new();
    while let Some(&first) = pending.first() {
        if plan.len() == limit {
            break;
        }
        let mut frame = px(&boxes[first]);
        let side = (size(&frame) * 2.0).max(long * 0.25).min(short).floor();
        let mut members = Vec::new();
        pending.retain(|&i| {
            let b = px(&boxes[i]);
            let grown = [frame[0].min(b[0]), frame[1].min(b[1]), frame[2].max(b[2]), frame[3].max(b[3])];
            // Room around every object, and none so small that the close-up is not worth it.
            let fits = i == first || (size(&grown) <= side * 0.85 && size(&b) >= side * 0.06);
            if fits {
                frame = grown;
                members.push(i);
            }
            !fits
        });
        // As close as what ended up inside allows.
        let largest = members.iter().map(|&i| size(&px(&boxes[i]))).fold(0.0, f32::max);
        let side = (size(&frame) * 1.25).max(largest * 2.0).max(long * 0.12).min(side).floor();
        let place = |lo: f32, hi: f32, len: f32| ((lo + hi - side) * 0.5).clamp(0.0, len - side).floor();
        plan.push(CloseUp { x: place(frame[0], frame[2], w), y: place(frame[1], frame[3], h), side, members });
    }
    plan
}

const SCENE_THINGS: usize = 80;

use Kind::*;

/// COCO panoptic, in the order of the scene network: things first, then surfaces.
#[rustfmt::skip]
pub(crate) const SCENE_CLASSES: [Class; 133] = [
    ("Persona", Person), ("Bicicleta", Vehicle), ("Auto", Vehicle), ("Motocicleta", Vehicle), ("Avión", Vehicle),
    ("Autobús", Vehicle), ("Tren", Vehicle), ("Camión", Vehicle), ("Barco", Vehicle), ("Semáforo", Thing),
    ("Hidrante", Thing), ("Señal de alto", Thing), ("Parquímetro", Thing), ("Banca", Thing), ("Ave", Animal),
    ("Gato", Animal), ("Perro", Animal), ("Caballo", Animal), ("Oveja", Animal), ("Vaca", Animal),
    ("Elefante", Animal), ("Oso", Animal), ("Cebra", Animal), ("Jirafa", Animal), ("Mochila", Thing),
    ("Paraguas", Thing), ("Bolso", Thing), ("Corbata", Worn), ("Maleta", Thing), ("Frisbee", Thing),
    ("Esquís", Thing), ("Snowboard", Thing), ("Pelota", Thing), ("Cometa", Thing), ("Bate", Thing),
    ("Guante de béisbol", Worn), ("Patineta", Thing), ("Tabla de surf", Thing), ("Raqueta", Thing), ("Botella", Thing),
    ("Copa", Thing), ("Vaso", Thing), ("Tenedor", Thing), ("Cuchillo", Thing), ("Cuchara", Thing),
    ("Tazón", Thing), ("Plátano", Thing), ("Manzana", Thing), ("Sándwich", Thing), ("Naranja", Thing),
    ("Brócoli", Thing), ("Zanahoria", Thing), ("Hot dog", Thing), ("Pizza", Thing), ("Dona", Thing),
    ("Pastel", Thing), ("Silla", Thing), ("Sofá", Furniture), ("Planta", Nature), ("Cama", Furniture),
    ("Mesa", Furniture), ("Inodoro", Thing), ("Pantalla / TV", Thing), ("Laptop", Thing), ("Ratón", Thing),
    ("Control remoto", Thing), ("Teclado", Thing), ("Teléfono", Thing), ("Microondas", Thing), ("Horno", Thing),
    ("Tostador", Thing), ("Lavabo", Thing), ("Refrigerador", Thing), ("Libro", Thing), ("Reloj", Thing),
    ("Florero", Thing), ("Tijeras", Thing), ("Peluche", Thing), ("Secadora de pelo", Thing), ("Cepillo de dientes", Thing),
    ("Cartel / Pancarta", Thing), ("Manta", Thing), ("Puente", Place), ("Cartón", Thing), ("Mostrador", Thing),
    ("Cortina", Thing), ("Puerta", Place), ("Piso de madera", Place), ("Flores", Nature), ("Fruta", Thing),
    ("Grava", Nature), ("Casa", Place), ("Luz / Lámpara", Thing), ("Espejo", Thing), ("Red", Thing),
    ("Almohada", Thing), ("Plataforma", Place), ("Campo / Cancha", Nature), ("Vía férrea", Place), ("Río", Nature),
    ("Calle / Carretera", Place), ("Techo", Place), ("Arena", Nature), ("Mar / Océano", Nature), ("Estante", Thing),
    ("Nieve", Nature), ("Escaleras", Place), ("Tienda de campaña", Place), ("Toalla", Thing), ("Pared de ladrillo", Place),
    ("Pared de piedra", Place), ("Pared de azulejo", Place), ("Pared de madera", Place), ("Agua", Nature), ("Persiana / Ventana", Place),
    ("Ventana", Place), ("Árboles", Nature), ("Valla / Reja", Place), ("Techo interior", Place), ("Cielo", Sky),
    ("Gabinete / Mueble", Thing), ("Mesa", Thing), ("Piso", Place), ("Acera / Pavimento", Place), ("Montaña", Nature),
    ("Pasto / Césped", Nature), ("Tierra / Suelo", Nature), ("Papel", Thing), ("Comida", Thing), ("Edificio", Place),
    ("Roca / Piedra", Nature), ("Pared", Place), ("Alfombra", Thing),
];

/// Objects365, in the order of the detector. The first one means nothing at all.
#[rustfmt::skip]
pub(crate) const DETECTOR_CLASSES: [Class; 366] = [
    ("", Thing), ("Persona", Person), ("Tenis", Worn), ("Silla", Thing), ("Zapatos", Worn), ("Sombrero", Worn),
    ("Auto", Vehicle), ("Lámpara", Thing), ("Lentes", Worn), ("Botella", Thing), ("Escritorio", Furniture),
    ("Vaso", Thing), ("Farola", Thing), ("Mueble", Furniture), ("Bolso", Thing), ("Pulsera", Worn),
    ("Plato", Thing), ("Cuadro", Thing), ("Casco", Worn), ("Libro", Thing), ("Guantes", Worn),
    ("Caja", Thing), ("Barco", Vehicle), ("Zapatos", Worn), ("Flores", Nature), ("Banca", Thing),
    ("Planta", Nature), ("Tazón", Thing), ("Bandera", Thing), ("Almohada", Thing), ("Botas", Worn),
    ("Florero", Thing), ("Micrófono", Thing), ("Collar", Worn), ("Anillo", Worn), ("Auto", Vehicle),
    ("Copa", Thing), ("Cinturón", Worn), ("Pantalla / TV", Thing), ("Mochila", Thing), ("Paraguas", Thing),
    ("Semáforo", Thing), ("Bocina", Thing), ("Reloj de pulsera", Worn), ("Corbata", Worn), ("Bote de basura", Thing),
    ("Pantuflas", Worn), ("Bicicleta", Vehicle), ("Banco", Thing), ("Cubeta", Thing), ("Camioneta", Vehicle),
    ("Sofá", Furniture), ("Sandalias", Worn), ("Canasta", Thing), ("Tambor", Thing), ("Pluma / Lápiz", Thing),
    ("Autobús", Vehicle), ("Ave", Animal), ("Tacones", Worn), ("Motocicleta", Vehicle), ("Guitarra", Thing),
    ("Alfombra", Furniture), ("Teléfono", Thing), ("Pan", Thing), ("Cámara", Thing), ("Lata", Thing),
    ("Camión", Vehicle), ("Cono de tránsito", Thing), ("Platillos", Thing), ("Salvavidas", Thing), ("Toalla", Thing),
    ("Peluche", Thing), ("Vela", Thing), ("Velero", Vehicle), ("Laptop", Thing), ("Toldo", Thing),
    ("Cama", Furniture), ("Llave de agua", Thing), ("Tienda de campaña", Thing), ("Caballo", Animal), ("Espejo", Thing),
    ("Contacto eléctrico", Thing), ("Lavabo", Thing), ("Manzana", Thing), ("Aire acondicionado", Thing), ("Cuchillo", Thing),
    ("Palo de hockey", Thing), ("Remo", Thing), ("Camioneta", Vehicle), ("Tenedor", Thing), ("Letrero", Thing),
    ("Globo", Thing), ("Trípode", Thing), ("Perro", Animal), ("Cuchara", Thing), ("Reloj", Thing),
    ("Olla", Thing), ("Vaca", Animal), ("Pastel", Thing), ("Mesa", Furniture), ("Oveja", Animal),
    ("Gancho de ropa", Thing), ("Pizarrón", Thing), ("Servilleta", Thing), ("Pez", Animal), ("Naranja", Thing),
    ("Artículo de aseo", Thing), ("Teclado", Thing), ("Tomate", Thing), ("Farolillo", Thing), ("Maquinaria", Vehicle),
    ("Ventilador", Thing), ("Verduras", Thing), ("Plátano", Thing), ("Guante de béisbol", Worn), ("Avión", Vehicle),
    ("Ratón", Thing), ("Tren", Vehicle), ("Calabaza", Thing), ("Balón", Thing), ("Esquís", Thing),
    ("Maleta", Thing), ("Buró", Furniture), ("Tetera", Thing), ("Teléfono", Thing), ("Carrito", Thing),
    ("Audífonos", Worn), ("Auto", Vehicle), ("Señal de alto", Thing), ("Postre", Thing), ("Scooter", Vehicle),
    ("Carriola", Thing), ("Grúa", Vehicle), ("Control remoto", Thing), ("Refrigerador", Thing), ("Horno", Thing),
    ("Limón", Thing), ("Pato", Animal), ("Bate", Thing), ("Cámara de seguridad", Thing), ("Gato", Animal),
    ("Jarra", Thing), ("Brócoli", Thing), ("Piano", Thing), ("Pizza", Thing), ("Elefante", Animal),
    ("Patineta", Thing), ("Tabla de surf", Thing), ("Arma", Thing), ("Patines", Worn), ("Estufa", Thing),
    ("Dona", Thing), ("Moño", Worn), ("Zanahoria", Thing), ("Inodoro", Thing), ("Cometa", Thing),
    ("Fresa", Thing), ("Pelota", Thing), ("Pala", Thing), ("Pimiento", Thing), ("Computadora", Thing),
    ("Papel higiénico", Thing), ("Producto de limpieza", Thing), ("Palillos", Thing), ("Microondas", Thing), ("Paloma", Animal),
    ("Pelota", Thing), ("Tabla de cortar", Thing), ("Mesa", Furniture), ("Mesa", Furniture), ("Tijeras", Thing),
    ("Marcador", Thing), ("Pay", Thing), ("Escalera", Thing), ("Snowboard", Thing), ("Galletas", Thing),
    ("Radiador", Thing), ("Hidrante", Thing), ("Balón", Thing), ("Cebra", Animal), ("Uvas", Thing),
    ("Jirafa", Animal), ("Papa", Thing), ("Salchicha", Thing), ("Triciclo", Vehicle), ("Violín", Thing),
    ("Huevo", Thing), ("Extintor", Thing), ("Dulces", Thing), ("Camión de bomberos", Vehicle), ("Billar", Thing),
    ("Adaptador", Thing), ("Tina", Thing), ("Silla de ruedas", Thing), ("Palo de golf", Thing), ("Portafolio", Thing),
    ("Pepino", Thing), ("Cigarro", Thing), ("Brocha", Thing), ("Pera", Thing), ("Camión", Vehicle),
    ("Hamburguesa", Thing), ("Campana de cocina", Thing), ("Extensión eléctrica", Thing), ("Pinzas", Thing), ("Raqueta", Thing),
    ("Carpeta", Thing), ("Balón", Thing), ("Audífonos", Worn), ("Mascarilla", Worn), ("Hervidor", Thing),
    ("Pelota", Thing), ("Barco", Vehicle), ("Columpio", Thing), ("Cafetera", Thing), ("Resbaladilla", Thing),
    ("Carruaje", Vehicle), ("Cebolla", Thing), ("Ejotes", Thing), ("Proyector", Thing), ("Frisbee", Thing),
    ("Lavadora", Thing), ("Pollo", Animal), ("Impresora", Thing), ("Sandía", Thing), ("Saxofón", Thing),
    ("Pañuelos", Thing), ("Cepillo de dientes", Thing), ("Helado", Thing), ("Globo aerostático", Vehicle), ("Violonchelo", Thing),
    ("Papas fritas", Thing), ("Báscula", Thing), ("Trofeo", Thing), ("Col", Thing), ("Hot dog", Thing),
    ("Licuadora", Thing), ("Durazno", Thing), ("Arroz", Thing), ("Cartera", Thing), ("Balón", Thing),
    ("Venado", Animal), ("Ganso", Animal), ("Cinta", Thing), ("Tableta", Thing), ("Cosméticos", Thing),
    ("Trompeta", Thing), ("Piña", Thing), ("Pelota", Thing), ("Ambulancia", Vehicle), ("Parquímetro", Thing),
    ("Mango", Thing), ("Llave", Thing), ("Valla", Thing), ("Caña de pescar", Thing), ("Medalla", Worn),
    ("Flauta", Thing), ("Cepillo", Thing), ("Pingüino", Animal), ("Megáfono", Thing), ("Maíz", Thing),
    ("Lechuga", Thing), ("Ajo", Thing), ("Cisne", Animal), ("Helicóptero", Vehicle), ("Cebollín", Thing),
    ("Sándwich", Thing), ("Nueces", Thing), ("Letrero", Thing), ("Parrilla eléctrica", Thing), ("Escoba", Thing),
    ("Trombón", Thing), ("Ciruela", Thing), ("Bicitaxi", Vehicle), ("Pez", Animal), ("Kiwi", Thing),
    ("Módem", Thing), ("Naipe", Thing), ("Tostador", Thing), ("Camarón", Thing), ("Sushi", Thing),
    ("Queso", Thing), ("Papel", Thing), ("Cereza", Thing), ("Alicate", Thing), ("Disco", Thing),
    ("Pasta", Thing), ("Martillo", Thing), ("Taco de billar", Thing), ("Aguacate", Thing), ("Melón", Thing),
    ("Frasco", Thing), ("Hongo", Thing), ("Destornillador", Thing), ("Jabón", Thing), ("Grabadora", Thing),
    ("Oso", Animal), ("Berenjena", Thing), ("Borrador", Thing), ("Coco", Thing), ("Cinta métrica", Thing),
    ("Cerdo", Animal), ("Regadera", Thing), ("Globo terráqueo", Thing), ("Papas fritas", Thing), ("Carne", Thing),
    ("Letrero", Thing), ("Engrapadora", Thing), ("Camello", Animal), ("Auto de carreras", Vehicle), ("Granada", Thing),
    ("Lavavajillas", Thing), ("Cangrejo", Animal), ("Patineta eléctrica", Thing), ("Albóndiga", Thing), ("Arrocera", Thing),
    ("Tuba", Thing), ("Calculadora", Thing), ("Papaya", Thing), ("Antílope", Animal), ("Loro", Animal),
    ("Foca", Animal), ("Mariposa", Animal), ("Mancuerna", Thing), ("Burro", Animal), ("León", Animal),
    ("Mingitorio", Thing), ("Delfín", Animal), ("Taladro", Thing), ("Secadora de pelo", Thing), ("Tarta de huevo", Thing),
    ("Medusa", Animal), ("Caminadora", Thing), ("Encendedor", Thing), ("Toronja", Thing), ("Tablero de juego", Thing),
    ("Trapeador", Thing), ("Rábano", Thing), ("Pan al vapor", Thing), ("Diana", Thing), ("Baguette", Thing),
    ("Rollos primavera", Thing), ("Mono", Animal), ("Conejo", Animal), ("Lapicera", Thing), ("Yak", Animal),
    ("Col morada", Thing), ("Binoculares", Thing), ("Espárragos", Thing), ("Barra de pesas", Thing), ("Vieira", Thing),
    ("Fideos", Thing), ("Peine", Thing), ("Empanadilla", Thing), ("Ostión", Thing), ("Raqueta", Thing),
    ("Brocha de maquillaje", Thing), ("Motosierra", Thing), ("Borrador", Thing), ("Langosta", Thing), ("Durián", Thing),
    ("Okra", Thing), ("Labial", Thing), ("Espejo", Thing), ("Piedra de curling", Thing), ("Pelota", Thing),
];

#[cfg(test)]
mod tests {
    use super::*;

    fn found(label: &'static str, kind: Kind, score: f32, bbox: Rect) -> Found {
        Found { class: (label, kind), score, bbox }
    }

    fn region(label: &'static str, kind: Kind, is_thing: bool, confidence: f32, bbox: Rect) -> Instance {
        let mask = SoftMask { width: 1, height: 1, data: vec![1.0] };
        Instance { label, kind, is_thing, confidence, bbox, mask: Some(mask), worn: Vec::new() }
    }

    #[test]
    fn small_photos_are_seen_once_and_big_ones_by_zones() {
        assert_eq!(views(640, 480).len(), 1);
        let zones = views(1600, 1067);
        assert_eq!(zones.len(), 5);
        // No part of the photo is left out, not even in the middle.
        for p in 0..100 {
            let (x, y) = ((p % 10) as f32 / 9.9, (p / 10) as f32 / 9.9);
            assert!(zones[1..].iter().any(|z| x >= z[0] && x <= z[2] + 1e-3 && y >= z[1] && y <= z[3] + 1e-3));
        }
    }

    /// Answer of the detector with one box, given as centre and size.
    fn answer(class: usize, logit: f32, bbox: [f32; 4]) -> (Vec<f32>, Vec<f32>) {
        let mut logits = vec![-9.0; DETECTOR_CLASSES.len()];
        logits[class] = logit;
        (logits, bbox.to_vec())
    }

    #[test]
    fn boxes_of_a_zone_are_placed_in_the_photo() {
        let zone = [0.4, 0.4, 1.0, 1.0];
        let (logits, boxes) = answer(93, 3.0, [0.5, 0.5, 0.2, 0.4]);
        let mut out = Vec::new();
        read_boxes(&logits, &boxes, &zone, &mut out);
        assert_eq!(out[0].class.0, "Perro");
        for (a, b) in out[0].bbox.iter().zip([0.64, 0.58, 0.76, 0.82]) {
            assert!((a - b).abs() < 1e-5);
        }
        // Cut by the inner edge of the zone: the whole photo or another zone will see it complete.
        let (logits, boxes) = answer(93, 3.0, [0.1, 0.5, 0.2, 0.4]);
        read_boxes(&logits, &boxes, &zone, &mut out);
        assert_eq!(out.len(), 1);
        // The same place in the whole photo is its real edge.
        read_boxes(&logits, &boxes, &[0.0, 0.0, 1.0, 1.0], &mut out);
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn unsure_and_broken_answers_are_ignored() {
        let whole = [0.0, 0.0, 1.0, 1.0];
        let mut out = Vec::new();
        for logit in [-1.0, f32::NAN] {
            let (logits, boxes) = answer(3, logit, [0.5, 0.5, 0.2, 0.2]);
            read_boxes(&logits, &boxes, &whole, &mut out);
        }
        // Class 0 is "nothing", however sure it is.
        let (logits, boxes) = answer(0, 5.0, [0.5, 0.5, 0.2, 0.2]);
        read_boxes(&logits, &boxes, &whole, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn each_thing_is_listed_once() {
        let kept = without_repeats(vec![
            found("Auto", Vehicle, 0.6, [0.1, 0.1, 0.5, 0.5]),
            found("Camioneta", Vehicle, 0.9, [0.1, 0.1, 0.5, 0.48]),
            found("Auto", Vehicle, 0.5, [0.5, 0.1, 0.9, 0.5]),
        ]);
        assert_eq!(kept.iter().map(|f| f.score).collect::<Vec<_>>(), [0.9, 0.5]);
    }

    #[test]
    fn what_a_person_wears_is_part_of_the_person() {
        let all = combine(
            vec![
                found("Sombrero", Worn, 0.9, [0.30, 0.10, 0.40, 0.18]),
                found("Persona", Person, 0.9, [0.25, 0.10, 0.45, 0.90]),
                // On the sand, nobody is wearing it.
                found("Sombrero", Worn, 0.9, [0.70, 0.70, 0.90, 0.90]),
                // In front of the person, but too big to be worn.
                found("Casco", Worn, 0.9, [0.26, 0.40, 0.44, 0.80]),
                found("Bicicleta", Vehicle, 0.8, [0.20, 0.50, 0.50, 0.95]),
            ],
            Vec::new(),
        );
        let labels: Vec<_> = all.iter().map(|i| i.label).collect();
        assert_eq!(labels, ["Persona", "Bicicleta", "Casco", "Sombrero"]);
        assert_eq!(all[0].worn, [[0.30, 0.10, 0.40, 0.18]]);
        assert_eq!(all[3].bbox[0], 0.70);
    }

    #[test]
    fn both_networks_complete_each_other() {
        let all = combine(
            vec![
                found("Lata", Thing, 0.7, [0.1, 0.1, 0.2, 0.4]),
                found("Camioneta", Vehicle, 0.9, [0.5, 0.5, 0.8, 0.8]),
            ],
            vec![
                region("Pasto / Césped", Nature, false, 0.99, [0.0, 0.5, 1.0, 1.0]),
                region("Botella", Thing, true, 0.97, [0.1, 0.1, 0.2, 0.4]),
                region("Auto", Vehicle, true, 0.99, [0.5, 0.5, 0.8, 0.8]),
                region("Naranja", Thing, true, 0.9, [0.3, 0.3, 0.35, 0.35]),
                region("Cama", Furniture, true, 0.6, [0.0, 0.0, 1.0, 1.0]),
                region("Cielo", Sky, false, 0.8, [0.0, 0.0, 1.0, 0.5]),
            ],
        );
        let labels: Vec<_> = all.iter().map(|i| i.label).collect();
        // The certain name wins over a doubtful one, not over another certain one; the unsure bed is left out.
        assert_eq!(labels, ["Camioneta", "Botella", "Naranja", "Cielo", "Pasto / Césped"]);
        assert!(all.iter().all(|i| i.mask.is_some()));
    }

    #[test]
    fn a_careless_box_is_for_the_thing_it_almost_surrounds() {
        let hat = region("Sombrero", Thing, true, 0.9, [0.1, 0.4, 0.4, 0.8]);
        let book = region("Libro", Thing, true, 0.9, [0.4, 0.7, 0.8, 1.0]);
        let sand = region("Arena", Nature, false, 0.9, [0.0, 0.0, 1.0, 1.0]);
        let all = [hat, book, sand];
        let meant = |b| meant_by_box(&all, &b).map(|i| i.label);
        assert_eq!(meant([0.05, 0.3, 0.38, 0.7]), Some("Sombrero"));
        assert_eq!(meant([0.38, 0.62, 0.85, 0.98]), Some("Libro"));
        // Only a part of it, several things or a surface: exactly what was drawn.
        assert_eq!(meant([0.12, 0.42, 0.38, 0.65]), None);
        assert_eq!(meant([0.0, 0.0, 1.0, 1.0]), None);
    }

    #[test]
    fn a_click_belongs_to_the_closest_living_thing_or_vehicle() {
        let car = region("Auto", Vehicle, true, 0.9, [0.1, 0.1, 0.9, 0.9]);
        let driver = region("Persona", Person, true, 0.6, [0.4, 0.3, 0.6, 0.5]);
        let bag = region("Bolso", Thing, true, 0.9, [0.45, 0.35, 0.5, 0.4]);
        let all = [car, driver, bag];
        let at = |x, y| whole_thing_at(&all, x, y).map(|i| i.label);
        assert_eq!(at(0.47, 0.37), Some("Persona"));
        assert_eq!(at(0.2, 0.8), Some("Auto"));
        assert_eq!(at(0.95, 0.5), None);
    }

    #[test]
    fn one_silhouette_is_one_thing() {
        let table = region("Mesa", Furniture, true, 0.6, [0.0, 0.2, 1.0, 1.0]);
        let desk = region("Escritorio", Furniture, true, 0.8, [0.0, 0.5, 1.0, 1.0]);
        let cup = region("Vaso", Thing, true, 0.5, [0.0, 0.5, 0.5, 1.0]);
        let shape = |n: usize| (0..100).map(|i| (i < n) as u8 as f32).collect::<Vec<f32>>();
        let marks = repeated(&[&table, &desk, &cup], &[shape(90), shape(80), shape(20)]);
        assert_eq!(marks, [true, false, false]);
    }

    #[test]
    fn a_crowded_photo_keeps_the_things_that_stand_out() {
        let many = (0..90)
            .map(|i| {
                let (x, y) = ((i % 10) as f32 * 0.1, (i / 10) as f32 * 0.1);
                let side = if i == 77 { 0.09 } else { 0.02 };
                found("Libro", Thing, 0.6, [x, y, x + side, y + side])
            })
            .collect();
        let all = combine(many, Vec::new());
        assert_eq!(all.len(), MAX_THINGS);
        assert!(area(&all[0].bbox) > 0.008);
    }

    #[test]
    fn the_subject_is_who_stands_out_and_what_goes_with_them() {
        let mut all = combine(
            vec![
                found("Persona", Person, 0.9, [0.35, 0.20, 0.60, 0.90]),
                found("Persona", Person, 0.8, [0.02, 0.40, 0.05, 0.50]),
                found("Bicicleta", Vehicle, 0.9, [0.30, 0.50, 0.65, 0.95]),
                found("Auto", Vehicle, 0.9, [0.80, 0.40, 0.95, 0.50]),
                found("Mesa", Furniture, 0.9, [0.30, 0.60, 0.70, 0.95]),
            ],
            Vec::new(),
        );
        let labels = |all: &[Instance]| main_subjects(all).iter().map(|i| i.label).collect::<Vec<_>>();
        assert_eq!(labels(&all), ["Persona", "Bicicleta"]);
        all.retain(|i| i.kind != Person);
        assert_eq!(labels(&all), ["Bicicleta"]);
        assert!(main_subjects(&[]).is_empty());
    }

    #[test]
    fn neighbours_share_a_close_up() {
        let boxes = [
            [0.10, 0.10, 0.13, 0.14],
            [0.15, 0.10, 0.18, 0.14],
            [0.80, 0.80, 0.84, 0.85],
            [0.10, 0.10, 0.90, 0.90], // big: already seen in detail
        ];
        let plan = plan_close_ups(&boxes, 1600, 1000, 9);
        let mut members: Vec<_> = plan.iter().map(|c| c.members.clone()).collect();
        members.sort();
        assert_eq!(members, [vec![0, 1], vec![2]]);
        for c in &plan {
            assert!(c.x >= 0.0 && c.y >= 0.0 && c.x + c.side <= 1600.0 && c.y + c.side <= 1000.0);
            for &i in &c.members {
                let b = boxes[i];
                assert!(b[0] * 1600.0 >= c.x && b[2] * 1600.0 <= c.x + c.side);
                assert!(b[1] * 1000.0 >= c.y && b[3] * 1000.0 <= c.y + c.side);
            }
        }
        assert_eq!(plan_close_ups(&boxes, 1600, 1000, 1).len(), 1);
    }

    /// Answer of the scene network: each query with its class, its confidence and the columns it claims.
    fn scene(queries: &[(usize, f32, std::ops::Range<usize>)]) -> (Vec<f32>, Vec<f32>) {
        let (mut classes, mut masks) = (Vec::new(), Vec::new());
        for (class, logit, columns) in queries {
            let mut scores = vec![0.0; SCENE_CLASSES.len() + 1];
            scores[*class] = *logit;
            classes.extend(scores);
            masks.extend((0..SCENE_MASK_SIDE * SCENE_MASK_SIDE).map(|i| {
                if columns.contains(&(i % SCENE_MASK_SIDE)) { 6.0 } else { -6.0 }
            }));
        }
        (classes, masks)
    }

    #[test]
    fn every_pixel_of_the_scene_has_one_owner() {
        let (classes, masks) = scene(&[
            (119, 12.0, 0..60),  // sky
            (15, 12.0, 60..90),  // cat
            (15, 7.0, 61..90),   // the same cat again, less sure
            (119, 9.0, 90..110), // more sky
            (125, 2.0, 0..160),  // unsure
        ]);
        let all = read_scene(&classes, &masks, 120, 80);
        assert_eq!(all.iter().map(|i| i.label).collect::<Vec<_>>(), ["Cielo", "Gato"]);
        let sky = all[0].mask.as_ref().unwrap();
        assert_eq!((sky.width, sky.height), (120, 80));
        assert!(sky.data[10] > 0.9 && sky.data[100] > 0.9 && sky.data[75] < 0.1);
        assert_eq!(all[1].bbox, [0.5, 0.0, 0.75, 1.0]);
    }
}
