import math
"""Folien Team 1, NEF-Hackathon (python-pptx, 16:9)."""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

DUNKEL = RGBColor(0x1F, 0x3B, 0x2D)   # Waldgrün
MITTEL = RGBColor(0x3E, 0x7C, 0x59)
HELL = RGBColor(0xE8, 0xF1, 0xEA)
AKZENT = RGBColor(0xD9, 0x8E, 0x04)   # Ocker
TEXT = RGBColor(0x22, 0x2B, 0x26)
GRAU = RGBColor(0x5F, 0x6B, 0x64)
WEISS = RGBColor(0xFF, 0xFF, 0xFF)
KOPF, KOERPER = "Cambria", "Calibri"

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
LEER = prs.slide_layouts[6]


def hintergrund(s, farbe):
    f = s.background.fill; f.solid(); f.fore_color.rgb = farbe


def text(s, x, y, w, h, inhalt, groesse=16, farbe=TEXT, fett=False, schrift=KOERPER, ausrichtung=PP_ALIGN.LEFT,
         anker=MSO_ANCHOR.TOP, kursiv=False):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    tf.vertical_anchor = anker
    zeilen = inhalt if isinstance(inhalt, list) else [inhalt]
    for i, z in enumerate(zeilen):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = ausrichtung
        r = p.add_run(); r.text = z; f = r.font; f.size = Pt(groesse); f.color.rgb = farbe; f.bold = fett
        f.name = schrift; f.italic = kursiv
        p.space_after = Pt(6)
    return tb


def punkte(s, x, y, w, h, eintraege, groesse=16, farbe=TEXT):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, e in enumerate(eintraege):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = "•  " + e; r.font.size = Pt(groesse); r.font.color.rgb = farbe; r.font.name = KOERPER
        p.space_after = Pt(10)
    return tb


def titel(s, t):
    text(s, 0.6, 0.4, 12.1, 0.9, t, groesse=34, farbe=DUNKEL, fett=True, schrift=KOPF)


def karte(s, x, y, w, h, farbe=HELL):
    k = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    k.adjustments[0] = 0.06; k.fill.solid(); k.fill.fore_color.rgb = farbe; k.line.fill.background(); k.shadow.inherit = False
    return k


def kreis(s, x, y, d, farbe, zeichen):
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.solid(); c.fill.fore_color.rgb = farbe; c.line.fill.background()
    tf = c.text_frame; tf.margin_left = tf.margin_right = 0; p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = zeichen; r.font.size = Pt(18); r.font.bold = True; r.font.color.rgb = WEISS; r.font.name = KOERPER
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE


def tabelle(s, x, y, w, zeilen, spalten_w, groesse=14, hervor=None):
    n, m = len(zeilen), len(zeilen[0])
    t = s.shapes.add_table(n, m, Inches(x), Inches(y), Inches(w), Inches(0.42 * n)).table
    for j, cw in enumerate(spalten_w): t.columns[j].width = Inches(cw)
    for i, z in enumerate(zeilen):
        for j, v in enumerate(z):
            c = t.cell(i, j); c.text = ""; p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
            r = p.add_run(); r.text = str(v); r.font.size = Pt(groesse); r.font.name = KOERPER
            c.margin_top = c.margin_bottom = Inches(0.04)
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = DUNKEL; r.font.color.rgb = WEISS; r.font.bold = True
            elif hervor is not None and i in hervor:
                c.fill.fore_color.rgb = RGBColor(0xFB, 0xEB, 0xC8); r.font.color.rgb = TEXT; r.font.bold = True
            else:
                c.fill.fore_color.rgb = WEISS if i % 2 else HELL; r.font.color.rgb = TEXT
    return t


def fuss(s, n):
    text(s, 0.6, 7.0, 9, 0.35, "Team 1 · Neural Earth Fields Hackathon · Bonn, 8 Dec 2026", groesse=10, farbe=GRAU)



from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from lxml import etree


def pfeil(s, x, y, w=0.28, h=0.36):
    pf = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    pf.fill.solid(); pf.fill.fore_color.rgb = MITTEL; pf.line.fill.background()


def block(s, x, y, w, h, kopf, unter, farbe=HELL, kfarbe=DUNKEL, ugr=12):
    karte(s, x, y, w, h, farbe)
    text(s, x + 0.12, y + 0.12, w - 0.24, 0.6, kopf, groesse=15, farbe=kfarbe, fett=True, schrift=KOPF)
    text(s, x + 0.12, y + 0.72, w - 0.24, h - 0.8, unter, groesse=ugr, farbe=GRAU)


# 1 Titel
s = prs.slides.add_slide(LEER); hintergrund(s, DUNKEL)
text(s, 0.9, 2.0, 11.5, 1.4, "What can a coordinate remember?", groesse=48, farbe=WEISS, fett=True, schrift=KOPF)
text(s, 0.9, 3.4, 11.5, 0.8, "Our two submissions: a 1.78 MB memorising SIREN and a distilled AlphaEarth student",
     groesse=22, farbe=RGBColor(0xC9, 0xDE, 0xCF))
text(s, 0.9, 5.3, 11.5, 0.5, "Team 1  ·  Moritz Lucas  ·  Daniel Rodrigues Perazzo", groesse=18, farbe=WEISS)
text(s, 0.9, 5.8, 11.5, 0.5, "Neural Earth Fields Benchmark & Hackathon, University of Bonn, 7–8 December 2026",
     groesse=14, farbe=RGBColor(0xC9, 0xDE, 0xCF))

# 2 Ergebnisse
s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "Our current submissions")
for x, kopf, name, zahl, unter, rest in [
    (0.6, "Efficiency (overfitter)", "klein-2", "1.78 MB", "E = 0 on all 5,504,940 training points · rank 4",
     ["one single sine MLP (SIREN), 8 layers, 1.75 M weights", "weights stored in 7–9 bit, first layer float32", "S = size in MB + E² = 1.78"]),
    (6.9, "Interpolation", "genau-5", "83.1 %", "held-out accuracy · rank 3",
     ["student network, input only (lon, lat)", "trained on labels of an AlphaEarth teacher", "ensemble of 6 hash-grid experts, 3.2 GB"])]:
    karte(s, x, 1.55, 5.85, 5.1)
    text(s, x + 0.4, 1.8, 5.1, 0.5, kopf + "  ·  " + name, groesse=19, farbe=MITTEL, fett=True, schrift=KOPF)
    text(s, x + 0.4, 2.35, 5.1, 1.2, zahl, groesse=60, farbe=DUNKEL, fett=True, schrift=KOPF)
    text(s, x + 0.4, 3.6, 5.1, 0.5, unter, groesse=15, farbe=GRAU, kursiv=True)
    punkte(s, x + 0.4, 4.3, 5.1, 2.2, rest, groesse=16)
fuss(s, 2)
s.notes_slide.notes_text_frame.text = ("Leaderboard 08:35: overfitter klein-2 1.7833 MB (rank 4), interpolator genau-5 83.08 % "
                                       "(rank 3; T4 86.44 %, T2 85.71 %). Check the final leaderboard after 09:00.")

# 3 Overfitter-Architektur
s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "klein-2: architecture of the memorising network")
bl = [("Input", "(lon, lat) in degrees"), ("Unit vector", "x, y, z on the sphere\nno weights"),
      ("Layer 0", "3 → 498, × w0 = 300, sin\nfloat32"), ("Layers 1–7", "498 → 498, sin\nint8 (1–5), int7 (6), int9 (7)"),
      ("Output", "498 → 11 logits\nfloat16"), ("Class", "argmax over the 11 WorldCover classes")]
for i, (k, u) in enumerate(bl):
    x = 0.6 + i * 2.06
    farbe = RGBColor(0xFB, 0xEB, 0xC8) if i in (2, 3) else HELL
    block(s, x, 1.65, 1.8, 2.15, k, u.split("\n"), farbe=farbe, ugr=13)
    if i < len(bl) - 1: pfeil(s, x + 1.81, 2.55)
for x, zahl, unter in [(0.6, "1,746,995", "weights (8 sine layers of width 498 + output)"),
                       (4.75, "1.78 MB", "ONNX file: weights bit-packed, unpacked inside the graph"),
                       (8.9, "E = 0", "every one of the 5,504,940 training points correct")]:
    karte(s, x, 4.25, 3.85, 2.2)
    text(s, x + 0.3, 4.4, 3.3, 0.9, zahl, groesse=36, farbe=DUNKEL, fett=True, schrift=KOPF)
    text(s, x + 0.3, 5.35, 3.3, 1.0, unter, groesse=14, farbe=GRAU, kursiv=True)
fuss(s, 3)
s.notes_slide.notes_text_frame.text = ("SIREN: every layer computes sin(W h + b); in the first layer the pre-activation is multiplied by w0 = 300, "
                                       "which makes very fast spatial changes possible so that neighbouring 5 km points can get different classes. "
                                       "Integer layers: one scale per output column. Biases float16 except the first-layer bias (float32).")

# 4 Training und Lernraten-Decay
s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "Training: the learning-rate decay made the difference")
cd = CategoryChartData()
schritte = list(range(2000, 90001, 2000)); cd.categories = [f"{t // 1000}k" for t in schritte]
cd.add_series("×0.90 per 1000 steps (first runs)", [3e-3 * 0.90 ** ((t - 2000) / 1000) for t in schritte])
cd.add_series("×0.93 per 1000 steps (klein-2 base)", [3e-3 * 0.93 ** ((t - 2000) / 1000) for t in schritte])
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE, Inches(0.6), Inches(1.5), Inches(7.3), Inches(4.9), cd); ch = gf.chart
ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.BOTTOM; ch.legend.include_in_layout = False
ch.legend.font.size = Pt(12); ch.legend.font.name = KOERPER
ch.has_title = True; ch.chart_title.text_frame.text = "Learning rate of the optimizer (log scale)"
tp = ch.chart_title.text_frame.paragraphs[0]; tp.runs[0].font.size = Pt(14); tp.runs[0].font.name = KOERPER; tp.runs[0].font.bold = False
for i, farbe in enumerate([GRAU, AKZENT]):
    ser = ch.plots[0].series[i]; ser.format.line.color.rgb = farbe; ser.format.line.width = Pt(3); ser.smooth = False
    ser.marker.style = None
    from pptx.enum.chart import XL_MARKER_STYLE
    ser.marker.style = XL_MARKER_STYLE.NONE
va = ch.value_axis; va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xE5, 0xDF)
va.tick_labels.font.size = Pt(11); va.tick_labels.font.name = KOERPER; va.tick_labels.number_format = "0.0E+0"; va.tick_labels.number_format_is_linked = False
sc = va._element.find('{http://schemas.openxmlformats.org/drawingml/2006/chart}scaling')
lb = etree.SubElement(sc, '{http://schemas.openxmlformats.org/drawingml/2006/chart}logBase'); lb.set('val', '10'); sc.remove(lb); sc.insert(0, lb)
ca = ch.category_axis; ca.tick_labels.font.size = Pt(11); ca.tick_labels.font.name = KOERPER; ca.has_major_gridlines = False
karte(s, 8.3, 1.5, 4.45, 4.9)
text(s, 8.6, 1.7, 3.9, 0.4, "Schedule", groesse=17, farbe=MITTEL, fett=True, schrift=KOPF)
punkte(s, 8.6, 2.15, 3.95, 4.2, ["Optimizer SOAP, batch 65,536 points, 90,000 steps",
                                  "Learning rate rises linearly to 3·10⁻³ in 2,000 warm-up steps",
                                  "Then exponential decay: ×0.93 every 1,000 steps (instead of ×0.90)",
                                  "Same 2.25 M network: 20 errors with ×0.90, 0 errors with ×0.93",
                                  "klein-2 base (1.75 M): 2,400 errors, removed during quantisation"], groesse=13)
fuss(s, 4)
s.notes_slide.notes_text_frame.text = ("lr(t) = 3e-3 * 0.93^((t - 2000)/1000) after warm-up. With x0.90 the learning rate is almost zero after "
                                       "about 50k steps, so training stalls just before full memorisation; the slower decay keeps it useful "
                                       "for the whole 90k steps. Full float32 matmuls (no TF32).")

# 5 Kompression klein-2
s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "klein-2: quantise one layer, repair with the rest")
st = [("1  Train", "float32 SIREN, 1.75 M weights\n7.0 MB"), ("2  Quantise", "layer 1 → int8, one scale per output column, freeze"),
      ("3  Repair", "later float layers fix the new errors: Adam, then L-BFGS"), ("4  Repeat", "layers 2–7 the same way (int8, int7, int9)"),
      ("5  Export", "first layer float32, output + biases float16, bits packed\n1.78 MB, E = 0")]
for i, (k, u) in enumerate(st):
    x = 0.6 + i * 2.5
    block(s, x, 1.65, 2.2, 2.35, k, u.split("\n"), farbe=RGBColor(0xFB, 0xEB, 0xC8) if i == 4 else HELL, ugr=13)
    if i < len(st) - 1: pfeil(s, x + 2.21, 2.6)
for i, (kopf, unter) in enumerate([
        ("The first layer is fragile", "its weights are multiplied by w0 = 300: float16 everywhere gives 192,000 errors, keeping this layer float32 gives 0"),
        ("Quantise weights, not activations", "off-the-shelf dynamic int8 also rounds activations and breaks 2.2 M points"),
        ("Repair, then freeze", "the loss is a squared hinge on the logit margin, so only points close to flipping are pushed back")]):
    y = 4.4 + i * 0.8
    kreis(s, 0.7, y + 0.02, 0.5, AKZENT, str(i + 1))
    text(s, 1.4, y - 0.02, 4.4, 0.4, kopf, groesse=16, farbe=DUNKEL, fett=True, schrift=KOPF)
    text(s, 5.7, y, 7.1, 0.7, unter, groesse=14, farbe=GRAU)
fuss(s, 5)
s.notes_slide.notes_text_frame.text = ("Order of quantisation in klein-2: layers 1 to 5 int8, layer 6 int7, layer 7 int9 after a margin polish. "
                                       "Each quantised layer is frozen; the remaining float layers absorb the errors. Minimum logit margin of the final file 0.028.")

# 6 Warum ein Lehrer
s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "Why the interpolator needs a teacher")
for x, zahl, farbe, unter in [(0.6, "74 %", MITTEL, "best network trained on the 5 km labels only"),
                              (4.75, "88 %", AKZENT, "MLP on AlphaEarth embeddings at the point (80 m), official test set"),
                              (8.9, "83 %", DUNKEL, "our student genau-5 on the leaderboard, input only (lon, lat)")]:
    karte(s, x, 1.6, 3.85, 3.0)
    text(s, x + 0.35, 1.85, 3.2, 1.2, zahl, groesse=56, farbe=farbe, fett=True, schrift=KOPF)
    text(s, x + 0.35, 3.1, 3.2, 1.4, unter, groesse=15, farbe=GRAU, kursiv=True)
text(s, 0.6, 5.0, 12.1, 1.4, ["Coordinate networks are already perfect where the neighbourhood is uniform; the remaining errors sit in "
                              "mixed landscapes, where the 5 km labels do not say what is at the exact pixel. AlphaEarth does."],
     groesse=16, farbe=TEXT)
fuss(s, 6)
s.notes_slide.notes_text_frame.text = ("Rule 2 allows AlphaEarth and Tessera. They are used only to create training labels; the submitted model "
                                       "sees only (lon, lat).")

# 7 Interpolator-Pipeline
s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "genau-5: from AlphaEarth to a coordinate-only student")
pl = [("AlphaEarth", "64-d embedding per pixel, 2021, 80 m overview"), ("Teacher", "MLP 64 → 11 classes, trained on 5.4 M training points\n88.1 % test"),
      ("Labels", "teacher class for every 153 m land cell: 10.8 billion labels"), ("Student", "hash-grid experts + small MLP, trained on teacher labels (87.5 %) and true 5 km labels (12.5 %)"),
      ("Ensemble", "6 experts; per point the logits of 2 experts are summed\nint8, 3.22 GB, input (lon, lat)")]
for i, (k, u) in enumerate(pl):
    x = 0.6 + i * 2.5
    block(s, x, 1.65, 2.2, 2.9, k, u.split("\n"), farbe=RGBColor(0xFB, 0xEB, 0xC8) if i == 4 else HELL, ugr=13)
    if i < len(pl) - 1: pfeil(s, x + 2.21, 2.9)
text(s, 0.6, 4.95, 12.1, 1.5, ["AlphaEarth is used only to make training labels (rule 2). The submitted ONNX contains the student alone: "
                               "it maps a coordinate to class probabilities and never sees an embedding."], groesse=16, farbe=TEXT)
fuss(s, 7)
s.notes_slide.notes_text_frame.text = ("Teacher: 160 m overview 86.2 %, 80 m 88.1 % on the official test set; 80 m labels window-averaged onto the "
                                       "153 m raster. Please confirm with the organisers that hash grids are fine for the interpolator.")

# 8 Student-Architektur
s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "genau-5: architecture of one student expert")
bl = [("Input", "(lon, lat)\narea-true x = lon · cos(lat)"), ("15 grid levels", "16 → 262,144 cells per 360°"),
      ("Hash tables", "2 features per level\n2²⁵–2²⁶ rows, int8"), ("Bilinear", "4 corners per level\n→ 30 features"),
      ("MLP", "30 → 128 → 128 → 11\nReLU"), ("Ensemble", "logits of 2 experts summed per point")]
for i, (k, u) in enumerate(bl):
    x = 0.6 + i * 2.06
    block(s, x, 1.65, 1.8, 2.35, k, u.split("\n"), farbe=RGBColor(0xFB, 0xEB, 0xC8) if i in (1, 2) else HELL, ugr=13)
    if i < len(bl) - 1: pfeil(s, x + 1.81, 2.65)
for x, kopf, unter in [(0.6, "Ensemble of 6 experts", "set A: 4 longitude bands, set B: 2 bands (equal land area); each point = expert of A + expert of B"),
                       (4.75, "Training", "batch 524,288 cells, learning rate 10⁻² for the tables and 2·10⁻³ for the MLP"),
                       (8.9, "Size", "almost all of the 3.22 GB are the hash tables; int8 with one scale per level")]:
    karte(s, x, 4.35, 3.85, 2.1)
    text(s, x + 0.3, 4.5, 3.3, 0.45, kopf, groesse=17, farbe=MITTEL, fett=True, schrift=KOPF)
    text(s, x + 0.3, 5.0, 3.3, 1.35, unter, groesse=14, farbe=GRAU)
fuss(s, 8)
s.notes_slide.notes_text_frame.text = ("Multiresolution hash grid in the style of Instant-NGP: coarse levels are dense tables, fine levels are hashed. "
                                       "x4_8: four experts with 2^25 rows; x2_8c: two experts with 2^26 rows.")

# Vorhersagekarten
KLASSEN = [("Tree cover", "006400"), ("Shrubland", "ffbb22"), ("Grassland", "ffff4c"), ("Cropland", "f096ff"), ("Built-up", "fa0000"),
           ("Bare / sparse", "b4b4b4"), ("Snow / ice", "f0f0f0"), ("Water", "0064c8"), ("Herb. wetland", "0096a0"), ("Mangroves", "00cf75"), ("Moss / lichen", "fae6a0")]


def ort(s, x0, y0, w, h, fx, fy, name, gross=True):
    """Markiert einen Ort (fx, fy = Bruchteile von Breite/Höhe des Bildes) mit Punkt und Beschriftung."""
    d = 0.16 if gross else 0.11
    px, py = x0 + fx * w, y0 + fy * h
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(px - d / 2), Inches(py - d / 2), Inches(d), Inches(d))
    c.fill.solid(); c.fill.fore_color.rgb = WEISS; c.line.color.rgb = RGBColor(0x11, 0x11, 0x11); c.line.width = Pt(2 if gross else 1.25)
    bw = 0.5 if gross else 0.62
    lx = px + d / 2 + 0.03 if fx < 0.75 else px - d / 2 - 0.03 - bw
    tb = s.shapes.add_textbox(Inches(lx), Inches(py - 0.16), Inches(bw), Inches(0.3)); tf = tb.text_frame
    tf.margin_left = tf.margin_right = Inches(0.04); tf.margin_top = tf.margin_bottom = 0
    tb.fill.solid(); tb.fill.fore_color.rgb = WEISS
    r = tf.paragraphs[0].add_run(); r.text = name; r.font.size = Pt(12 if gross else 10); r.font.bold = gross
    r.font.name = KOERPER; r.font.color.rgb = RGBColor(0x11, 0x11, 0x11)


ORTE = [(50.7374, 7.0982, "Bonn", True), (50.9375, 6.9603, "Cologne", False), (50.3569, 7.5890, "Koblenz", False)]


def legende(s, x, y, spalten=6, bw=2.0):
    for i, (n, h) in enumerate(KLASSEN):
        xx = x + (i % spalten) * bw; yy = y + (i // spalten) * 0.32
        q = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(xx), Inches(yy + 0.04), Inches(0.2), Inches(0.2))
        q.fill.solid(); q.fill.fore_color.rgb = RGBColor.from_string(h.upper()); q.line.color.rgb = RGBColor(0xAA, 0xAA, 0xAA); q.line.width = Pt(0.5)
        text(s, xx + 0.25, yy - 0.04, bw - 0.3, 0.3, n, groesse=11, farbe=TEXT)


s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "genau-5 predictions: the whole land surface")
s.shapes.add_picture("karten/global_genau-5.png", Inches(0.6), Inches(1.35), width=Inches(12.1))
ort(s, 0.6, 1.35, 12.1, 12.1 / 2.5, (7.0982 + 180) / 360, (84 - 50.7374) / 144, "Bonn")
legende(s, 0.9, 6.25)
fuss(s, 9)
s.notes_slide.notes_text_frame.text = "Predicted class on a 0.2° grid over land, computed with the submitted ONNX file (input only lon, lat)."

s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "Zoom: Cologne, Bonn and Koblenz, about 100 × 80 km")
for i, (bild, kopf, unter) in enumerate([("karten/bonn_labels.png", "5 km training labels", "nearest training point"),
                                         ("karten/bonn_klein-2.png", "klein-2 (overfitter)", "exact at the points, smooth blobs in between"),
                                         ("karten/bonn_genau-5.png", "genau-5 (interpolator)", "Rhine, cities and fields from the AlphaEarth teacher")]):
    x = 0.6 + i * 4.1
    s.shapes.add_picture(bild, Inches(x), Inches(1.45), width=Inches(3.9))
    bh = 3.9 / (1.4 * math.cos(math.radians(50.65)) / 0.7)
    for lat, lon, name, gross in ORTE:
        ort(s, x, 1.45, 3.9, bh, (lon - 6.4) / 1.4, (51.0 - lat) / 0.7, name, gross)
    text(s, x, 4.65, 3.9, 0.4, kopf, groesse=16, farbe=DUNKEL, fett=True, schrift=KOPF)
    text(s, x, 5.05, 3.9, 0.7, unter, groesse=13, farbe=GRAU, kursiv=True)
legende(s, 0.9, 6.0)
fuss(s, 10)
s.notes_slide.notes_text_frame.text = ("Region 6.4–7.8° E, 50.3–51.0° N, predicted on a 0.002° grid (~150–200 m). "
                                       "klein-2 memorises the 5 km points but has no information between them; genau-5 shows the river, "
                                       "Cologne (top), Bonn (centre), Koblenz (bottom right) and the field pattern.")

# Längengrad-Experten
s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "genau-5: why longitude bands")
MX, MY, MW = 0.6, 2.45, 8.9; MH = MW / 2.5
fx = lambda lon: MX + (lon + 180) / 360 * MW
s.shapes.add_picture("karten/global_genau-5.png", Inches(MX), Inches(MY), width=Inches(MW))
for zy, kopf, grenzen, farbe in [(1.45, "Set A: 4 experts, 2²⁵ rows each", [-180, -56.8, 27.6, 92.3, 180], MITTEL),
                                 (1.95, "Set B: 2 experts, 2²⁶ rows each", [-180, 27.6, 180], DUNKEL)]:
    for j, (l0, l1) in enumerate(zip(grenzen[:-1], grenzen[1:])):
        b = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(fx(l0) + 0.02), Inches(zy), Inches(fx(l1) - fx(l0) - 0.04), Inches(0.38))
        b.fill.solid(); b.fill.fore_color.rgb = farbe; b.line.fill.background()
        tf = b.text_frame; tf.margin_left = tf.margin_right = Inches(0.03); p0 = tf.paragraphs[0]; p0.alignment = PP_ALIGN.CENTER
        r = p0.add_run(); r.text = ("A" if farbe == MITTEL else "B") + str(j + 1); r.font.size = Pt(12); r.font.bold = True
        r.font.color.rgb = WEISS; r.font.name = KOERPER; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
for lon, farbe in [(-56.8, MITTEL), (27.6, AKZENT), (92.3, MITTEL)]:
    l = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(fx(lon) - 0.015), Inches(1.45), Inches(0.03), Inches(MY + MH - 1.45))
    l.fill.solid(); l.fill.fore_color.rgb = farbe; l.line.fill.background()
for lon, t in [(-56.8, "56.8° W"), (27.6, "27.6° E"), (92.3, "92.3° E")]:
    text(s, fx(lon) - 0.5, MY + MH + 0.02, 1.0, 0.3, t, groesse=11, farbe=GRAU, ausrichtung=PP_ALIGN.CENTER)
text(s, MX, MY + MH + 0.35, MW, 0.6, ["A: 4 experts with 2\u00b2\u2075 table rows each  \u00b7  B: 2 experts with 2\u00b2\u2076 rows each  \u00b7  "
                                      "lines: band edges (27.6\u00b0 E is shared by both sets)"], groesse=12, farbe=TEXT)
karte(s, 9.85, 1.45, 2.9, 5.0)
punkte(s, 10.05, 1.65, 2.6, 4.7, ["One hash table is too small for 10.8 billion labels: far-apart places collide in the same rows",
                                   "Each expert gets its own tables for one band, so capacity grows with the number of experts",
                                   "Band edges give every expert the same land area",
                                   "Every point is predicted by one expert of A plus one of B; their logits are summed"], groesse=12)
fuss(s, 0)
s.notes_slide.notes_text_frame.text = ("Band edges computed from the land cells weighted by cos(latitude) (baender.py). 0.5° overlap while training. "
                                       "Routing in the ONNX graph is a comparison on longitude. Both sets share the edge at 27.6° E. "
                                       "Experts were trained independently, in parallel on separate GPUs.")

# 11 Fazit
s = prs.slides.add_slide(LEER); hintergrund(s, DUNKEL)
text(s, 0.9, 0.7, 11.5, 0.9, "Takeaways", groesse=40, farbe=WEISS, fett=True, schrift=KOPF)
for i, (kopf, unter) in enumerate([
        ("Memorisation needs about 0.35 weights per point", "and patience: a slow learning-rate decay (×0.93 per 1,000 steps) reached E = 0"),
        ("The first layer is the fragile part", "everything after it goes to 7–9 bit if each step is repaired: 1.78 MB"),
        ("Coordinates alone stop at about 74 %", "the missing information is local; an AlphaEarth teacher lifts the student to 83 %"),
        ("No size penalty means the student can be huge", "3.2 GB of hash tables hold 10.8 billion teacher labels")]):
    y = 1.9 + i * 1.2
    kreis(s, 0.95, y, 0.65, AKZENT, str(i + 1))
    text(s, 1.85, y - 0.05, 10.5, 0.45, kopf, groesse=20, farbe=WEISS, fett=True, schrift=KOPF)
    text(s, 1.85, y + 0.42, 10.5, 0.5, unter, groesse=15, farbe=RGBColor(0xC9, 0xDE, 0xCF))
text(s, 0.9, 6.75, 11.5, 0.4, "Code: github.com/neuralearthfields/neuralearthfields-team1 (folder moritz/)", groesse=12,
     farbe=RGBColor(0xC9, 0xDE, 0xCF))

# Reihenfolge: Titel, Vorhersagekarten (global, Zoom) als Einstieg, Ergebnisse, Overfitter, Interpolator, Längengrade, Fazit
ids = prs.slides._sldIdLst; alle = list(ids)
neu = [0, 8, 9, 1, 2, 3, 4, 5, 6, 7, 10, 11]
for e in alle: ids.remove(e)
for i in neu: ids.append(alle[i])
for n, sl in enumerate(prs.slides, start=1):
    if n not in (1, len(prs.slides)):
        text(sl, 12.0, 7.0, 0.8, 0.35, str(n), groesse=10, farbe=GRAU, ausrichtung=PP_ALIGN.RIGHT)
prs.save("team1_nef.pptx"); print("ok")
