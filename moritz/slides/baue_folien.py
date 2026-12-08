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
    text(s, 12.0, 7.0, 0.8, 0.35, str(n), groesse=10, farbe=GRAU, ausrichtung=PP_ALIGN.RIGHT)


# 1 Titel
s = prs.slides.add_slide(LEER); hintergrund(s, DUNKEL)
text(s, 0.9, 2.0, 11.5, 1.4, "What can a coordinate remember?", groesse=48, farbe=WEISS, fett=True, schrift=KOPF)
text(s, 0.9, 3.4, 11.5, 0.8, "Memorising and interpolating global land cover with pure coordinate networks",
     groesse=22, farbe=RGBColor(0xC9, 0xDE, 0xCF), schrift=KOERPER)
text(s, 0.9, 5.3, 11.5, 0.5, "Team 1  ·  Moritz Lucas  ·  Daniel Rodrigues Perazzo", groesse=18, farbe=WEISS)
text(s, 0.9, 5.8, 11.5, 0.5, "Neural Earth Fields Benchmark & Hackathon, University of Bonn, 7–8 December 2026",
     groesse=14, farbe=RGBColor(0xC9, 0xDE, 0xCF))
s.notes_slide.notes_text_frame.text = ("One network family (coordinate MLPs) for both awards: a memorising SIREN for the overfitter, "
                                       "smooth MLPs plus an ensemble for the interpolator.")

# 2 Ergebnisse auf einen Blick
s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "Two awards, two very different networks")
for x, kopf, zahl, unter, rest in [
    (0.6, "Most Efficient Overfitter", "1.78 MB", "E = 0 on all 5,504,940 points, pure sine MLP · rank 4",
     ["1.75 M weights, depth 8, w0 = 300", "int7 / int8 / int9 layers, first layer float32", "S = size in MB + E² = 1.78"]),
    (6.9, "Overparameterized Interpolator", "83.1 %", "held-out accuracy, input only (lon, lat) · rank 3",
     ["student of an AlphaEarth teacher (hash-grid experts)", "coordinate-only MLP ensemble: 73.9 %", "1-nearest neighbour: 69.0 %"])]:
    karte(s, x, 1.55, 5.85, 5.1)
    text(s, x + 0.4, 1.8, 5.1, 0.5, kopf, groesse=20, farbe=MITTEL, fett=True, schrift=KOPF)
    text(s, x + 0.4, 2.35, 5.1, 1.2, zahl, groesse=60, farbe=DUNKEL, fett=True, schrift=KOPF)
    text(s, x + 0.4, 3.6, 5.1, 0.5, unter, groesse=15, farbe=GRAU, kursiv=True)
    punkte(s, x + 0.4, 4.3, 5.1, 2.2, rest, groesse=16)
fuss(s, 2)
s.notes_slide.notes_text_frame.text = ("Leaderboard 08:35: overfitter klein-2 1.7833 MB (rank 4), interpolator genau-5 83.08 % (rank 3; T4 86.44 %, T2 85.71 %). Check the final leaderboard after 09:00.")

# 3 Interpolator: Plateau
s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "Coordinates alone plateau at about 74 %")
tabelle(s, 0.6, 1.5, 8.3, [
    ["Model (coordinates only)", "Notebook test", "Own 1 km sample", "Leaderboard"],
    ["1-nearest training point", "69.0 %", "69.1 %", ""],
    ["Starter baseline (Wrap + ReLU MLP)", "64.1 %", "", "64.0 %"],
    ["Sine MLP, 10 k weights", "71.1 %", "69.6 %", ""],
    ["Spherical harmonics + SIREN, 10 k", "70.2 %", "69.4 %", ""],
    ["NeuralFTW encoders (MIND, SatCLIP, …) + MLP", "73.3–74.5 %", "72.8–73.3 %", ""],
    ["Sine MLP, 300 k, capped loss", "74.1 %", "73.4 %", "73.4 %"],
    ["ReLU MLP, 3 M weights", "74.4 %", "73.4 %", ""],
    ["Ensemble of 4 MLPs", "74.6 %", "73.8 %", "73.9 %"]], [3.9, 1.45, 1.6, 1.35], groesse=13, hervor=[8])
karte(s, 9.3, 1.5, 3.45, 4.95)
text(s, 9.6, 1.75, 2.9, 0.4, "What we learned", groesse=18, farbe=MITTEL, fett=True, schrift=KOPF)
punkte(s, 9.6, 2.25, 2.95, 4.1, ["Depth 8 is the sweet spot from 1 k to 3 M weights",
                                  "Capped loss (saturates at τ = 2–3) adds 1–2 points",
                                  "Spherical harmonics help only tiny or shallow nets",
                                  "Pretrained location encoders are too smooth to add anything",
                                  "Our 300 k-point 1 km sample predicted the leaderboard within 0.1 points",
                                  "Breaking the plateau needs AlphaEarth (slide 5)"], groesse=13)
fuss(s, 3)
s.notes_slide.notes_text_frame.text = ("Capped loss: per-point loss tau*(1-exp(-l/tau)), so hopeless salt-and-pepper points stop eating "
                                       "capacity. SH: L = 10 corresponds to ~4000 km wavelength, the 5 km detail must come from the first sine layer.")

# 4 Fehleranalyse
s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "The errors live in mixed landscapes")
tabelle(s, 0.6, 1.5, 7.6, [
    ["Share of the 8 nearest training points with the test point's class", "Test points", "Network", "1-NN"],
    ["none (class absent nearby)", "5.4 %", "0 %", "0 %"],
    ["below 1/4", "6.6 %", "4 %", "16 %"],
    ["1/4 to 1/2", "15.8 %", "34 %", "39 %"],
    ["1/2 to 3/4", "19.5 %", "83 %", "63 %"],
    ["above 3/4", "23.0 %", "99.7 %", "86 %"],
    ["all 8 agree", "29.7 %", "100 %", "100 %"]], [4.3, 1.1, 1.1, 1.1], groesse=14)
karte(s, 8.6, 1.5, 4.15, 2.3)
text(s, 8.9, 1.65, 3.6, 1.0, "100 %", groesse=54, farbe=DUNKEL, fett=True, schrift=KOPF)
text(s, 8.9, 2.75, 3.6, 0.9, "accuracy wherever the neighbourhood is uniform", groesse=15, farbe=GRAU, kursiv=True)
karte(s, 8.6, 4.1, 4.15, 2.35)
text(s, 8.9, 4.25, 3.6, 1.0, "28 %", groesse=54, farbe=AKZENT, fett=True, schrift=KOPF)
text(s, 8.9, 5.35, 3.6, 1.0, "of test points sit in mixed areas, where 5 km labels cannot say what is at the exact pixel",
     groesse=15, farbe=GRAU, kursiv=True)
text(s, 0.6, 4.75, 7.6, 1.6, ["Most confusions are the classic WorldCover ones: grassland ↔ tree cover, grassland → cropland, "
                              "shrubland → grassland. WorldCover itself is 76.7 % accurate (ESA validation, v200)."],
     groesse=15, farbe=TEXT)
fuss(s, 4)
s.notes_slide.notes_text_frame.text = "Analysis of the best ReLU net on the 2,655 starter-notebook test points."

# 5 AlphaEarth
s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "The missing points are 10 m information")
for x, zahl, farbe, unter in [(0.6, "74 %", MITTEL, "best coordinate-only networks"),
                              (3.4, "88 %", AKZENT, "teacher: MLP on AlphaEarth embeddings (80 m), official test set"),
                              (6.2, "83 %", DUNKEL, "student on the leaderboard, input only (lon, lat)")]:
    karte(s, x, 1.6, 2.6, 3.1)
    text(s, x + 0.25, 1.9, 2.2, 1.2, zahl, groesse=54, farbe=farbe, fett=True, schrift=KOPF)
    text(s, x + 0.25, 3.15, 2.2, 1.4, unter, groesse=14, farbe=GRAU, kursiv=True)
punkte(s, 9.2, 1.7, 3.6, 4.9, ["The gap is local information the 5 km labels do not contain",
                                "Teacher labels every 153 m cell over land: 10.8 billion labels",
                                "Student: regional hash-grid experts + small MLP, int8 tables, 3.2 GB",
                                "AlphaEarth only makes training labels (rule 2); the student sees only (lon, lat)"], groesse=14)
text(s, 0.6, 5.1, 8.2, 1.4, ["Implicit encoders (SatCLIP, GeoCLIP, Climplicit, MIND) stay at ~73 %, they are too smooth. "
                             "A 10 m teacher reaches 88.3 %, but full 10 m coverage was out of reach overnight."], groesse=14, farbe=TEXT)
fuss(s, 5)
s.notes_slide.notes_text_frame.text = ("Teacher: 160 m 86.2 %, 80 m 88.1 % on the official test set; 10 m probe on 40 k points 88.3 %. "
                                       "Student genau-5 = ensemble of regional hash-grid experts (int8). Confirm with the organisers that hash grids are fine for the interpolator.")

# 6 Overfitter
s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "Memorising 5.5 M points with 2.25 M weights")
for i, (kopf, unter) in enumerate([("Sine activations, w0 = 300", "lets neighbouring 5 km points take different classes"),
                                   ("Depth 8, width 565", "fixed depth, width set by the weight budget"),
                                   ("SOAP, 90 k steps, slow decay", "learning rate ×0.93 per 1000 steps instead of ×0.9"),
                                   ("Full float32 matmuls", "TF32 on A40s cost us 1.3 % of the points")]):
    y = 1.6 + i * 1.2
    kreis(s, 0.7, y, 0.65, MITTEL, str(i + 1))
    text(s, 1.55, y - 0.05, 4.6, 0.45, kopf, groesse=18, farbe=DUNKEL, fett=True, schrift=KOPF)
    text(s, 1.55, y + 0.4, 4.6, 0.6, unter, groesse=14, farbe=GRAU)
tabelle(s, 6.6, 1.6, 6.15, [
    ["Sine MLP, depth 8", "Errors E"],
    ["1.5 M weights, w0 200", "313,187"],
    ["2.0 M, w0 300, 60 k steps", "2,418"],
    ["2.0 M, w0 300, 90 k, slow decay", "4"],
    ["2.25 M, w0 300, 60 k steps", "20"],
    ["2.25 M, w0 300, 90 k, slow decay", "0"],
    ["1.75 M, then repaired while quantising", "2,400 → 0"]], [4.4, 1.75], groesse=15, hervor=[5, 6])
text(s, 6.6, 4.75, 6.15, 1.6, ["Sharp memorisation threshold around 2–2.5 M weights. Higher w0 lowers it (up to ~300); "
                              "the slower decay was what took E from 20 to 0."], groesse=15, farbe=TEXT)
fuss(s, 6)
s.notes_slide.notes_text_frame.text = "Since S = MB + E^2, a single error costs as much as a whole megabyte: E = 0 first, then compress."

# 7 Kompression
s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "Compression: 8.99 MB to 1.78 MB without one error")
tabelle(s, 0.6, 1.5, 8.0, [
    ["Sine MLP (run A: 2.25 M weights), stored as …", "Size", "Errors E"],
    ["float32", "8.99 MB", "0"],
    ["float16 everywhere", "4.51 MB", "192,166"],
    ["float16, first layer float32  (slow-river)", "4.51 MB", "0"],
    ["dynamic int8 (activations quantised too)", "2.28 MB", "2,237,683"],
    ["per-layer mixed precision, int8 + codebooks  (bright-wren)", "3.10 MB", "0"],
    ["matrix 2 float16, rest int8, repaired layer by layer  (calm-ibis)", "2.61 MB", "0"],
    ["1.75 M base, int8 / int9 in reverse order + repair  (klein-1)", "1.81 MB", "0"],
    ["same, one layer int7  (klein-2)", "1.78 MB", "0"]], [5.2, 1.4, 1.4], groesse=14, hervor=[8])
karte(s, 9.0, 1.5, 3.75, 4.9)
text(s, 9.3, 1.75, 3.2, 0.4, "Why", groesse=18, farbe=MITTEL, fett=True, schrift=KOPF)
punkte(s, 9.3, 2.25, 3.2, 4.0, ["First layer stays float32: its weights are multiplied by 300: rounding them moves points by kilometres",
                                 "Later layers tolerate int8 if the following layers are repaired step by step",
                                 "Quantise weights only, compute in float32"], groesse=14)
text(s, 0.6, 5.6, 8.0, 1.0, ["Entropy of the int8 codes is 7.3 bit per weight, so a real entropy coder could still save ~8 %, "
                              "but it would need a sequential decoder inside the ONNX graph."], groesse=14, farbe=TEXT)
fuss(s, 7)
s.notes_slide.notes_text_frame.text = ("klein-1: each layer is quantised and frozen in reverse order while the earlier float layers "
                                       "repair the new errors (Adam, then full-batch L-BFGS on a squared hinge). Minimum logit margin 0.12.")

# 8 Fazit
s = prs.slides.add_slide(LEER); hintergrund(s, DUNKEL)
text(s, 0.9, 0.7, 11.5, 0.9, "Takeaways", groesse=40, farbe=WEISS, fett=True, schrift=KOPF)
for i, (kopf, unter) in enumerate([
        ("Memorisation is a capacity threshold", "about 0.3–0.4 weights per point with a high-frequency SIREN"),
        ("Coordinate interpolation is capped by information", "~74 % from 5 km labels; uniform areas are already perfect"),
        ("Real gains need local data", "an AlphaEarth teacher distilled into a coordinate-only student: 74 % → 83 %"),
        ("Neural Earth Fields as compression", "the first layer is the fragile part; the rest goes to int7–int9 with repair: 1.78 MB")]):
    y = 1.9 + i * 1.2
    kreis(s, 0.95, y, 0.65, AKZENT, str(i + 1))
    text(s, 1.85, y - 0.05, 10.5, 0.45, kopf, groesse=20, farbe=WEISS, fett=True, schrift=KOPF)
    text(s, 1.85, y + 0.42, 10.5, 0.5, unter, groesse=15, farbe=RGBColor(0xC9, 0xDE, 0xCF))
text(s, 0.9, 6.75, 11.5, 0.4, "Code: github.com/neuralearthfields/neuralearthfields-team1 (folder moritz/)", groesse=12,
     farbe=RGBColor(0xC9, 0xDE, 0xCF))
s.notes_slide.notes_text_frame.text = "Thanks to the organisers and to MARVIN (University of Bonn)."

prs.save("team1_nef.pptx"); print("ok")
