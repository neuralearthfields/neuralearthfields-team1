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
karte(s, 0.6, 1.55, 3.6, 4.95)
text(s, 0.9, 1.8, 3.1, 1.1, "74 %", groesse=60, farbe=DUNKEL, fett=True, schrift=KOPF)
text(s, 0.9, 2.95, 3.1, 0.8, "best coordinate-only network or ensemble", groesse=15, farbe=GRAU, kursiv=True)
text(s, 0.9, 4.0, 3.1, 1.1, "69 %", groesse=44, farbe=MITTEL, fett=True, schrift=KOPF)
text(s, 0.9, 4.9, 3.1, 0.8, "simply copying the nearest training point", groesse=15, farbe=GRAU, kursiv=True)
for i, (kopf, unter) in enumerate([
        ("Depth beats width, a capped loss beats plain cross-entropy",
         "depth 8 wins from 1 k to 3 M weights; letting the loss saturate at \u03c4 = 2\u20133 adds 1\u20132 points"),
        ("Smarter inputs do not help a deep enough network",
         "spherical harmonics only help tiny or shallow nets; pretrained location encoders are too smooth"),
        ("Ensembles add a little, then stop",
         "averaging four different nets gains 0.3 points: the remaining errors are shared by all models"),
        ("A large own validation set is worth it",
         "300 k points on the 1 km grid predicted the leaderboard within 0.1 points")]):
    y = 1.6 + i * 1.22
    kreis(s, 4.6, y, 0.6, MITTEL, str(i + 1))
    text(s, 5.4, y - 0.05, 7.4, 0.45, kopf, groesse=17, farbe=DUNKEL, fett=True, schrift=KOPF)
    text(s, 5.4, y + 0.42, 7.4, 0.7, unter, groesse=14, farbe=GRAU)
fuss(s, 3)
s.notes_slide.notes_text_frame.text = ("Numbers behind it: nearest neighbour 69.0 %, starter baseline 64.0 %, sine 300 k 73.4 % (leaderboard), "
                                       "ReLU 3 M 74.4 % (notebook test), ensemble 73.9 % (leaderboard). Capped loss: tau*(1-exp(-l/tau)).")

# 4 Fehleranalyse
s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "The errors live in mixed landscapes")
for x, zahl, farbe, unter in [
        (0.6, "100 %", DUNKEL, "accuracy wherever all 8 nearest training points agree (30 % of test points)"),
        (4.75, "28 %", AKZENT, "of test points sit in mixed areas; here 5 km labels cannot tell what is at the exact pixel"),
        (8.9, "5 %", MITTEL, "have a class that none of their 8 nearest training points has: unpredictable from labels")]:
    karte(s, x, 1.6, 3.85, 3.2)
    text(s, x + 0.35, 1.85, 3.2, 1.2, zahl, groesse=56, farbe=farbe, fett=True, schrift=KOPF)
    text(s, x + 0.35, 3.1, 3.2, 1.5, unter, groesse=15, farbe=GRAU, kursiv=True)
text(s, 0.6, 5.2, 12.1, 1.3, ["Most confusions are the classic WorldCover ones: grassland \u2194 tree cover, grassland \u2192 cropland, "
                              "shrubland \u2192 grassland. WorldCover itself is only 76.7 % accurate, so part of the 5 km labels is noise "
                              "that no coordinate network can predict."], groesse=16, farbe=TEXT)
fuss(s, 4)
s.notes_slide.notes_text_frame.text = ("Per-point analysis of the best ReLU net on the 2,655 starter-notebook test points: "
                                       "accuracy 0 % / 4 % / 34 % / 83 % / 99.7 % / 100 % for 0, <1/4, 1/4-1/2, 1/2-3/4, >3/4, 8/8 agreeing neighbours.")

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
s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "Memorising 5.5 M points needs about 2 M weights")
for i, (kopf, unter) in enumerate([("Sine activations, w0 = 300", "lets neighbouring 5 km points take different classes"),
                                   ("Depth 8", "width only follows the weight budget"),
                                   ("SOAP, 90 k steps, slow decay", "learning rate \u00d70.93 per 1000 steps instead of \u00d70.9"),
                                   ("Full float32 matmuls", "TF32 on A40s cost us 1.3 % of the points")]):
    y = 1.6 + i * 1.2
    kreis(s, 0.7, y, 0.65, MITTEL, str(i + 1))
    text(s, 1.55, y - 0.05, 4.6, 0.45, kopf, groesse=18, farbe=DUNKEL, fett=True, schrift=KOPF)
    text(s, 1.55, y + 0.4, 4.6, 0.6, unter, groesse=14, farbe=GRAU)
for y, zahl, farbe, unter in [(1.55, "~0.35", DUNKEL, "weights per training point: below ~2 M weights a float SIREN cannot hold all 5.5 M labels"),
                              (4.1, "20 \u2192 0", AKZENT, "errors, only by letting the learning rate decay more slowly: patience beat size")]:
    karte(s, 6.7, y, 6.05, 2.3)
    text(s, 7.0, y + 0.2, 5.5, 1.0, zahl, groesse=48, farbe=farbe, fett=True, schrift=KOPF)
    text(s, 7.0, y + 1.25, 5.5, 0.9, unter, groesse=15, farbe=GRAU, kursiv=True)
fuss(s, 6)
s.notes_slide.notes_text_frame.text = ("Errors: 1.5 M weights 313,187; 2.0 M 60 k steps 2,418; 2.0 M 90 k slow decay 4; 2.25 M 60 k 20; "
                                       "2.25 M 90 k slow decay 0. Since S = MB + E^2, one error costs as much as a whole megabyte: E = 0 first.")

# 7 Kompression
s = prs.slides.add_slide(LEER); hintergrund(s, WEISS); titel(s, "Compression: 8.99 MB to 1.78 MB without one error")
schritte = [("8.99 MB", "float32"), ("4.51 MB", "float16, except the first layer"),
            ("2.61 MB", "int8 layers, repaired step by step"), ("1.78 MB", "smaller base net, int7\u2013int9 + repair")]
for i, (zahl, unter) in enumerate(schritte):
    x = 0.6 + i * 3.15
    karte(s, x, 1.6, 2.75, 2.4, HELL if i < 3 else RGBColor(0xFB, 0xEB, 0xC8))
    text(s, x + 0.25, 1.85, 2.3, 0.9, zahl, groesse=36, farbe=DUNKEL if i < 3 else AKZENT, fett=True, schrift=KOPF)
    text(s, x + 0.25, 2.85, 2.3, 1.0, unter, groesse=14, farbe=GRAU, kursiv=True)
    if i < 3:
        pf = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.8), Inches(2.6), Inches(0.3), Inches(0.4))
        pf.fill.solid(); pf.fill.fore_color.rgb = MITTEL; pf.line.fill.background()
for i, (kopf, unter) in enumerate([
        ("The first layer is fragile", "weights \u00d7 w0 = 300: float16 everywhere gives 192,000 errors, keeping this layer float32 gives 0"),
        ("Quantise weights, not activations", "off-the-shelf dynamic int8 also rounds activations and breaks 2.2 M points"),
        ("Freeze one layer, repair with the rest", "each newly quantised layer is fixed by the float layers that remain, until E = 0")]):
    y = 4.4 + i * 0.8
    kreis(s, 0.7, y + 0.02, 0.5, AKZENT, str(i + 1))
    text(s, 1.4, y - 0.02, 4.6, 0.4, kopf, groesse=16, farbe=DUNKEL, fett=True, schrift=KOPF)
    text(s, 5.9, y, 6.9, 0.6, unter, groesse=14, farbe=GRAU)
fuss(s, 7)
s.notes_slide.notes_text_frame.text = ("Submissions: slow-river 4.51 MB, bright-wren 3.10 MB, calm-ibis 2.61 MB, klein-1 1.81 MB, klein-2 1.78 MB, all E = 0. "
                                       "The int8 codes still carry only 7.3 bit of entropy, so an entropy coder could save ~8 % more.")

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
