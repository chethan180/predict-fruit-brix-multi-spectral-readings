import json
import os
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle, ListFlowable, ListItem)

FIG = sys.argv[1]
PROJFIG = sys.argv[2]
OUT = sys.argv[3]
F = json.load(open(os.path.join(FIG, "facts.json")))

ss = getSampleStyleSheet()
BODY = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=10.5, leading=14.5, spaceAfter=6)
SMALL = ParagraphStyle("s", parent=BODY, fontSize=9, leading=12, textColor=colors.HexColor("#444444"))
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=16, spaceBefore=10,
                    spaceAfter=8, textColor=colors.HexColor("#1f3b5c"))
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, spaceBefore=8,
                    spaceAfter=4, textColor=colors.HexColor("#1f3b5c"))
TITLE = ParagraphStyle("t", parent=H1, fontSize=22, alignment=TA_CENTER, spaceAfter=4)
SUB = ParagraphStyle("st", parent=BODY, alignment=TA_CENTER, textColor=colors.HexColor("#555555"))
TERM = ParagraphStyle("term", parent=BODY, fontSize=10, leading=13.5, spaceAfter=0)
CAP = ParagraphStyle("cap", parent=SMALL, alignment=TA_CENTER, spaceAfter=10)

W = A4[0] - 4 * cm
story = []


def h1(x): story.append(Paragraph(x, H1))
def h2(x): story.append(Paragraph(x, H2))
def p(x): story.append(Paragraph(x, BODY))


def bullets(items):
    story.append(ListFlowable([ListItem(Paragraph(i, BODY), leftIndent=12) for i in items],
                              bulletType="bullet", start="-", leftIndent=14))


def term(name, text):
    t = Table([[Paragraph("<b>Term: %s</b><br/>%s" % (name, text), TERM)]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef4fa")),
                           ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#9bb8d3")),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(t)
    story.append(Spacer(1, 6))


def keybox(text):
    t = Table([[Paragraph(text, TERM)]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff4e0")),
                           ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#e0a040")),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(t)
    story.append(Spacer(1, 8))


def img(path, caption, width=1.0):
    from reportlab.lib.utils import ImageReader
    ir = ImageReader(path)
    iw, ih = ir.getSize()
    w = W * width
    story.append(KeepTogether([Image(path, width=w, height=w * ih / iw), Paragraph(caption, CAP)]))


def table(rows, widths=None, header=True):
    data = [[Paragraph(str(c), TERM) for c in r] for r in rows]
    t = Table(data, colWidths=widths, hAlign="CENTER")
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde6ef")))
    t.setStyle(TableStyle(st))
    story.append(t)
    story.append(Spacer(1, 8))


fig = lambda n: os.path.join(FIG, n)
pr = F["perm"]
nf = F["noise"]
lc = F["lc"]

# ------------------------------------------------------------------ title
story.append(Spacer(1, 30))
story.append(Paragraph("Predicting Fruit Sweetness from Light", TITLE))
story.append(Paragraph("The whole project explained from scratch: the problem, the data, what I did, "
                       "what came out, and whether it is the best we can do", SUB))
story.append(Spacer(1, 16))
p("<b>How to read this.</b> Every new word is explained in a blue <b>Term</b> box the first time it shows "
  "up. Orange boxes are the main take-aways. The pictures are made from the real project data. Nothing "
  "here assumes you already know spectroscopy or machine learning.")
keybox("<b>The story in 5 lines.</b><br/>"
       "1. We want to know how sweet a fruit is without cutting it, from a cheap light sensor.<br/>"
       "2. The data has 442 scans of guava and mango sides, each with its measured sweetness.<br/>"
       "3. While checking the data I found real problems (duplicate fruit IDs, scans that are not fruit, a "
       "badly set sensor session, old calibration).<br/>"
       "4. With a fair test, the light readings predict sweetness <b>almost no better than just guessing the "
       "average for the variety</b>.<br/>"
       "5. The models are close to the best this data allows. The limit is the information in the sensor "
       "readings, not the choice of model.")

# ------------------------------------------------------------------ 1
h1("1. The problem")
p("A farmer or a shop wants to know if a fruit is sweet. Today the normal way is to cut the fruit, squeeze "
  "a drop of juice and measure it. That destroys the fruit. The idea of this project is: shine light on "
  "the fruit, measure the light that comes back, and use a model to <b>predict</b> the sweetness from that "
  "light. If it works, you can check every fruit without damaging it.")
p("So the task is a <b>regression</b> problem: the input is a list of 18 light numbers, and the output is "
  "one number, the sweetness.")
term("Regression", "Predicting a number (like 12.4) instead of a category (like 'sweet / not sweet'). "
     "Predicting a category is called classification.")

# ------------------------------------------------------------------ 2
h1("2. The basic ideas")
h2("2.1 Brix: how sweetness is measured")
term("°Brix", "The percent of sugar (and other dissolved solids) in the juice, by weight. 12 °Brix means "
     "about 12 g of dissolved solids in 100 g of juice. It is measured with a <b>refractometer</b>: a small "
     "tool that checks how much a drop of juice bends light. More sugar bends light more.")
p("In this data, Brix goes from about 5.5 (a very unripe guava) to 30 (a very sweet Neelam mango). This "
  "Brix value is the <b>target</b>: the number we want to predict.")
term("Target (label)", "The true answer we want the model to learn and predict. Here: the Brix value in "
     "each file.")

h2("2.2 Light, colour and wavelength")
p("Light is a wave. The distance between two peaks of the wave is the <b>wavelength</b>. Different "
  "wavelengths are different colours: violet is short, red is long. Past red, from about 700 nm, there is "
  "light our eyes cannot see, called <b>near-infrared (NIR)</b>.")
term("nm (nanometre)", "One billionth of a metre. Visible light is about 400 to 700 nm.")
term("Spectrum", "A list of how much light there is at each wavelength. Our sensor gives a spectrum with "
     "18 numbers, one per wavelength band.")
p("<b>How to read a spectrum plot</b> (Figure 1, and every spectrum plot after it):")
bullets(["<b>x-axis = wavelength (nm)</b>, which is the <b>colour</b> of the light. Left is violet/blue, "
         "the middle is green/yellow, then red, and right of 700 nm is NIR, which has no colour we can see. "
         "The background of Figure 1 shows these colours.",
         "<b>y-axis = intensity</b>: how much light of that colour came back to the sensor (counts). Higher "
         "means more light came back.",
         "Each dot is <b>one channel</b> of the sensor, so one spectrum is just 18 dots joined by a line. The "
         "letter under each dot is the column name in the CSV."])
term("Log scale", "On the y-axis each step (100, 1000, 10000) is 10 times the one before. We use it because "
     "the counts go from about 100 to about 10000, and on a normal axis the small values would look flat.")
img(fig("f01_channels.png"), "Figure 1. A real spectrum: one side of a Neelam mango (dots) and the white "
    "tile (dashed). The fruit returns little blue and green light (it absorbs it), and almost as much NIR "
    "light as the white tile. Note the letters are not in alphabetical order of wavelength: H (585 nm) is "
    "followed by R (610 nm), then I, S, J, T, U, V, W, K, L.")

h2("2.3 How the sensor works")
p("The sensor has a small lamp and 18 light detectors, each behind a colour filter that lets only a narrow "
  "band of wavelengths through. It is pressed against the fruit. The lamp lights the skin, light goes a few "
  "millimetres into the flesh, part of it is absorbed, the rest scatters and comes back out. Each detector "
  "counts how much light of its colour came back. These are the <b>intensity counts</b> in columns A to L.")
p("The device takes about <b>30 quick readings</b> each time it is pressed on the fruit. So one file is "
  "about 30 rows of 18 numbers.")

h2("2.4 Why light could tell us about sugar")
p("The colour of a fruit is the light it does <b>not</b> absorb. Some molecules in the skin and flesh "
  "'eat' certain colours of light. The light they eat does not come back, so the spectrum has a <b>dip</b> "
  "there. The colours nobody eats bounce back, so the spectrum is <b>high</b> there. When a fruit ripens, "
  "the molecules change, so the dips and peaks change. That is the whole idea of the project.")
term("Absorb / reflect", "Absorb = the light is taken in by a molecule and turned into heat; it does not "
     "come back to the sensor (a dip in the spectrum). Reflect = the light bounces back out of the fruit (a "
     "peak in the spectrum).")
term("Pigment", "A molecule that gives colour because it absorbs some visible colours. The three that "
     "matter here: <b>chlorophyll</b> (green; absorbs blue and red, about 430-460 nm and 660-680 nm), "
     "<b>carotenoids</b> (yellow/orange, like in mango flesh and ripe guava skin; absorb blue-green, about "
     "400-510 nm) and <b>lycopene</b> (pink/red, in red-flesh guava; absorbs green, about 450-560 nm).")
p("<b>What happens when a fruit ripens:</b>")
bullets(["<b>Chlorophyll goes down.</b> The skin turns from green to yellow. So the dip at 680 nm (channel "
         "S) gets smaller and the green peak at 535-560 nm (F, G) stops standing out.",
         "<b>Carotenoids (and lycopene in red guava) go up.</b> They absorb blue-green, so 410-510 nm (A-E) "
         "stays low, and yellow-orange-red light (585-645 nm, H, R, I) comes back more.",
         "<b>Starch turns into sugar.</b> This is why Brix goes up. Sugar has no colour, so it does not "
         "change the visible part. Sugar and water molecules absorb a little NIR light around 900-1000 nm "
         "(channels K and L), because their chemical bonds vibrate at those frequencies. This dip is "
         "<b>very weak</b>, much weaker than the pigment dips.",
         "<b>Between 705 and 860 nm</b> (J to W) no pigment absorbs, so most light comes back in both "
         "unripe and ripe fruit. Here the amount depends mostly on how the light scatters inside the flesh "
         "(firm or soft), not on its colour."])
img(fig("f16_ripe_theory.png"), "Figure 1b. The textbook picture of unripe vs very ripe fruit. These are "
    "drawn shapes to explain the idea, not measured data. Reflectance is the share of light that comes back "
    "(fruit divided by white tile).")
p("<b>Four examples.</b> The Brix values are from our own data (the least sweet and the sweetest fruits). "
  "Chlorophyll and the other pigments are not measured in this data, so they are given as high / low from "
  "how fruit normally ripens.")
table([["Example", "Sugar (Brix)", "Chlorophyll", "Other pigments", "Absorbed: dips", "Reflected: peaks"],
       ["<b>1. Unripe guava</b> (hard, green skin)", "about 6-8 (6-8 g sugar per 100 g juice)", "high",
        "low", "blue A-D (410-485) and red S (680): chlorophyll", "green F-G (535-560), and NIR J-W"],
       ["<b>2. Very ripe, sweet guava</b> (soft, yellow skin)", "about 14-17", "low",
        "carotenoids in the skin; lycopene if red flesh", "blue-green A-E (410-510); only a small dip at S; "
        "a bit more at K-L (sugar, water)", "yellow-red H, R, I (585-645), and NIR"],
       ["<b>3. Unripe mango</b> (green skin)", "about 11-13 (least sweet Totapuri)", "high", "low",
        "blue A-D and red S (680)", "green F-G and NIR"],
       ["<b>4. Very ripe, sweet mango</b> (yellow-orange)", "about 28-30 (sweetest Neelam)", "low",
        "lots of carotenoids (orange flesh); a red blush absorbs green too", "blue-green A-E strongly; small "
        "dip at S; a bit more at K-L", "orange-red H, R, I and NIR"]],
      widths=[3.0 * cm, 2.4 * cm, 2.2 * cm, 2.9 * cm, 3.3 * cm, 2.9 * cm])
p("So in theory a sweet fruit should show: a <b>smaller dip at 680 nm</b> (less chlorophyll), <b>more "
  "light back at 585-645 nm</b> (yellow/orange), and a <b>slightly deeper dip at 900-940 nm</b> (more sugar). "
  "A model could read these three things and estimate the Brix.")
p("<b>What our real data shows.</b> Figure 1c takes the 10 least sweet and the 10 sweetest sides of one "
  "variety (same variety and same device, so only sweetness differs) and plots their average reflectance.")
img(fig("f17_ripe_real.png"), "Figure 1c. Real data. Lines are averages of 10 fruit sides, the shaded band "
    "shows how much single fruits spread around that average.")
bullets(["<b>The 680 nm dip (S) is a bit smaller in the sweet fruits</b> (guava 0.49 vs 0.46, Totapuri 0.55 "
         "vs 0.47), and Totapuri reflects a bit more orange at 610 nm. This is the chlorophyll effect, in the "
         "direction the theory says, but small.",
         "<b>The sugar dip at 900-940 nm is not visible.</b> The sweet fruits even reflect a bit <i>more</i> "
         "NIR. In NIR the flesh structure and how the sensor was pressed matter more than the weak sugar "
         "absorption.",
         "<b>The shaded bands overlap almost everywhere.</b> One fruit differs from the next much more than "
         "the average sweet fruit differs from the average not-sweet fruit. This is the main reason the "
         "models in Section 10 find so little to work with.",
         "The guava NIR values go above 1.0 (more light than the white tile). That is the calibration problem "
         "of Section 5.5, not a real effect. The zig-zag shape (for example low at 560, high at 610) is the "
         "same in all fruits; it comes from the sensor channels and the white tile, not from the fruit."])

# ------------------------------------------------------------------ 3
h1("3. What the data looks like")
h2("3.1 Files and counts")
p("The data has three folders: <b>Guava</b>, <b>Mango</b> and <b>reference</b>. Each file in Guava and "
  "Mango is one <b>subsample</b>.")
term("Subsample", "One measured side of one fruit. A fruit is usually measured on 2 sides (sometimes 3), "
     "so it has 2-3 files. Each side has its own Brix value.")
table([["Fruit", "Variety", "Fruit IDs", "Files"],
       ["Guava", "Red guava", "67", "136"], ["Guava", "White guava (incl. 3 fruits labelled 'White')", "88", "177"],
       ["Guava", "Thai guava", "4", "11"], ["Guava", "Indian", "1", "2"],
       ["Mango", "Neelam", "27", "54"], ["Mango", "Totapuri", "26", "62"],
       ["", "Total", "213", "442"]], widths=[2.5 * cm, 7 * cm, 2.5 * cm, 2.5 * cm])
p("The <b>reference</b> folder has 9 <b>white</b> and 9 <b>dark</b> scans. They are calibration scans, "
  "explained in Section 4.")

h2("3.2 Inside one file")
p("Each row is one reading. The important columns are:")
table([["Column", "What it is", "Used as input?"],
       ["A ... L (18 columns)", "light counts per wavelength band", "yes (the features)"],
       ["brix_value", "the measured sweetness, same in all rows of the file", "no, it is the target"],
       ["variant", "variety name typed by the operator", "only in the 'with variety' models"],
       ["received_at", "date and time of the scan", "no (used to match the reference)"],
       ["device_id, channel_id", "which of the 2 devices was used", "no (used to match the reference)"],
       ["sample_id, row_number, reading_id, submitted_by ...", "admin / bookkeeping", "no"]],
      widths=[4.6 * cm, 7.4 * cm, 4.6 * cm])
term("Feature", "An input number the model uses to make its prediction. Here the features are the 18 "
     "light values (after some processing).")
img(fig("f02_one_file.png"), "Figure 2. One real file (%s, Brix %.1f). Left: the 30 readings are almost "
    "on top of each other, so the average is a clean summary. Right: one channel over the 30 readings - it "
    "barely moves." % (F["example_file"], F["example_brix"]))
keybox("The 30 rows of a file are <b>not</b> 30 different fruits. They are 30 repeats of the same "
       "measurement with the same Brix. If you treat them as 30 samples the model looks much better than it "
       "is. So the first step is to average them into <b>one spectrum per file</b>.")

h2("3.3 The target: Brix by variety")
img(fig("f04_brix_by_variety.png"), "Figure 3. Every file's Brix. The black line is the average of the "
    "variety.")
p("This picture is very important for everything later. The <b>variety alone</b> tells you a lot: a Neelam "
  "is around 25.7, a Totapuri around 16.7, a White guava around 12.5, a Red guava around 9.5. The hard part "
  "is the spread <i>inside</i> a variety: why is one Red guava 8 and another 11?")
term("Standard deviation (SD)", "A measure of spread: roughly the typical distance of the values from their "
     "average. Inside Red guava the SD of Brix is about 1.2; inside Neelam about 2.8.")

# ------------------------------------------------------------------ 4
h1("4. Turning raw counts into useful numbers")
h2("4.1 Why raw counts are not enough")
p("The raw count depends on many things that are not the fruit: how bright the lamp is today, how "
  "sensitive each detector is, the temperature, and which device was used. Two devices pointing at the "
  "same fruit give different counts. We need to remove these effects. That is what the reference scans "
  "are for.")
term("White reference", "A scan of a white tile that reflects almost all light. It shows the '100%' level "
     "of the device at each wavelength on that day.")
term("Dark reference", "A scan with no light coming back. It shows the '0%' level: the small signal the "
     "electronics give even in darkness.")
img(fig("f03_white_dark.png"), "Figure 4. Left: one fruit file with its white and dark scan. Right: fruit "
    "divided by white (the fraction of light the fruit returns). Note that at 410 nm the fruit is almost at "
    "the dark level - this matters later.")

h2("4.2 Reflectance and absorbance")
term("Reflectance", "fruit counts / white counts. 1.0 means the fruit returns as much light as the white "
     "tile; 0.1 means 10%.")
term("Absorbance A(W)", "A(W) = -log10(fruit / white). Bigger means the fruit absorbed more light. "
     "We use the log because in physics (Beer-Lambert law) the absorbed amount grows roughly linearly with "
     "how much of a substance is there, after taking the log.")
p("Example from Figure 4. At 460 nm (channel C) the fruit gives %d counts and the white tile %d, so "
  "A(W) = -log10(%d/%d) = <b>%.2f</b>: most blue light is absorbed. At 900 nm (channel K) the fruit gives "
  "%d and the white %d, so A(W) = <b>%.2f</b>: almost all NIR light comes back."
  % (F["ex_C"][0], F["ex_C"][1], F["ex_C"][0], F["ex_C"][1], F["ex_C"][2], F["ex_K"][0], F["ex_K"][1],
     F["ex_K"][2]))
term("Dark-corrected absorbance A(D,W)", "-log10((fruit - dark) / (white - dark)). It also removes the "
     "electronic zero level. It only works when fruit > dark and white > dark; otherwise the log is not "
     "defined.")
term("log10", "The power of 10 that gives the number: log10(100) = 2, log10(0.1) = -1. It turns ratios into "
     "differences and squeezes big ranges.")

h2("4.3 Which reference goes with which file")
p("The brief says: use the white scan from the <b>same device</b>, taken <b>before</b> the fruit, and the "
  "latest one if there are several. I did exactly this, and wrote down the reference file and the time gap "
  "for every subsample. The result is the <b>sample table</b>: one row per file with the fruit ID, variety, "
  "Brix, number of readings, reference file and gap, quality flags, and the raw, A(W) and A(D,W) features. "
  "It is <i>outputs/subsample_table.csv</i>.")

# ------------------------------------------------------------------ 5
h1("5. What I found when I checked the data")
h2("5.1 The good news")
bullets(["Brix is the same in every row of every file (as it should be).",
         "No missing values and no duplicate spectra.",
         "The 30 readings inside a file agree very closely (typically 0.2% variation)."])

h2("5.2 Problem 1: the same guava has two different IDs")
p("The brief says that files with the same fruit number are the same fruit. But for guava, fruit number N "
  "scanned on device 1 and fruit number N+100 scanned on device 2 are <b>the same physical fruit</b>: same "
  "day, same operator label (like 'Guava 32'), and exactly the same Brix on every side. There are %d such "
  "pairs. So the 213 fruit IDs are really <b>158 fruits</b>." % F["n_dup_pairs"])
img(fig("f06_duplicates.png"), "Figure 5. Left: Brix of fruit N vs fruit N+100 - always identical, which "
    "cannot happen by chance for 100+ sides. Right: the light values of the same side on the two devices "
    "are similar but not identical (two separate scans).")
p("Why this matters: in testing (Section 7) we must never have the same fruit in both the training part "
  "and the test part. With the original IDs, the device-1 copy could be in training and the device-2 copy "
  "in testing. The model would then partly 'recognise' a fruit it has seen. I added a <b>phys_id</b> "
  "column that joins the two copies, and all testing groups by it.")

h2("5.3 Problems 2 and 3: some scans are not fruit")
img(fig("f07_bad_files.png"), "Figure 6. Raw guava spectra. Green: 8 files that are almost exactly the "
    "white tile. Red: 26 files about 30 times darker than all others.")
bullets(["<b>White-tile files.</b> 8 files (6 of the 11 Thai guava files and 2 Red guava files) have the "
         "same counts as the white tile, so A(W) is about 0 at every wavelength. The sensor was not reading "
         "fruit. Only 2 real Thai guava fruits are left.",
         "<b>Low-gain session.</b> 26 guava files from device 2 on 25 Sep (11:17 to 12:27) are about 30 "
         "times darker, even darker than the dark scan. The sensor setting (gain or exposure time) was "
         "probably different, and there is no white scan with that setting."])

h2("5.4 Problem 4: old calibration and mixed-up factors")
img(fig("f05_timeline.png"), "Figure 7. When each file was scanned. Mango was scanned in early August, "
    "guava in September. All late-September guava uses the 9 Sep white scan.")
bullets(["<b>Old reference for guava.</b> There is no white scan during the guava sessions of 24-28 Sep, so "
         "they all use the 9 Sep scan: a median gap of 16.5 days. For mango the gap is at most 4 hours. If "
         "the lamp or sensor drifted in those 16 days, A(W) for guava is a bit off.",
         "<b>Confounding.</b> Variety, date and device are tangled together. Most Neelam was scanned on "
         "13 Aug on device 2; Totapuri on other days on device 1; guava only in September."])
term("Confounding", "When two things change together, so you cannot tell which one caused an effect. If all "
     "Neelam is on device 2, a model could learn 'device 2 means sweet' and look right for the wrong "
     "reason.")

h2("5.5 Problem 5: negative absorbance")
img(fig("f08_negative_AW.png"), "Figure 8. Number of files where the fruit returned MORE light than the "
    "white tile (A(W) < 0), per wavelength.")
p("375 of the 440 files with a reference have at least one negative A(W), almost all in NIR (730-940 nm). "
  "A white tile should be the brightest thing, so this means the white scan is weak in NIR (or it drifted, "
  "or the tile was not held like the fruit). This is a calibration problem, and it is exactly in the "
  "wavelengths where the sugar signal should be. Also, A(D,W) cannot be computed in 187 files, mostly at "
  "410 nm, where the fruit signal is below the dark level (see Figure 4).")

h2("5.6 After cleaning")
p("I did not delete anything. Every file keeps a <b>QC flag</b> in the table. For modelling I left out 45 "
  "files (2 with no white reference, 8 white-tile, 26 low-gain, 9 noisy). That leaves <b>397 subsamples from "
  "154 physical fruits</b>: guava 282 files / 101 fruits, mango 115 files / 53 fruits.")
term("QC flag (quality control)", "A note on a row saying what is wrong with it, so you can decide later "
     "whether to use it, instead of silently throwing it away.")

# ------------------------------------------------------------------ 6
h1("6. What exactly we have to solve")
p("The brief asks for these steps:")
bullets(["<b>Sample table</b>: one row per subsample, with where every number came from (done, Section 4).",
         "<b>Baselines</b>: simple predictions that use no light at all, to compare against.",
         "<b>Spectral models</b>: start with PLS, compare at least one other method, compare raw counts with "
         "white-referenced features, and report models that also use the variety separately.",
         "<b>No fruit leakage</b>: all sides of a fruit must be on the same side of every train/test split.",
         "<b>Report errors</b> for guava and mango, and for each variety separately.",
         "<b>Explain failures</b>: when and why the model is wrong."])

# ------------------------------------------------------------------ 7
h1("7. How we measure 'good'")
term("Residual (error)", "prediction - truth for one file. If the truth is 10 and we predict 11.5, the "
     "residual is +1.5.")
term("MAE (mean absolute error)", "The average size of the errors, ignoring the sign. MAE = 1.3 means 'on "
     "average we are 1.3 Brix off'.")
term("RMSE (root mean squared error)", "Square every error, average them, take the square root. Like MAE "
     "but big mistakes count more. It is in Brix too. Lower is better.")
term("R<super>2</super>", "How much of the spread in Brix the model explains, compared to always predicting the "
     "average. R<super>2</super> = 1 is perfect, 0 means no better than the average, negative means worse "
     "than the average.")
p("<b>Tiny example.</b> Three fruits have true Brix 8, 10, 12 (average 10). A model predicts 9, 10, 11. "
  "Errors: +1, 0, -1. MAE = (1+0+1)/3 = 0.67. RMSE = sqrt((1+0+1)/3) = 0.82. Always guessing 10 gives errors "
  "-2, 0, +2, so its squared error is 8 vs our 2. R<super>2</super> = 1 - 2/8 = 0.75.")
term("Baseline", "The simplest sensible prediction, used as a yardstick. Two here: (1) the average Brix of "
     "the fruit type in the training data, and (2) the average Brix of the variety. A real model must beat "
     "these, or it is useless.")
keybox("<b>The R<super>2</super> trap.</b> Over all mango together, R<super>2</super> looks high (0.7) "
       "because Neelam and Totapuri have very different averages. Just knowing the variety already gives "
       "R<super>2</super> = 0.74. So the honest question is not 'is R<super>2</super> high?' but 'does the "
       "light do better than the variety average?'")

# ------------------------------------------------------------------ 8
h1("8. How we test fairly")
term("Training and test data", "The model learns from the training part. Then we check it on the test "
     "part, which it has never seen. Only the test score tells you how it will do on new fruit.")
term("Overfitting", "When a model memorises the training data (including its noise) and does badly on "
     "new data. Flexible models with few samples overfit easily.")
term("Cross-validation (CV)", "Split the data into 5 parts (folds). Train on 4, test on 1, and repeat so "
     "every part is tested once. Every file gets one honest prediction from a model that did not see it.")
img(fig("f09_cv.png"), "Figure 9. Grouped 5-fold CV. Each box is one physical fruit, so both of its sides "
    "are always together in train or in test.")
term("Grouped CV / leakage", "Grouped CV keeps all files of one group (here: one physical fruit) together. "
     "If the two sides of a fruit are split, the model sees a near copy in training and its test score is "
     "too good. That unfair advantage is called <b>leakage</b>.")
term("Stratified", "Each fold gets a similar mix of varieties, so no fold is, for example, all Neelam.")
term("Hyper-parameter", "A setting chosen before training, not learned from the data directly: for "
     "example the number of PLS components or the ridge penalty. It must be chosen without looking at the "
     "test fold.")
term("Nested CV", "CV inside CV. The outer CV gives the honest score. Inside each outer training part, an "
     "inner CV picks the hyper-parameters (and even which model to use). This way the test fold is never "
     "used for any choice.")
p("My setup: 5 outer folds, grouped by phys_id and stratified by variety, repeated 3 times with different "
  "shuffles; inner 5-fold grouped CV for every choice. Guava and mango are modelled separately.")

# ------------------------------------------------------------------ 9
h1("9. The models, in simple words")
term("Linear regression", "Prediction = a weighted sum of the inputs plus a constant. With 18 inputs it "
     "learns 18 weights. Simple, but with inputs that move together it can give wild weights.")
term("Ridge regression", "Linear regression with a penalty for big weights. It keeps the weights small and "
     "stable. The penalty size (alpha) is a hyper-parameter.")
term("Correlation (r)", "A number from -1 to 1 that says how strongly two things move together in a "
     "straight line. Neighbouring light channels are highly correlated, so they carry overlapping "
     "information.")
term("PCA and PCR", "PCA squeezes the 18 correlated channels into a few new 'summary' directions that "
     "keep most of the variation. PCR = PCA, then linear regression on those few summaries.")
term("PLS (partial least squares)", "Like PCR, but it picks the summary directions that are most related "
     "to Brix, not just the biggest variation. It is the standard method for spectra. The number of "
     "components (1 to 12) is a hyper-parameter.")
term("Kernel ridge (RBF)", "Ridge regression that can bend: it compares a new spectrum with the training "
     "spectra and predicts from the similar ones. Can fit curves, but can overfit.")
term("Random forest", "Many decision trees ('if channel K > 0.1 and channel S < 0.4 then ...'), each on a "
     "random part of the data, then averaged. Good for complex patterns, needs more data.")
term("SNV (standard normal variate)", "For each spectrum, subtract its own mean and divide by its own SD. "
     "This removes overall brightness differences (for example from pressing the sensor harder) and keeps "
     "only the shape.")
term("One-hot variety", "Turning the variety name into 0/1 columns (is Neelam? is Totapuri?) so a model "
     "can use it.")
term("Variety-centred model", "Subtract the variety's average Brix and average spectrum, model only what "
     "is left, then add the average back. It forces the model to explain the differences <i>inside</i> a "
     "variety.")
term("AUTO model", "Instead of me picking the best model by looking at test scores (which would be "
     "cheating), the inner CV picks one model in every outer fold. Its outer score is a fair estimate of "
     "the whole method. 'AUTO spectra-only' chooses among the light-only models; 'AUTO with variety' "
     "chooses among the variety models and the variety average.")

# ------------------------------------------------------------------ 10
h1("10. Results")
img(fig("f10_results.png"), "Figure 10. Held-out error (RMSE in Brix) for guava and mango.")
table([["Model", "Guava RMSE", "Guava R2", "Mango RMSE", "Mango R2"],
       ["fruit average (baseline)", "2.22", "-0.01", "5.14", "-0.02"],
       ["<b>variety average (baseline)</b>", "<b>1.67</b>", "0.42", "<b>2.62</b>", "0.74"],
       ["PLS on raw counts", "1.92", "0.24", "2.94", "0.67"],
       ["PLS on A(W)", "1.87", "0.28", "2.85", "0.69"],
       ["PLS on A(D,W)", "1.97", "0.20", "3.14", "0.62"],
       ["Ridge on A(W)", "1.83", "0.31", "2.85", "0.69"],
       ["AUTO spectra-only", "1.93", "0.23", "2.96", "0.66"],
       ["Ridge A(W) + variety", "1.64", "0.45", "2.50", "0.76"],
       ["AUTO with variety", "1.65", "0.44", "2.49", "0.76"]],
      widths=[6 * cm, 2.6 * cm, 2.3 * cm, 2.6 * cm, 2.3 * cm])
bullets(["<b>Light alone loses to the variety average.</b> Every light-only model has a bigger error than "
         "just guessing the variety's average. The light can tell the varieties apart (that is where its "
         "R<super>2</super> comes from), but the variety name does that job better.",
         "<b>A(W) is a bit better than raw counts</b>, so the white reference helps. A(D,W) is the worst, "
         "because it breaks at 410 nm in many files.",
         "<b>Light + variety gives a small gain</b>: guava 1.67 to 1.65, mango 2.62 to 2.49. Inside each "
         "variety: Red guava 1.28 to 1.23, White guava 1.91 to 1.86, Neelam 2.90 to 2.81, Totapuri "
         "2.36 to 2.18. Only Totapuri is a visible gain."])
img(os.path.join(PROJFIG, "actual_vs_pred.png"), "Figure 11. Prediction vs truth. A perfect model puts "
    "every point on the dashed line. Inside each colour (variety) the predictions are almost a flat line: "
    "the model mostly predicts the variety average.")

# ------------------------------------------------------------------ 11
h1("11. Why it does not work better")
h2("11.1 Inside a variety, the light barely changes with Brix")
img(fig("f11_within_variety.png"), "Figure 12. For each variety, Brix against the single channel that is "
    "most related to it. Even the best channel is only weakly related (r is in each title)."
    "")
h2("11.2 Regression to the mean")
img(fig("f12_regression_to_mean.png"), "Figure 13. Error against true Brix. Low-Brix fruit gets positive "
    "errors (predicted too high), high-Brix fruit negative ones (predicted too low).")
term("Regression to the mean", "When a model does not have enough information, its safest guess is close "
     "to the average. So it over-predicts the low ones and under-predicts the high ones. Here the lowest "
     "quarter is over-predicted by about 1.4 (guava) to 1.6 (mango) Brix, the highest quarter "
     "under-predicted by 1.5 to 2.0.")
h2("11.3 Other checks")
bullets(["<b>Errors belong to the whole fruit.</b> The errors of side 1 and side 2 of the same fruit "
         "correlate at 0.74. So the model misses why a whole fruit is sweeter, not small side differences.",
         "<b>Leakage is real.</b> With the original fruit IDs, guava PLS looks better (1.83 instead of "
         "1.87), and with no grouping at all even better (1.80). That would be a fake improvement.",
         "<b>New day.</b> Training on all other dates and testing on one unseen date, light-only ridge "
         "loses to the variety average (guava 1.81 vs 1.72, mango 3.04 vs 2.66).",
         "<b>Other device.</b> Training on device 2 and testing on device 1, light-only PLS drops to "
         "R<super>2</super> = 0.01. The white reference does not fully remove the difference between devices.",
         "<b>Strange labels.</b> White guava G0035 has Brix 5.5-6.0 while White guava averages 12.5; "
         "Neelam M0002 reads 18.4 on one side and 27.9 on the other. These are likely recording problems."])

# ------------------------------------------------------------------ 12
h1("12. Is the solution optimal? Why?")
p("'Optimal' can mean two different things, so I answer both.")
keybox("<b>(a) Is my model the best possible for this data?</b> Very nearly, yes.<br/>"
       "<b>(b) Is this a good solution to the real problem (sweetness from light)?</b> No. The data does "
       "not carry enough sweetness information to do much better than the variety average.")
h2("12.1 Did I just pick a weak model?")
p("No. I tried 7 light-only models (PLS on 3 feature types, PCR, ridge, kernel ridge, random forest) and 3 "
  "with variety. The light-only ones all land within about 0.15 Brix of each other on guava, from simple "
  "linear to flexible non-linear. When very different models hit the same wall, the wall is the data, not "
  "the model. The more flexible ones (random forest, kernel ridge) were not better, and on mango the forest "
  "was much worse (3.86): with about 90 training files per fold, there is not enough data for complex "
  "patterns, and they overfit.")
h2("12.2 Is there any real signal at all? (permutation test)")
term("Permutation test", "Shuffle the Brix values between fruits so any real link with the light is "
     "destroyed, then re-run the same model. Do this 200 times. If the real model is clearly better than "
     "almost all shuffled runs, the signal is real. The <b>p-value</b> is the share of shuffled runs that "
     "did as well as the real one: small (below 0.05) means 'real signal'.")
img(fig("f13_permutation.png"), "Figure 14. Grey: error of ridge on A(W) after shuffling Brix (200 times). "
    "Orange: the real error. Left of the grey hill = real signal.")
table([["Variety", "real RMSE", "shuffled (median)", "p-value", "meaning"],
       ["Red guava", "%.2f" % pr["Red guava"]["real"], "%.2f" % pr["Red guava"]["null_median"],
        "%.2f" % pr["Red guava"]["p"], "no signal"],
       ["White guava", "%.2f" % pr["White guava"]["real"], "%.2f" % pr["White guava"]["null_median"],
        "%.3f" % pr["White guava"]["p"], "small real signal"],
       ["Neelam", "%.2f" % pr["Neelam"]["real"], "%.2f" % pr["Neelam"]["null_median"],
        "%.2f" % pr["Neelam"]["p"], "no signal"],
       ["Totapuri", "%.2f" % pr["Totapuri"]["real"], "%.2f" % pr["Totapuri"]["null_median"],
        "%.3f" % pr["Totapuri"]["p"], "small real signal"]],
      widths=[3 * cm, 2.4 * cm, 3.2 * cm, 2.2 * cm, 4.2 * cm])
p("So for White guava and Totapuri the light does carry <i>some</i> real information, but only enough to "
  "bring the error down to about the variety average (1.90 vs 1.91 for White guava, 2.18 vs 2.36 for "
  "Totapuri). For White guava part of it may be the scan date rather than sugar (days had different average "
  "Brix, and the light can partly tell the days apart). For Red guava and Neelam there is no detectable "
  "signal.")
h2("12.3 Would more data help? (learning curve)")
term("Learning curve", "Train on fewer and more fruits and watch the test error. If it keeps falling, "
     "more data would help. If it is flat, more data would not.")
img(fig("f14_learning_curve.png"), "Figure 15. Error of 'ridge A(W) + variety' as the number of training "
    "fruits grows, compared to the variety average.")
p("The light model gets slowly better with more fruits (guava %.2f with %d fruits to %.2f with %d; mango "
  "%.2f to %.2f) and passes the variety average after about 50 fruits for guava, but only at the very end for mango. (These numbers use a slightly different fold split from the main results, so they do not match exactly.) So more fruits would help <b>a little</b>, "
  "but the slope is gentle: even doubling the data would likely give a few tenths of a Brix, not a big jump."
  % (lc["Guava"]["model"][0], lc["Guava"]["n"][0], lc["Guava"]["model"][-1], lc["Guava"]["n"][-1],
     lc["Mango"]["model"][0], lc["Mango"]["model"][-1]))
h2("12.4 How far are we from perfect? (noise floor)")
term("Noise floor", "The smallest error you could hope for, set by noise in the labels themselves. Here, "
     "the two sides of the same fruit already differ in Brix, so that difference is a rough floor.")
img(fig("f15_noise_floor.png"), "Figure 16. Grey: spread of Brix in the variety. Orange: our best error. "
    "Green: typical side-to-side Brix difference.")
p("Our best error (e.g. %.2f for Red guava) is almost equal to the spread of Brix itself (%.2f), and far "
  "above the side-to-side noise (%.2f). So the labels are good enough to allow a much better model. The "
  "missing piece is information in the light readings."
  % (nf["Red guava"]["best_rmse"], nf["Red guava"]["total_sd"], nf["Red guava"]["side_sd"]))
h2("12.5 Verdict")
keybox("The modelling is close to optimal <b>for this data</b>: many different models agree, the choice is "
       "made fairly by nested CV, and the leakage is removed. The overall result is weak because the sensor "
       "readings, as collected, contain very little sweetness information inside a variety. The most likely "
       "reasons are the calibration problems (old and weak NIR white reference, device differences, "
       "negative absorbance) and the narrow 18-band sensor.")
p("<b>What would actually improve it</b> (data collection, not modelling):")
bullets(["A fresh white and dark scan at the start of every session on every device.",
         "A white reference that is brighter than fruit in NIR (so A(W) is never negative).",
         "Pressing the sensor the same way each time, and checking the gain setting.",
         "More fruits per variety, and re-checking strange Brix labels.",
         "If possible, a sensor with more NIR bands (sugar absorbs most clearly around 900-1000 nm)."])

# ------------------------------------------------------------------ 13
h1("13. One-page summary")
table([["Question", "Short answer"],
       ["What is the task?", "Predict Brix (sweetness) of guava and mango from an 18-band light sensor."],
       ["What is the data?", "442 files (fruit sides), about 30 readings each, 18 light values + Brix; "
        "9 white and 9 dark calibration scans."],
       ["What did I build?", "Averaged spectra, matched white/dark scans, absorbance A(W) and A(D,W), QC flags, "
        "physical fruit IDs; baselines, PLS/PCR/ridge/kernel ridge/forest; nested grouped CV."],
       ["What is wrong in the data?", "Duplicate guava IDs (213 IDs = 158 fruits), 8 white-tile scans, a "
        "26-file low-gain session, 16-day-old guava reference, negative NIR absorbance, variety/date/device "
        "confounding."],
       ["How good are the models?", "Light alone: worse than the variety average. Light + variety: slightly "
        "better (guava 1.65 vs 1.67, mango 2.49 vs 2.62 RMSE)."],
       ["Is there any signal?", "Small but real in White guava and Totapuri; none found in Red guava and "
        "Neelam."],
       ["Is it optimal?", "The modelling yes (many models agree, fair testing). The system no: the readings "
        "lack sweetness information; fix the calibration and collection."]],
      widths=[4.2 * cm, 12.4 * cm])


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#888888"))
    canvas.drawCentredString(A4[0] / 2, 1.2 * cm, "Fruit Brix project - explained   |   page %d" % doc.page)
    canvas.restoreState()


doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                        bottomMargin=2 * cm, title="Fruit Brix project - explained", author="Chethan")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
