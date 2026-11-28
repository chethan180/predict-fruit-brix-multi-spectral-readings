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
      widths=[3.2 * cm, 2.6 * cm, 1.9 * cm, 3.0 * cm, 3.2 * cm, 2.8 * cm])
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
