"""Fix the Hausa MGSM files (AfriMGSM `hau`) against English, keeping the translation native.
    python scripts/fix_mgsm_ha.py      # edits data/test/mgsm/ha.jsonl and ha.fewshot.jsonl in place

Then rebuild the eval file: python scripts/prepare_mgsm.py --combine

Made after a manual item-by-item review against data/test/mgsm/en*.jsonl. Fixed:
- meaning errors that change the answer or make the problem unsolvable (dropped/added quantities,
  reversed relations, wrong question, e.g. mgsm-3 lost "3 sprints", mgsm-226 asks "not water type");
- garbled clauses and mistranslated words (gas -> "iskar gas" (cooking gas), unicycle -> "babur", ...);
- untranslated English where Hausa has a common word (pounds -> fam, mph -> mil a kowace awa,
  candies -> alewa, gumballs -> cingam, french fries -> soyayyen dankali, ...). Loanwords without a
  common Hausa equivalent (pizza, lego, iPhone, sudoku, croissant, ...) are kept, as are names, $
  and US units, which are kept in de/sw as well;
- few-shot: two broken demos (train-1, train-2), the "Tambaya:" / "Amsa mataki-mataki:" prefixes
  that the other languages have, and spelling/casing.
Edited rows keep the published text in `question_orig` (and `cot_orig`). Re-running starts from
those, so the script is idempotent. Run scripts/check_mgsm.py afterwards.
"""

import argparse
import json
from pathlib import Path

# id -> list of (published substring, replacement), or the full corrected question
TEST_FIXES = {
    "mgsm-3": [("James ya yanke shawarar yin gudu sau 3 a mako. Yana gudun mita 60 kowane yi. Jimilla mita nawa",
                "James ya yanke shawarar yin gajerun tsere 3 sau 3 a mako. Yana gudun mita 60 a kowane tsere. Jimillar mita nawa")],
    "mgsm-5": [("amma kowane gilashi na gaba yana tashi da kashi 60% a farashinsa kawai",
                "amma kowane gilashi na biyu farashinsa kashi 60% ne kawai na ainihin farashin")],
    "mgsm-7": [("Giga nawa zai ci ya yi dawunlodin na wannan fayil ɗin?",
                "Minti nawa zai ɗauka kafin a gama dawunlodin wannan fayil ɗin?")],
    "mgsm-8": [("a cikin gudun mph 60", "a cikin gudun mil 60 a kowace awa"),
               ("a cikin wani gosulo", "a cikin cunkoson ababen hawa"),
               ("a cikin gudun 30mph", "a cikin gudun mil 30 a kowace awa"),
               ("yana tafiya ne a 80mph", "yana tafiya ne a gudun mil 80 a kowace awa")],
    "mgsm-13": [("Ta siyar da kashi uku na injin shararta", "Ta siyar da sulusin injinan sharar ta"),
                ("Idan Melanie tana da injin sharar guda 5, nawa", "Idan injinan sharar guda 5 ne suka rage wa Melanie, guda nawa")],
    "mgsm-19": [("wane karin gudu take bukata don tafiya sauran tazarar?",
                 "da wane gudu (mil a kowace sa'a) take bukatar tafiya sauran tazarar?")],
    "mgsm-21": [("Raymond yana da ɗa ɗan shekara 23.", "Raymond ya haifi ɗa lokacin da yake da shekaru 23.")],
    "mgsm-26": [("da dan kamfai 3", "da dogon wando 3"), ("Dan kamfai guda daya shima", "Dogon wando guda daya shima")],
    "mgsm-27": [("Cynthia tana shan ice cream kowane dare.", "Cynthia tana cin kaso ɗaya na ice cream kowane dare."),
                ("tare da nau'ikan ice cream guda 15 acikin kowace kwali", "masu kason ice cream guda 15 a cikin kowane kwali")],
    "mgsm-34": [("Idan Raymond yana da jewels 40, kayan ado nawa nawa", "Idan Raymond yana da kayan ƙarau 40, kayan ƙarau nawa")],
    "mgsm-41": [("mai sunan Peg", "mai suna Perg"),
                ("rijiya kafin zuwa inda belin wutar dodanniyar yake", "wanda yake cikin iyakar isar wutar dodon sosai"),
                ("Idan ta rike dutsen, adadin nisan ina za ta tsaya ta jefa mashin ya sami dodon batare da  belin wutar ya tabataba?",
                 "Idan tana riƙe da dutsen, ƙafa nawa a wajen iyakar isar wutar dodon za ta iya tsayawa kuma har yanzu mashin zinaren ya sami dodon?")],
    "mgsm-43": [("cloris  250 aduk lokacin amfani dashi", "kalori 250 a kowane kaso"),
                ("Idan jaka mai nauyin giram 300 za ayi amfani da ita sau 5", "Idan jaka mai nauyin giram 300 tana da kaso 5"),
                ("idan kullum kana bukatar 2000 bayan ka riga ka cinye 1800 calories?",
                 "idan burinka na kalori a kullum shine 2000 kuma ka riga ka cinye kalori 1800?")],
    "mgsm-50": [("loyd yana da gidan kaji", "Lloyd yana da gidan kaji")],
    "mgsm-51": [("a kan gudun 6 mph", "a kan gudun mil 6 a kowace awa")],
    "mgsm-55": [("Jean yana da alawar lollipops 30.Jean yakan sha 2 daga cikin alawar lollipops. A ragowar alwar lollipops da suka rage, "
                 "Jean yana so ya kunshe alawar lollipops 2 a cikin wata jaka.",
                 "Jean yana da alawar tsinke 30. Jean ya ci 2 daga cikin alawar tsinken. Da ragowar alawar tsinken, "
                 "Jean yana so ya kunshe alawar tsinke 2 a cikin kowace jaka.")],
    "mgsm-57": [("pounds 5000", "fam 5000"), ("pounds 15", "fam 15"), ("pounds 3755", "fam 3755")],
    "mgsm-59": "Wata bishiyar rasberi tana da gungu 6 masu 'ya'ya 20 kowanne, da kuma 'ya'ya guda 67 a warwatse a jikin bishiyar. "
               "'Ya'yan rasberi nawa ne gaba daya?",
    "mgsm-61": [("Janet takan siyawa ’yarta tufafi. Tana biyan", "Janet ta saya wa ’yarta wani kayan ado na ƙirji. Ta biya")],
    "mgsm-63": [("sannan kuma ya caji 10% na sauran rabin shekarar",
                 "sannan kuma ya caje ta kuɗin da ya ragu da kashi 10% a sauran rabin shekarar")],
    "mgsm-64": [("tanki ɗaya na iskar gas", "tanki ɗaya na man fetur"), ("galan din gas 4", "galan 4 na man fetur"),
                ("galan din gas 12", "galan 12 na man fetur"), ("da iskar gas?", "da man fetur?")],
    "mgsm-67": [("'ya'yan lu'u-lu'u 35 sunyi kasa da adadin yakutu, kuma ninkin emeralds sau biyu fiye da yakutu",
                 "yakutu da suka gaza adadin lu'u-lu'u da 35, da kuma zumurrudu ninki biyu na yakutu")],
    "mgsm-68": [("da ɗalibai 5 maza ga kowane malami", "kuma akwai ɗalibai 5 ga kowane malami")],
    "mgsm-74": [("ya yanke shawarar rage sulallan dala daga farashinsa zuwa dala kawai ba Karin sulalla",
                 "ya yanke shawarar ya zagaye dukkan farashinsa zuwa dala mafi kusa")],
    "mgsm-77": [("wankin pounds 400.", "wankin fam 400.")],
    "mgsm-79": [("wurin karawa karnuka kuzari", "wurin gyaran jikin karnuka")],
    "mgsm-81": [("Alamu nawa Charlie ya bari?", "Sitika nawa suka rage wa Charlie?")],
    "mgsm-82": [("nauyin kilo 125", "nauyin fam 125"), ("yana auna kilo 2 kasa", "yana auna fam 2 kasa")],
    "mgsm-85": [("Yanki  nawa nawa", "Yanki nawa")],
    "mgsm-86": [("tayi ta yi ta ringi har sau uku kamar na farko", "ta yi ringi tsawon lokaci ninki uku na na farko")],
    "mgsm-88": [("An sayar da rikodin din da Marilyn ya yai na farko rubi 10 kan adadin da aka sayar na Harald.",
                 "Rikodin farko na Marilyn ya sayar da kwafi ninki 10 na na Harald.")],
    "mgsm-90": [("Ted the T-Rex yana", "Ted, T-Rex ɗin, yana"), ("zai ci  lbs10 na salad", "zai ci fam 10 na salad"),
                ("kuma yaro zai ci rabin abin da ya fi girma", "kuma yaro zai ci rabin abin da babba ke ci"),
                ("pounds nawa na salatin", "fam nawa na salatin")],
    "mgsm-92": [("sannan kuma ta girmi Corey mai shekaru 2", "sannan Corey ya girme ta da shekara 2")],
    "mgsm-93": [("zai iya tafiyar da matsalolin mita 400, cikin dakiku?", "zai iya yin tseren mita 400 na tsallake shinge, a cikin dakiku?")],
    "mgsm-94": [("adadin dabbobin zomaye ya yi kasa da adadin adadin karnukan dabbobi da kuliyoyi goma sha biyu",
                 "adadin zomayen da ake kiwo ya yi kasa da jimillar karnuka da kuliyoyin da ake kiwo da goma sha biyu")],
    "mgsm-95": [("2/3 na 'yan matan suna cikin 'yan mata. 'Yan mata nawa ne ba sa cikin 'yan mata?",
                 "2/3 na 'yan matan suna cikin ƙungiyar 'yan sikawut na mata. 'Yan mata nawa ne ba sa cikin ƙungiyar 'yan sikawut ɗin?")],
    "mgsm-97": [("Kowane gwangwani 16 na tumatir", "Kowane gwangwanin tumatir mai ounce 16"),
                ("Tumatir miya na ƙarshe na Freda ya yi maaunin ounce 32 na miya.", "Miyar tumatir ta ƙarshe da Freda ta yi ta kai ounce 32.")],
    "mgsm-99": [("daga kowane tudu", "daga kowace ledar taga")],
    "mgsm-101": [("Solo ya karanta shafuka 4", "Solo yana buƙatar karanta shafuka 4")],
    "mgsm-106": [("kauri inch 1", "kauri inci 1"), ("jimillar zurfin cikin duka", "jimillar girman cikin duka")],
    "mgsm-107": [("ya kasance ya tashi a ƙarshen mako", "an bar shi ya kwana a farke saboda ƙarshen mako ne"),
                 ("mintuna nawa ya kalla a ranar Laraba?", "shirye-shirye na mintuna 30 guda nawa ya kalla a ranar Laraba?")],
    "mgsm-109": [("Wani wajen sayar da gas da yake awata unguwa yana siyar da iskar gas akan $3.00 duk galan.",
                  "Wani gidan mai da yake a wata unguwa yana siyar da man fetur akan $3.00 duk galan."),
                 ("galan 10 na gas, nawa ne farashin gas din", "galan 10 na man fetur, nawa ne farashin man fetur din")],
    "mgsm-118": [("ababan hawa 5 5.", "ababan hawa 5.")],
    "mgsm-123": [("mil 10 a kowace a cikin awanni 3", "mil 10 a kowace awa a cikin awanni 3")],
    "mgsm-128": [("sau uku.Farashin Lemu yana ƙasa da niniki 5 akan farashin kankana.", "sau uku. Farashin lemu ya gaza na kankana da 5.")],
    "mgsm-130": [("Kashi uku na elves", "Sulusin elves"), ("bayan yaran sun mutu", "bayan yara sun shura musu ƙwauri")],
    "mgsm-131": [("ya ragu zuwa $60", "ya ragu da $60")],
    "mgsm-135": [("ninki 3 ba 5 kan yadda Brian ya da shi", "da suka gaza ninki 3 na na Brian da 5")],
    "mgsm-137": [("biskit 2 akan $1.00 ladan kawo kowanne", "biskit 2 akan $1.00 kowanne, domin a kawo mata")],
    "mgsm-138": [("kwatankwacin lokacin da yayi na jiya", "a kan wannan saurin na jiya")],
    "mgsm-139": "A cikin injin alewa, adadin cingam masu ruwan hoda ya fi ninki huɗu na shuɗin cingam da 22. "
                "Idan akwai shuɗin cingam 12, masu ruwan hoda nawa ne?",
    "mgsm-140": [("sauran kuma sunyi kusanci da masu sarrafa kansu. Kashi nawa ne na motocin da ke sarrafa kansu?",
                  "sauran kuma masu sarrafa kansu rabi-da-rabi ne. Kashi nawa ne na motocin masu sarrafa kansu rabi-da-rabi?")],
    "mgsm-146": [("wani kuma wanda yake da guda 3 fiye da guda 500 a daya, daya kuma yana da 1/4 na adadin",
                  "wani kuma mai guda ninki 3 na mai guda 500, wani kuma mai 1/4 na adadin guda na mai guda 500")],
    "mgsm-151": [("Kowanne taya yakai cents 25", "Kowane taya yakai cent 25"), ("ya zo ta kan babur", "ya zo a kan keke mai taya ɗaya")],
    "mgsm-152": [("Kowane fakitin biskit ya kai $0.10", "Kowane biskit ya kai $0.10")],
    "mgsm-153": [("Dave ya siyo katon soyayen french fries", "Dave ya siyo babban fakitin soyayyen dankali"),
                 ("wani mayunwacin tsuntsun seagull", "wani tsuntsun teku mai jin yunwa"),
                 ("Lokacin da tsuntsun seagull din ya sauka, sai ya zubar da rabin", "Lokacin da tsuntsun tekun ya sauka, sai ya lankwame rabin"),
                 ("Tururuwai kuma sun ɗauki ragowar french fries din, suka bar biyar a baya. French fries nawa",
                  "Tururuwai kuma sun ɗauke guda ɗaya ta ƙarshe, suka bar guda biyar a baya. Soyayyen dankali nawa")],
    "mgsm-154": [("yana da darasi na awanni biyu a kowace rana", "yana da darussa biyu na awanni biyu-biyu a kowace rana")],
    "mgsm-155": [("Bill yana gasa rolls 300", "Bill yana gasa nadin burodi 300")],
    "mgsm-156": [("ayaba nawa kenan ya bukata a watannin 2 na baya?", "ayaba nawa yake bukatar yin oda domin su isa tsawon watanni 2?")],
    "mgsm-157": [("don haka ta fara gudu zuwa baya kimanin yadi 40", "don haka ta fara gudu zuwa layin yadi 40 sannan ta dawo"),
                 ("Nawa ne nisan da wanda yayi nasara ya bawa wanda yayi rashin nasara?",
                  "Yadi nawa ne wanda ya yi nasara ya gudu fiye da wanda ya yi rashin nasara?")],
    "mgsm-158": [("Ya sayi fensir guda 4", "Ya sayi alƙalami guda 4")],
    "mgsm-163": [("cikin daki, akwai", "A cikin daki, akwai"),
                 ("da sifofi guda 3, da 'yar tsana. Kudin yar tsana ya kai kimanin adadi 3 sannan jar mota daya ta kai $4. "
                  "Nawa ne darajar duk kayan wasan yaran, idan adadin su dala $5 ne?",
                  "da 'yan tsana na jarumai guda 3, da 'yar tsana. Kudin 'yar tsanar ya kai na 'yan tsana na jarumai 3, sannan jar mota daya ta kai $4. "
                  "Nawa ne darajar duk kayan wasan yaran, idan ɗan tsana na jarumi ɗaya ya kai $5?")],
    "mgsm-164": [("za ta iya yin ƴan sa'o'i 3 na aikin mai zaman kansa, ta kuma rasa $35 a duk sa'a cikin kuɗin shiga da ta rasa",
                  "za ta rasa sa'o'i 3 na aikinta mai zaman kansa, ta kuma rasa kuɗin shiga na $35 a kowace sa'a"),
                 ("Nawa za ta samu idan ta dauki", "Nawa ne ƙarin kuɗin da za ta samu idan ta dauki")],
    "mgsm-170": [("jaket ɗin da farashin hula ya ninka sau uku", "jaket wanda farashinsa ya ninka na hular sau uku")],
    "mgsm-182": [("Shekaru biyu da suka wuce Mark ya girmi Jan da shekaru 5 fiye da rabin nasa.",
                  "Shekaru biyu da suka wuce, Mark ya girmi rabin shekarun Jan da shekaru 5.")],
    "mgsm-183": [("a tseren mita 4 da 400", "a tseren 4 × mita 400"),
                 ("zai yi gudun dakika 3 fiye da wanda ya gabata", "zai fi wanda ya gabace shi sauri da dakika 3"),
                 ("adadin daƙiƙu nawa ne ƙungiyar da ta yi nasara zata samu?", "da daƙiƙu nawa ƙungiyar da ta fi sauri za ta yi nasara?")],
    "mgsm-184": "Jerry yana jefa ɗan lido mai fuska shida. Da kaso nawa (a bayyana a matsayin kaso cikin ɗari) yiwuwar ya jefa lambar "
                "da ta fi 3 ta fi yiwuwar ya jefa lambobi biyu masu rabuwa da biyu a jere?",
    "mgsm-186": [("a kashi daban daban kuma ana ba kowane bera guntattakin karmami",
                  "a rukunoni daidai da juna kuma ana ba kowane bera guntun karmami guda 6")],
    "mgsm-187": [("Mandy yana bin Benedict $100.", "Benedict yana bin Mandy bashin $100.")],
    "mgsm-189": [("akan tikiti 3 ga kudin mota", "akan tikiti 3 na shiga bikin baje-koli"),
                 ("Sun kuma kashe $4.50 akan abinci kasa da na tikiti.", "Sun kuma kashe kuɗi akan abinci wanda ya gaza na tikitin da $4.50."),
                 ("Haka kuma sun yi tafiye-tafiye daban-daban guda 2", "Haka kuma sun hau wasannin hawa daban-daban guda 2")],
    "mgsm-190": [("peach na 3 hours", "peach na sa'o'i 3")],
    "mgsm-193": [("tsuntsun flamingos na robobi nawa ne suka fita fiye da fararen?",
                  "tsuntsayen flamingos na robobi masu ruwan hoda nawa ne suka fi fararen yawa?")],
    "mgsm-195": [("ya kai farashin  fensir a hadashi da kilina.  Farashin fensir shine $1.20 ita kuma $0.30.",
                  "ya kai farashin fensir da magogi idan an haɗa su. Farashin fensir shine $1.20, magogi kuma $0.30.")],
    "mgsm-196": [("Pounds 200 na karas", "Fam 200 na karas"), ("pounds 2 na karas", "fam 2 na karas"),
                 ("Pounds nawa ne na karas", "Fam nawa ne na karas")],
    "mgsm-200": [("sannan yana samun guga 6 duk rana", "sannan yana samun guga 6 a kowace yamma")],
    "mgsm-202": [("Kowace kadada tana samar", "Kowace eka tana samar")],
    "mgsm-206": [("zai rika hawa babur sau 2", "zai rika hawa keken sau 2")],
    "mgsm-208": [("Talatu kuma ta je", "Ranar Talata kuma ta je")],
    "mgsm-209": [("sun kai $1200 kasa da rabin farashin farantai rabin dozin da kudin su ya kai $6000 kowanne. lissafa jimlar kuɗin siyan kowane kofi.",
                  "sun kai $1200 kasa da jimillar farashin farantai rabin dozin da ake sayar da kowanne akan $6000. Lissafa kuɗin siyan kowane kofi.")],
    "mgsm-211": [("kaji nawa yake dasu?", "jajayen kaji nawa yake dasu?")],
    "mgsm-212": [("wanda tsawon sa yafi fadin sa da mil 1.5 mai murabba'in mil  6.",
                  "wanda yake da siffar murabba'i mai tsawo, faɗinsa mil 1.5 tsawonsa kuma mil 6.")],
    "mgsm-213": [("Idan jimillar kwastomomin a rana ta uku sun kai 500", "Idan jimillar kwastomomin zuwa rana ta uku ta kai 500")],
    "mgsm-219": [("Yuri ya samu maki 10 fiye da rabin maki kamar yadda Naomi da Brianna suka samu maki 17 fiye da Naomi.",
                  "Yuri ya samu maki 10 fiye da rabin makin Naomi, ita kuma Brianna ta samu maki 17 fiye da Naomi.")],
    "mgsm-223": [("sannan ya kashe kashi uku na wannan adadin akan talla har tsawon shekara guda",
                  "sannan ya kashe sulusin wannan adadin akan talla a wata shekarar")],
    "mgsm-226": [("katin da aka zaɓa ba zai zama nau'in ruwa ba?", "katin da aka zaɓa ba tare da tsari ba zai zama nau'in ruwa?")],
    "mgsm-227": [("Chadi ta ba da umarnin burrito-your- own na abincin rana.",
                  "Chad ya yi odar burrito wanda zai zaɓi abin da za a saka a ciki da kansa, domin abincin rana."),
                 ("wanda yake amfani dashi wajen dubawa", "wanda yake amfani dashi wajen biya")],
    "mgsm-232": [("ya sami rabin na adadin kwari in an hada yawan tururuwa a gonar", "ya ga ƙwari waɗanda yawansu rabin na tururuwan da ke gonar ne")],
    "mgsm-233": [("Akwai tattabaru 36", "Akwai fengwin 36"), ("Wani kshi daya uku kuma", "Wani kashi ɗaya bisa uku kuma"),
                 ("Tattabaru nawa ne suka rage", "Fengwin nawa ne suka rage")],
    "mgsm-234": [("Idan vine zai iya samar da tumatir 3 a mako guda nawa yake bukata?",
                  "Idan tsiron tumatir ɗaya zai iya samar da tumatir 3 a mako, tsirrai nawa yake bukata?")],
    "mgsm-240": "James yana da alewa 6 fiye da ta Robert. John yana da alewa ninki biyun ta Robert. "
                "Idan John yana da alewa 54, alewa nawa John yake da su fiye da James?",
    "mgsm-242": [("Yana bada amsa a cikin mutuntawa.", "Shi ma yana mayar musu da wasiƙu irin nasu."), ("Hour nawa", "Awa nawa")],
    "mgsm-244": "Griffin yana da soyayyen dankali guda 24, amma Kyle ya ɗauki 5 daga ciki. Billy ya ɗauki ninki biyu na abin da Kyle ya ɗauka. "
                "Ginger ta ba Griffin ɗan dintsi na soyayyen dankalinta, sannan Colby ya ɗauki daga wurin Griffin adadin da ya gaza na Kyle da 3. "
                "Idan a ƙarshe Griffin yana da soyayyen dankali 27, guda nawa Ginger ta ba Griffin?",
    "mgsm-248": [("nauyin kilo 50. buhu daya na albasa ya kai $1.50.", "nauyin fam 50. Fam ɗaya na albasa ya kai $1.50.")],
    "mgsm-249": [("adadin calories 200, ƙarin adadin calories nawa", "kalori 200, ƙarin kalori nawa")],
}

# id -> (question, cot): all 8 demos rewritten with the prefixes the other languages use
FEWSHOT_FIXES = {
    "mgsm-train-0": ("Tambaya: Roger yana da kwallayan tanis guda 5. Ya ƙara siyan katan 2 na kwallayan tanis. Kowanne katan yana da "
                     "kwallayan tanis 3. Kwallayan tanis guda nawa yake da su yanzu?",
                     "Amsa mataki-mataki: Roger ya fara da kwallo 5. Katan 2 na kwallayan tanis 3 kowanne kwallayan tanis 6 ne. "
                     "5 + 6 = 11. Amsar ita ce 11."),
    "mgsm-train-1": ("Tambaya: Akwai na'ura mai kwakwalwa guda tara a dakin na'ura mai kwakwalwa. An ƙara saka na'ura guda biyar a "
                     "kowace rana, daga ranar Litinin zuwa Alhamis. Na'urori nawa ne a dakin na'ura mai kwakwalwa yanzu?",
                     "Amsa mataki-mataki: Akwai kwanaki 4 daga Litinin zuwa Alhamis. An kara kwamfutoci 5 kowacce rana. Wannan yana "
                     "nufin gabaɗaya 4 * 5 = 20 kwamfutocin da aka ƙara. Akwai kwamfutoci 9 daga farko, to yanzu akwai kwamfutoci "
                     "9 + 20 = 29. Amsar ita ce 29."),
    "mgsm-train-2": ("Tambaya: Leah na da cakulan 32, 'yar uwarta kuma na da 42. Idan sun ci 35, guda nawa ne suka rage musu gaba ɗaya?",
                     "Amsa mataki-mataki: Leah na da cakulan 32, kuma 'yar'uwar Leah tana da 42. Hakan na nufin akwai 32 + 42 = 74 "
                     "cakulan. Sun ci 35. Don haka gabaɗaya har yanzu suna da 74 - 35 = 39 cakulan. Amsar ita ce 39."),
    "mgsm-train-3": ("Tambaya: Shawn na da kayan wasa biyar. Da Kirsimeti ya samu kayan wasa biyu-biyu daga wajen mamarsa da babansa. "
                     "Kayan wasa nawa ne yake da su yanzu?",
                     "Amsa mataki-mataki: Yana da kayan wasa 5. Ya samu 2 daga wurin mamarsa, bayan haka yana da 5 + 2 = 7 kayan wasa. "
                     "Sannan ya sami karin 2 daga wurin babansa, duka yana da 7 + 2 = 9 kayan wasa. Amsar ita ce 9."),
    "mgsm-train-4": ("Tambaya: Michael na da ƙwallon golf 58. Ranar Talata ya batar da ƙwallon golf 23. Ranar Laraba ya sake batar da "
                     "guda 2. Ƙwallon golf guda nawa yake da su a karshen ranar Laraba?",
                     "Amsa mataki-mataki: Michael ya fara da ƙwallan golf 58 kuma ya rasa 23, don haka yana da 58 - 23 = 35. Bayan ya "
                     "sake rasa 2, yana da 35 - 2 = 33 ƙwallaye yanzu. Amsar ita ce 33."),
    "mgsm-train-5": ("Tambaya: Olivia na da $23. Ta sayi burodin bagel biyar akan $3 kowanne. Kuɗi nawa ya rage mata?",
                     "Amsa mataki-mataki: Burodin bagel 5 akan $3 kowanne ya kamata ya kai 5 * 3 = dala 15. Olivia tana da $23 daga "
                     "farko, don haka yanzu tana da 23 - 15 = dala 8 ya rage. Amsar ita ce 8."),
    "mgsm-train-6": ("Tambaya: Jason na da alawar tsinke 20. Ya ba Denny wasu daga cikin alawar tsinken. Yanzu Jason yana da alawar "
                     "tsinke 12. Alawar tsinke nawa Jason ya ba Denny?",
                     "Amsa mataki-mataki: Jason ya fara da alawar tsinke 20, amma yanzu yana da 12 kawai, don haka ya ba Denny "
                     "20 - 12 = 8 alawar tsinke. Amsar ita ce 8."),
    "mgsm-train-7": ("Tambaya: Idan akwai motoci 3 a wajen ajiye motoci kuma motoci 2 suka ƙara zuwa, motoci nawa ne a wajen ajiye motocin?",
                     "Amsa mataki-mataki: Akwai motoci 3 daga farko, 2 sun ƙara zuwa, don haka yanzu ya kamata a sami 3 + 2 = 5 motoci. "
                     "Amsar ita ce 5."),
}


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def fix_question(orig, fix):
    if isinstance(fix, str):
        return fix
    q = orig
    for old, new in fix:
        assert old in q, f"not found: {old!r}"
        q = q.replace(old, new)
    return q


p = argparse.ArgumentParser()
p.add_argument("--dir", default="data/test/mgsm")
args = p.parse_args()
d = Path(args.dir)

rows = load(d / "ha.jsonl")
for row in rows:
    if row["id"] in TEST_FIXES:
        orig = row.get("question_orig", row["question"])
        row["question"] = fix_question(orig, TEST_FIXES[row["id"]])
        row["question_orig"] = orig
assert {r["id"] for r in rows} >= TEST_FIXES.keys()
save(d / "ha.jsonl", rows)

demos = load(d / "ha.fewshot.jsonl")
for row in demos:
    if row["id"] in FEWSHOT_FIXES:
        row["question_orig"] = row.get("question_orig", row["question"])
        row["cot_orig"] = row.get("cot_orig", row["cot"])
        row["question"], row["cot"] = FEWSHOT_FIXES[row["id"]]
        assert row["cot"].endswith(f"Amsar ita ce {row['answer']}."), row["id"]
save(d / "ha.fewshot.jsonl", demos)

print(f"fixed {len(TEST_FIXES)} test problems and {len(FEWSHOT_FIXES)} few-shot demos in {d}")
