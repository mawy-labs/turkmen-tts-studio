#!/usr/bin/env python3
"""Build emotion-tagged, diphone-balanced Turkmen TTS reading prompt packs.

Combines:
  1. Fixed daily calibration line (Day 1 vs Day N acoustic consistency).
  2. Curated expressive conversational, assistant, phonetic & long-vowel prompts
     across 5 styles (warm, cheerful, empathetic, serious, surprised).
  3. Cleaned emotional sentences mined from turkmen_emotions.jsonl.
  4. Greedy character-trigram-selected clean sentences from common_voice_27.jsonl.

Outputs:
  prompts/master_prompts.jsonl   (full multi-batch corpus)
  prompts/batch_01.jsonl         (first 500 prompts — front-loaded for style & phoneme balance)
  prompts/batch_02.jsonl ...     (remaining 500-prompt batches)
  prompts/summary.json           (coverage & distribution stats)
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPTS_DIR = ROOT / "prompts"

CV_PATH = Path(os.environ.get("TTS_CV_MANIFEST", str(ROOT / "data" / "common_voice_27.jsonl")))
EMO_PATH = Path(os.environ.get("TTS_EMO_MANIFEST", str(ROOT / "data" / "turkmen_emotions.jsonl")))

STYLES = {
    "warm": {
        "style_id": 0,
        "label": "Warm / Conversational",
        "hint": "Dost bilen gürleşýän ýaly — ýyly, tebigy, rahat äheňde.",
    },
    "cheerful": {
        "style_id": 1,
        "label": "Cheerful / Upbeat",
        "hint": "Begençli, janly, ýylgyryp — energiýaly äheňde.",
    },
    "empathetic": {
        "style_id": 2,
        "label": "Empathetic / Soft",
        "hint": "Ýumşak, mylaýym, goldaýjy we biraz haýalrak äheňde.",
    },
    "serious": {
        "style_id": 3,
        "label": "Serious / Firm",
        "hint": "Çynlakaý, ynamly, aýdyň we anyk — duýduryş ýa-da möhüm maglumat ýaly.",
    },
    "surprised": {
        "style_id": 4,
        "label": "Surprised / Curious",
        "hint": "Geň galyp, bilesigelijilik ýa-da degişme bilen — janly intonasiýada.",
    },
}

CALIBRATION_PROMPT = {
    "id": "cal_0001",
    "batch": 0,
    "style": "warm",
    "style_id": 0,
    "category": "calibration",
    "hint": "Her gün ýazga başlamazdan öň şol bir kadaly sesde okaň (kalibrasiýa).",
    "text": "Salam, men şu gün täze ses ýazgysyny başlaýaryn, howa arassa we otagymyz asuda.",
    "source": "calibration",
}

# Hand-crafted natural Turkmen prompts covering:
# - Conversational assistant speech (warm)
# - Long-vowel contrasts (da:g/dagyň, ba:g, a:t/adyň, baş/başyna, ýa:z, i:nmek, ga:r, o:t, su:w, gü:n, ýa:nyna)
# - Numbers, dates, clock times, modern tech/loanwords
# - Expressive styles (cheerful, empathetic, serious, surprised)
CURATED_PROMPTS: list[tuple[str, str, str]] = [
    # --- WARM / CONVERSATIONAL & ASSISTANT (45) ---
    ("warm", "assistant", "Salam! Gowumy? Şu gün saňa nähili kömek edip bilerin?"),
    ("warm", "assistant", "Bolýar, düşündim — häzir muny çaltjak barlap, saňa aýdaýyn."),
    ("warm", "assistant", "Garaşyp dur, bir sekuntda taýýar bolýar."),
    ("warm", "assistant", "Hawa, şeýle etsek has amatly hem-de has çalt bolar."),
    ("warm", "assistant", "Eger isleseň, muny iki bölege bölüp, ýuwaş-ýuwaşdan işläli."),
    ("warm", "assistant", "Bu meselede alada etme, ädimme-ädim çözüp bileris."),
    ("warm", "assistant", "Ilki bilen esasy zady anyklaly, soňra jikme-jik serederis."),
    ("warm", "assistant", "Gowy sorag! Gel, ony sada mysal bilen düşündireýin."),
    ("warm", "assistant", "Men seniň hatyňy okadym, ýöne bir zatda kiçijik anyklama gerek."),
    ("warm", "assistant", "Şu teksti gysgaldyp bereýinmi ýa-da doly görnüşinde galdyraýynmy?"),
    ("warm", "assistant", "Sag bol, habar bereniň üçin! Başga kömek gerek bolsa aýdaý."),
    ("warm", "assistant", "Ýatlatmany ertir sagat dokuz ýaryma goýdum, wagtynda duýduraryn."),
    ("warm", "assistant", "Häzir daşarda howa biraz salkyn, ýöne ýagyş ýagjak däl öýdýän."),
    ("warm", "assistant", "Bu faýl eýýäm ýatda saklandy, isleseň häzir açyp görüp bilersiň."),
    ("warm", "assistant", "Seniň aýdan pikiriň örän ýerlikli, men hem şony teklip etjekdim."),
    ("warm", "assistant", "Geliň, bu günki meýilnamamyzy gysgaça gözden geçireliň."),
    ("warm", "assistant", "Aýdaly, ertir irden ýola çykýarys — şonda näçe sagat gerek bolar?"),
    ("warm", "assistant", "Hawa-da, käwagt şeýle ownuk säwlikler bolup durýar, zyýany ýok."),
    ("warm", "assistant", "Örän aňsat: düwmäni basýarsyň-da, bäş sekunt garaşýarsyň."),
    ("warm", "assistant", "Onda şeýle ylalaşaly: sen teksti ugrat, men ony derrew düzedeýin."),
    ("warm", "assistant", "Şu gün agşam boş wagtyň barmy? Birnäçe möhüm zady maslahatlaşaly."),
    ("warm", "assistant", "Men häzir internetden täze maglumatlary gözläp tapdym."),
    ("warm", "assistant", "Eger sesiň biraz pes bolsa, mikrofony bir azajyk ýakynlaşdyraý."),
    ("warm", "assistant", "Bu terjime has tebigy eşidilýär, öňküsinden has gowy çykdy."),
    ("warm", "assistant", "Ýene bir gezek gaýtalap göräý, soňky söz biraz gysga eşidildi."),
    ("warm", "assistant", "Şäheriň merkezinde şu wagt ýollar biraz dyknyşykly bolup biler."),
    ("warm", "assistant", "Kofe içip biraz dynç al, ondan soň täzeden dowam edersiň."),
    ("warm", "assistant", "Men saňa üç sany wariant taýýarladym, haýsysy göwnüňe ýaraýar?"),
    ("warm", "assistant", "Täze programmany gurmak üçin bary-ýogy iki minut wagt gerek."),
    ("warm", "assistant", "Şu sözlemi biraz has janly okasak, diňleýjä has ýakymly bolar."),
    # --- PHONETIC & LONG-VOWEL CONTRASTS (warm, 25) ---
    ("warm", "phonetic", "Dagyň başyna çykanymyzda, bütin jülge aýa ýaly görünýärdi."),
    ("warm", "phonetic", "Dagdan inip gelýän çeşmäniň suwy buz ýaly salkyndy."),
    ("warm", "phonetic", "Bagyň içinde gülän agaçlar baharyň gelendigini buşlaýardy."),
    ("warm", "phonetic", "Atyň ady näme? Ol ýyndam at obada hemmä tanyşdy."),
    ("warm", "phonetic", "Sen onuň ýanyna baryp, bolan ýagdaýy açyk aýdyp ber."),
    ("warm", "phonetic", "Ýaz paslynda ýazylan goşgular adamyň göwnüni göterýär."),
    ("warm", "phonetic", "Garyň aşagyndan çykýan ilkinji otlar ýaşaýşyň nyşanydyr."),
    ("warm", "phonetic", "Oduň ýanynda oturyp, köne gürrüňleri ýatlamak örän ýakymly."),
    ("warm", "phonetic", "Başymyza gelen bu işden köp tejribe topladyk, başyň dik bolsun."),
    ("warm", "phonetic", "Ol ýokardan aşak inipdir we biziň ýanymyzda biraz oturdy."),
    ("warm", "phonetic", "Daň atanda garly daglar güneşiň ilkinji şöhlesinde öwüşgin atýar."),
    ("warm", "phonetic", "Aýdyň gijede asmandaky ýyldyzlary sanap gutaryp bolmaýar."),
    ("warm", "phonetic", "Bizde bu gün täze taslama boýunça uly taýýarlyk işleri barýar."),
    ("warm", "phonetic", "Günüň dowamynda öýde hemme zat tertipli we arassa saklandy."),
    ("warm", "phonetic", "Öýüň töründe goýlan dutaryň owazy uzaklardan hem eşidilýärdi."),
    ("warm", "phonetic", "Üçünji gatdaky otagda täze kompýuter we mikrofon oturdyldy."),
    ("warm", "phonetic", "Žurnalist şäherde geçirilen çäre barada gysgaça habar taýýarlady."),
    ("warm", "phonetic", "Çagalaryň gülküsi howlyny dolduryp, goňşularyň hem göwnüni açdy."),
    ("warm", "phonetic", "Şol günüň ertesi biziň dostumyz uzak ýoldan sag-aman dolandy."),
    ("warm", "phonetic", "Suwuň sesi, guşlaryň saýramagy we salkyn şemal adama rahatlyk berýär."),
    # --- NUMBERS, TIMES & MODERN TECH (warm, 15) ---
    ("warm", "numbers", "Häzir sagat on ýedi on bäş, ýygnak bolsa on sekiz nol-nolda başlanýar."),
    ("warm", "numbers", "Iki müň ýigrimi altynjy ýylyň dekabr aýynyň ýigrimisi."),
    ("warm", "numbers", "Bu enjamyň bahasy üç ýüz elli ýewro, eltip bermek bolsa mugt."),
    ("warm", "numbers", "Ýüz göterim taýýar bolmasa-da, segsen bäş göterimi eýýäm işläp dur."),
    ("warm", "numbers", "Telefon belgiňizi ýene bir gezek haýalrak aýdyp bilersiňizmi?"),
    ("warm", "numbers", "Birinji tapgyrda bäş ýüz sözlem, ikinji tapgyrda bolsa müň sözlem ýazarys."),
    ("warm", "numbers", "Serwer häzir kadaly işleýär, hiç hili näsazlyk ýa-da gijikme ýok."),
    ("warm", "numbers", "Smartfondaky täze programma ses bilen dolandyrmaga mümkinçilik berýär."),
    ("warm", "numbers", "Brauzeri täzeläp gör, şondan soň sahypa has çalt açylar."),
    ("warm", "numbers", "Internet tizligi sekuntda ýüz megabitden ýokary bolup dur."),
    ("warm", "numbers", "Dizaýn gaty arassa we häzirki zaman stilinde ýasalypdyr."),
    ("warm", "numbers", "Kyrk bäş minutlyk arakesmeden soň ikinji bölüm başlanar."),
    ("warm", "numbers", "Ýedi günden soň täze wersiýany synagdan geçirip bileris."),
    ("warm", "numbers", "Iki müň bäş ýüz sany arassa ýazgy biziň modelimize uly güýç berer."),
    ("warm", "numbers", "Skaner resminamany bäş sekuntda okap, PDF görnüşinde saklady."),

    # --- CHEERFUL / UPBEAT (25) ---
    ("cheerful", "expressive", "Tüweleme! Ahyry şowly çykdy, edil isleýşimiz ýaly boldy!"),
    ("cheerful", "expressive", "Örän gowy habar! Seni tüýs ýürekden gutlaýaryn!"),
    ("cheerful", "expressive", "Gördüňmi? Azajyk sabyr etdik welin, netijesi ajaýyp boldy!"),
    ("cheerful", "expressive", "Berekella! Bu gezek sesiň hasam dury we tebigy çykdy!"),
    ("cheerful", "expressive", "Şu gün hakykatdanam gaty öndümli işledik, keýpim kök!"),
    ("cheerful", "expressive", "Gel, muny belläli! Şeýle uly ädimi her gün ädip bolmaýar!"),
    ("cheerful", "expressive", "Ajaýyp pikir! Şuny häziriň özünde synap göreli!"),
    ("cheerful", "expressive", "Sen muny başardyň! Ilkinji synanyşykdan şeýle netije görmek hezil!"),
    ("cheerful", "expressive", "Ertiriň haýyrly bolsun! Şu gün gaty gowy gün boljak ýaly!"),
    ("cheerful", "expressive", "Wah, nähili owadan saz! Muny gaýta-gaýta diňläsim gelýär!"),
    ("cheerful", "expressive", "Gaty şat boldum, dostum! Ýoluň ak, işiň rowaç bolsun!"),
    ("cheerful", "expressive", "Hemme synaglar ýüz göterim geçdi — birje-de ýalňyşlyk ýok!"),
    ("cheerful", "expressive", "Ine, şu hakyky türkmen sesi boldy! Eşitmäge gaty ýakymly!"),
    ("cheerful", "expressive", "Hoş geldiňiz! Sizi görmek biziň üçin uly şatlyk!"),
    ("cheerful", "expressive", "Dagyň başyndan şeýle ajaýyp görnüş açylýar, gözüň doýmaýar!"),
    ("cheerful", "expressive", "Ýaz geldi, gün gyzdy, daşarda gezelenç etmek gaty hezil!"),
    ("cheerful", "expressive", "Täze albomyň gaty üstünlikli bolsun, uly höwes bilen garaşýaryn!"),
    ("cheerful", "expressive", "Beýle çalt çözülerin öýtmändim — tüýs göwnümizden turdy!"),
    ("cheerful", "expressive", "Sag bol-a! Seniň maslahatyň derrew kömek etdi!"),
    ("cheerful", "expressive", "Bägüller açylypdyr, howlyň içi şeýle hoşboý ysly bolupdyr!"),
    ("cheerful", "expressive", "Şu hepde meýilleşdiren işlerimiziň hemmesini wagtyndan öň gutardyk!"),
    ("cheerful", "expressive", "Eý, berekella! Indiki tapgyr mundanam gyzykly bolar!"),
    ("cheerful", "expressive", "Gülki we gowy keýp islendik kyn işi ýeňilleşdirýär!"),
    ("cheerful", "expressive", "Täze ýylyňyz gutly bolsun, öýüňizden bereket hiç wagt eksilmesin!"),
    ("cheerful", "expressive", "Uly üstünlik! Indi muny adamlara görkezmäge doly taýýarys!"),

    # --- EMPATHETIC / SOFT / SUPPORTIVE (25) ---
    ("empathetic", "expressive", "Gynansagam, bu gezek beýle bolupdyr... Ýöne gaýgy etme, hökman çözgüt taparys."),
    ("empathetic", "expressive", "Seniň näme üçin ýadandygyňa doly düşünýärin, biraz dynç almak gerek."),
    ("empathetic", "expressive", "Bagyşla, bu meniň säwligim boldy — häzir şony derrew düzedeýin."),
    ("empathetic", "expressive", "Alada etme, ýeke dälsiň; men şu ýerde, bilelikde çykalga taparys."),
    ("empathetic", "expressive", "Käwagt hemme zat birden üýşüp gidýär, şonda howlukman dem almak has dogry."),
    ("empathetic", "expressive", "Bu habary eşidip meniň hem göwnüm bozuldy, tizräk gowulaşmagyny dileýärin."),
    ("empathetic", "expressive", "Özüňi beýle köp günäkärleme, her kim şeýle ýagdaýda ýalňyşyp biler."),
    ("empathetic", "expressive", "Ýuwaş-ýuwaşdan bolar, bu gün bolmasa ertir hökman başa barar."),
    ("empathetic", "expressive", "Seniň üçin näçe möhümdigini bilýärin, şonuň üçin ünsli seredeli."),
    ("empathetic", "expressive", "Gaty ýadaw eşidilýärsiň — isleseň galanyny ertire goýaly."),
    ("empathetic", "expressive", "Hawa, kyn gün bolupdyr... Gel, ilki biraz köşeşeli, soň pikirleneli."),
    ("empathetic", "expressive", "Eger göwnüňe degen bolsam, tüýs ýürekden ötünç soraýaryn."),
    ("empathetic", "expressive", "Garaňky gijäniň soňy hökman ýagty daň bolýar, umydyňy üzme."),
    ("empathetic", "expressive", "Sen elinden gelenini etdiň, galany wagta bagly."),
    ("empathetic", "expressive", "Ýagdaýyňy düşündireniň üçin sag bol, indi has seresap çemeleşerin."),
    ("empathetic", "expressive", "Gijäň rahat bolsun, gowy uklap dynjyňy al."),
    ("empathetic", "expressive", "Ol günleri ýatlamak aňsat däl, ýöne wagt hemme ýarany bejerýär."),
    ("empathetic", "expressive", "Özüňe gowy seret, saglyk ähli zatdan ileri."),
    ("empathetic", "expressive", "Gynanma, bu ýitgi däl — geljek üçin gymmatly sapak boldy."),
    ("empathetic", "expressive", "Haçan gürleşesiň gelse, çekinmän ýazaý, men diňlemäge taýýar."),
    ("empathetic", "expressive", "Şeýle pursatlarda sabyrly bolmak kyn, ýöne sen hökman başyndan aşarsyň."),
    ("empathetic", "expressive", "Ähli zat ýuwaş-ýuwaşdan öz ýerine düşer, diňe biraz wagt gerek."),
    ("empathetic", "expressive", "Agyr sözleri ýüregiňe ýakyn alma, hakykat wagty gelende ýüze çykar."),
    ("empathetic", "expressive", "Bagyşlaň, garaşdyranym üçin ötünç soraýaryn."),
    ("empathetic", "expressive", "Seni goldaýaryn, näme karar kabul etseňem ýanyňda bolaryn."),

    # --- SERIOUS / FIRM / URGENT (20) ---
    ("serious", "expressive", "Üns beriň: bu ädimi ýerine ýetirmezden öň hökman ätiýaçlyk nusga saklaň."),
    ("serious", "expressive", "Bu gizlin maglumatdyr — parolyňyzy hiç kime bermäň we paýlaşmaň."),
    ("serious", "expressive", "Karar kabul etmezden öň ähli faktlary doly barlamak zerur."),
    ("serious", "expressive", "Eger şu ýalňyşlyk häzir düzedilmese, soň has uly kynçylyk döreder."),
    ("serious", "expressive", "Wagt az galdy, şonuň üçin diňe iň möhüm işlere ünsüňi jemle."),
    ("serious", "expressive", "Ýol hereketiniň kadalaryny bozmak howply netijelere getirip biler."),
    ("serious", "expressive", "Bu şertnamanyň her bir bendini üns bilen okap çykmaly."),
    ("serious", "expressive", "Ulgamda näsazlyk ýüze çykdy; täzeden başlatmazdan öň loglary barlaň."),
    ("serious", "expressive", "Hiç hili şübheli baglanyşyga basmaň we näbelli faýllary açmaň."),
    ("serious", "expressive", "Hakykaty aýtmak käwagt kyn bolsa-da, ýalan sözlemekden has dogry."),
    ("serious", "expressive", "Bu meseläni ertire goýup bolmaz, şu gün hökman çözmeli."),
    ("serious", "expressive", "Düzgün hemmeler üçin deň bolmaly, hiç kime artykmaçlyk berilmeýär."),
    ("serious", "expressive", "Sesiň hili gowy bolmasa, model hiç wagt arassa öwrenip bilmez."),
    ("serious", "expressive", "Töleg amaly tassyklanmady — bank kartyňyzyň maglumatlaryny barlaň."),
    ("serious", "expressive", "Bu işde howlukmaçlyk däl-de, takyklyk we tertip esasy orunda durýar."),
    ("serious", "expressive", "Howpsuzlyk üçin hasabyňyzda iki basgançakly goragy açyň."),
    ("serious", "expressive", "Aýdylan söze eýe çykmak adamyň iň esasy borjudyr."),
    ("serious", "expressive", "Netijeler görkezýär: öňki usul ýeterlik däl, täze çemeleşme gerek."),
    ("serious", "expressive", "Batareýa bäş göterimden aşak düşdi, enjamy derrew zarýada goýuň."),
    ("serious", "expressive", "Diňe takyk ölçeglere we barlanan maglumatlara daýanmalydyrys."),

    # --- SURPRISED / CURIOUS / PLAYFUL (20) ---
    ("surprised", "expressive", "Dogrudanmy?! Men asla beýle bolar öýtmändim!"),
    ("surprised", "expressive", "Waý, seriňi! Bu hakykatdanam şeýle çalt işledimi?!"),
    ("surprised", "expressive", "Garaş-la, şony täzeden aýt — men dogry eşitdimmi?!"),
    ("surprised", "expressive", "Geň zat! Ýaňy işlemedik kod birden nädip işläp başladyka?"),
    ("surprised", "expressive", "Eý, bu näme beýle?! Öň muny hiç ýerde görmändim!"),
    ("surprised", "expressive", "Çyndanammy? Bary-ýogy bir sagatda şonça işi gutardyňmy?!"),
    ("surprised", "expressive", "O nädip bolýar? Gel, şony ýakyndan barlap göreli!"),
    ("surprised", "expressive", "Ýok-la! Olar hakykatdanam şol täze usuly ulanypdyrlarmy?"),
    ("surprised", "expressive", "Toba! Bir kiçijik harpyň üýtgemegi bütin sesi üýtgetdi!"),
    ("surprised", "expressive", "Haýran galaýmaly! Dagyň aňyrsynda şeýle owadan köl bar eken!"),
    ("surprised", "expressive", "Ýeri, onsoň näme boldy? Dowamyny tizräk aýtsana!"),
    ("surprised", "expressive", "Bu täze mikrofon şeýle arassa ýazýarmy?! Eşidip haýran galdym!"),
    ("surprised", "expressive", "Sözüň çynmy? Şu kiçijik model şeýle tebigy gürläp bilýärmi?!"),
    ("surprised", "expressive", "Ah, ynha nirede eken! Biz ony ýarym sagat bäri gözläp ýörüs!"),
    ("surprised", "expressive", "Gaty gyzykly! Şol aýdymyň adyny bilýäňmi, kim aýdýar ony?"),
    ("surprised", "expressive", "Waý-eý, wagt eýýäm ýary gije bolupdyr-a! Nädip geçendigini duýmandyrys!"),
    ("surprised", "expressive", "Mümkin däl! Şol köne noutbukda muny işledip bildiňmi?"),
    ("surprised", "expressive", "Beýle-de bir gabat gelme bolarmy?! Edil şol pursatda jaň etdiň!"),
    ("surprised", "expressive", "Şu sözüň iki dürli manysy barmy? Ilkinji gezek eşidýän!"),
    ("surprised", "expressive", "Öňünden duýdurman geläýdiňmi? Gaty geň galdyrdyň bizi!"),
]

# Map turkmen_emotions labels into our 5 Piper/Matcha styles
EMO_MAP = {
    "happy": "cheerful",
    "excited": "cheerful",
    "amused": "cheerful",
    "laughing": "cheerful",
    "playful": "cheerful",
    "proud": "cheerful",
    "grateful": "cheerful",
    "relieved": "cheerful",
    "sad": "empathetic",
    "soothing": "empathetic",
    "encouraging": "empathetic",
    "apologetic": "empathetic",
    "nostalgic": "empathetic",
    "affectionate": "empathetic",
    "calm": "empathetic",
    "guilty": "empathetic",
    "disappointed": "empathetic",
    "angry": "serious",
    "assertive": "serious",
    "frustrated": "serious",
    "dramatic": "serious",
    "surprised": "surprised",
    "confused": "surprised",
    "curious": "surprised",
    "sarcastic": "surprised",
    "embarrassed": "surprised",
}

ALLOWED_RE = re.compile(r"^[A-Za-zÄäÖöÜüÝýŇňŞşŽžÇç\s,\.\?\!\-—–:;'\"«»„“]+$")


def clean_sentence(s: str) -> str:
    s = re.sub(r"\[[^\]]+\]", " ", s)  # strip stage tags like [gülýär]
    s = re.sub(r"\s+", " ", s).strip()
    # Normalize weird/unbalanced quotes
    if s.count("»") != s.count("«"):
        s = s.replace("«", "").replace("»", "")
    if s.count("“") != s.count("„"):
        s = s.replace("„", "").replace("“", "")
    if s.count('"') % 2 != 0:
        s = s.replace('"', "")
    s = re.sub(r"\s+([,\.\?\!:;])", r"\1", s)
    s = s.strip(" -—–:;\"'«»„“")
    return s


def is_good_tts_sentence(s: str, min_words: int = 5, max_words: int = 19) -> bool:
    if not s or len(s) < 22 or len(s) > 155:
        return False
    if s[-1] not in ".?!":
        return False
    if not s[0].isupper():
        return False
    words = s.split()
    if not (min_words <= len(words) <= max_words):
        return False
    if not ALLOWED_RE.match(s):
        return False
    # Reject lines with weird abbreviations or repeated punctuation
    if ".." in s or ",," in s or "--" in s:
        return False
    # Reject English-only or non-Turkmen noise
    if any(ch in s for ch in "qvxQVX"):
        return False
    return True


def char_trigrams(s: str) -> set[str]:
    norm = re.sub(r"[^a-zäöüýňşžç\s]", "", s.lower())
    norm = f" {norm} "
    return {norm[i : i + 3] for i in range(len(norm) - 2)}


def extract_emotion_sentences() -> list[tuple[str, str, str]]:
    if not EMO_PATH.is_file():
        return []
    seen_para = set()
    seen_sent = set()
    out: list[tuple[str, str, str]] = []
    for line in EMO_PATH.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        emo = r.get("source", {}).get("emotion", "")
        style = EMO_MAP.get(emo)
        if not style:
            continue
        para = (r.get("text") or "").strip()
        if not para or para in seen_para:
            continue
        seen_para.add(para)
        # Split paragraph into individual sentences
        parts = re.split(r"(?<=[\.\?\!])\s+", para)
        for p in parts:
            s = clean_sentence(p)
            if is_good_tts_sentence(s, min_words=5, max_words=20):
                key = s.lower()
                if key not in seen_sent:
                    seen_sent.add(key)
                    out.append((style, f"emo_{emo}", s))
    return out


def extract_cv_sentences(existing_keys: set[str], limit: int = 1600) -> list[tuple[str, str, str]]:
    if not CV_PATH.is_file():
        return []
    candidates: list[str] = []
    seen = set(existing_keys)
    for line in CV_PATH.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        s = clean_sentence(r.get("text") or "")
        if not is_good_tts_sentence(s, min_words=6, max_words=18):
            continue
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        candidates.append(s)

    # Greedy character-trigram coverage ordering so earlier batches cover maximal Turkmen phonetics!
    covered: set[str] = set()
    cand_tris = [(s, char_trigrams(s)) for s in candidates]
    selected: list[tuple[str, str, str]] = []
    used = [False] * len(cand_tris)

    target = min(limit, len(cand_tris))
    for _ in range(target):
        best_idx = -1
        best_score = -1.0
        for i, (s, tris) in enumerate(cand_tris):
            if used[i]:
                continue
            new_cnt = len(tris - covered)
            # Slight bonus for questions & commas (better prosody)
            bonus = (1.5 if "?" in s else 0.0) + (0.6 if "," in s else 0.0) + (1.0 if "!" in s else 0.0)
            score = new_cnt + bonus
            if score > best_score:
                best_score = score
                best_idx = i
        if best_idx < 0:
            break
        used[best_idx] = True
        s, tris = cand_tris[best_idx]
        covered.update(tris)
        # Assign style naturally based on punctuation/tone for CV sentences
        if s.endswith("!"):
            style = "cheerful"
        elif s.endswith("?") and len(selected) % 4 == 0:
            style = "surprised"
        else:
            style = "warm"
        selected.append((style, "cv27", s))
    return selected


def build() -> None:
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    existing_keys = {CALIBRATION_PROMPT["text"].lower()}

    curated: list[tuple[str, str, str]] = []
    for style, cat, txt in CURATED_PROMPTS:
        key = txt.lower()
        if key not in existing_keys:
            existing_keys.add(key)
            curated.append((style, cat, txt))

    emo_sents = extract_emotion_sentences()
    emo_filtered: list[tuple[str, str, str]] = []
    for style, cat, txt in emo_sents:
        key = txt.lower()
        if key not in existing_keys:
            existing_keys.add(key)
            emo_filtered.append((style, cat, txt))

    cv_sents = extract_cv_sentences(existing_keys, limit=1700)

    # Interleave Batch 1 (first 500) so every 10 lines has great variety:
    # - All curated lines (175)
    # - All clean acted emotion lines (~120-160)
    # - Top greedy-trigram Common Voice 27 lines to fill 500, then remaining in Batches 2..4
    ordered: list[tuple[str, str, str]] = []

    # Bucket curated + emo by style for smooth alternation in Batch 1
    by_style: dict[str, list[tuple[str, str, str]]] = {k: [] for k in STYLES}
    for item in curated + emo_filtered:
        by_style[item[0]].append(item)

    # Interleave pattern per 10 lines: 5 warm, 2 cheerful, 1 empathetic, 1 serious, 1 surprised
    pattern = ["warm", "warm", "cheerful", "warm", "empathetic", "warm", "serious", "warm", "cheerful", "surprised"]
    cv_idx = 0
    while any(by_style.values()):
        progressed = False
        for st in pattern:
            if by_style[st]:
                ordered.append(by_style[st].pop(0))
                progressed = True
            elif st == "warm" and cv_idx < len(cv_sents):
                ordered.append(cv_sents[cv_idx])
                cv_idx += 1
                progressed = True
        if not progressed:
            break

    # Append remaining CV sentences
    ordered.extend(cv_sents[cv_idx:])

    records = [CALIBRATION_PROMPT]
    batch_size = 500
    for idx, (style, cat, text) in enumerate(ordered, start=1):
        batch = ((idx - 1) // batch_size) + 1
        words = len(text.split())
        est_sec = round(max(2.0, words * 0.48), 1)
        st_meta = STYLES[style]
        records.append({
            "id": f"tk_{idx:05d}",
            "batch": batch,
            "style": style,
            "style_id": st_meta["style_id"],
            "category": cat,
            "hint": st_meta["hint"],
            "text": text,
            "source": "curated" if cat in {"assistant", "phonetic", "numbers", "expressive"} else cat,
            "word_count": words,
            "est_sec": est_sec,
        })

    master_path = PROMPTS_DIR / "master_prompts.jsonl"
    with master_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Write per-batch JSONL files
    batches: dict[int, list[dict]] = {}
    for rec in records:
        if rec["batch"] == 0:
            continue
        batches.setdefault(rec["batch"], []).append(rec)

    for bnum, items in sorted(batches.items()):
        bp = PROMPTS_DIR / f"batch_{bnum:02d}.jsonl"
        with bp.open("w", encoding="utf-8") as f:
            for rec in items:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Compute summary stats
    style_counts = Counter(r["style"] for r in records if r["batch"] > 0)
    b1_styles = Counter(r["style"] for r in batches.get(1, []))
    total_est_min = round(sum(r.get("est_sec", 4.0) for r in records if r["batch"] > 0) / 60.0, 1)
    all_tris = set()
    for r in records:
        all_tris.update(char_trigrams(r["text"]))

    summary = {
        "total_prompts": len(records) - 1,
        "batches": {str(k): len(v) for k, v in sorted(batches.items())},
        "style_distribution_all": dict(style_counts),
        "style_distribution_batch_01": dict(b1_styles),
        "estimated_net_speech_minutes": total_est_min,
        "unique_char_trigrams": len(all_tris),
    }
    (PROMPTS_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    build()
