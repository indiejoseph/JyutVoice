"""Colloquial reading corrections on top of ToJyutping's defaults (used by the JyutVoice Cantonese frontend and by scripts/synth_jyutvoice.py).

ToJyutping returns the literary/dictionary reading of several very common colloquial characters, and a single reading for polyphones whose reading
depends on context. This module corrects the cases below. Each fires only when the current reading is the default it was written to correct, and
`COLLOQUIAL_READINGS = False` turns everything off.

 1. TOKENS: word-level readings (HKCanCor, spoken Cantonese with manual Jyutping: >= 80% of >= 10 instances). Not included on purpose: 來 (always loi4;
    the colloquial "come" is written 嚟), context-dependent characters handled by the rules below, lazy-sound annotations, sentence-final particles.
 2. 無: ToJyutping's mou4 stays, except where the character after it (across segmentation cuts) is one of COLLOQUIAL_WU_NEXT (無咁 無得 無咗 無嘢 無話 無錢 ...,
    the negator 冇 written 無) or the word 無品 (= 冇品, COLLOQUIAL_WU_WORDS; 無印良品 stays mou4): mou5. A literary compound (LITERARY_WU) or a literary prefix (毫無 並無 ...) stays mou4 either way. Until 2026-12-08 every lone 無 that was
    not a listed literary compound was read mou5; the maintainer's blind ear check of 14 held-out tokens where that rule fired heard mou4 on 12 (無性 無邊 無功 無人機 無理
    無症狀 無以為繼 無線 無意 ...; pydips cuts these apart) and mou5 on 2 (無先例, 本無話可說), and run22 hears mou5 on 11% of the 327 tokens it changed in 20k clips.
 3. 咁 before a punctuation mark or at the end of the text: gam2 (it is the manner/sentence-final 噉; written 咁 by most people). Also 咁 at the start of a
    clause before a pronoun or discourse word (咁我哋仲可以返屋企嗎, 咁點好呢, 咁就, 咁係): gam2, the connective "then, in that case" (written 噉 in the
    zoengjyutgaai text, where it is heard gam2 89% of the time). Before an adjective or 多/大/耐 it stays gam3 (the degree word: 咁大, 咁多), and so does
    咁 before 唔 (咁唔捨得 is the degree word).
 4. 假 after 放 請 病 年 ... : gaa3 ("holiday"); otherwise gaa2 ("fake").
 5. 正 as "great" (好正, 撚正): zeng3.
 6. 咪: mai5 ("don't") before an imperative continuation (咪傻, 咪話), otherwise mai6 ("then").
 7. 到 after 睇 見 聽 搵 ...: dou2 ("managed to see/find"), unless a degree/time word follows ("until"); 呢到 / 嗰到 (typos of 呢度 / 嗰度): dou6.
 8. CONTEXT_RULES: rules learned from HKCanCor for 下 到 樣 重 年 轉 位 使 坐 (返 has its own rule, 17) (previous/next character context, purity >= 90%,
    held-out accuracy of the rule set on HKCanCor utterances: 96.5% -> 97.8% of character positions, 98% of the overrides correct).
 9. 六: luk6 where ToJyutping gives luk1 (it does inside the words 二六 and 四六, so in years such as 二零二六年 and 一九四六年; no other context of 六 differs from luk6).
 10. 爭: zaang1 (the spoken verb "compete / quarrel / owe", 爭啲 "nearly") unless it is part of a written word in LITERARY_ZANG (競爭 爭取 戰爭 ...).
    A character rule, not a word entry: the segmenter glues aspect markers on (爭緊, 爭咗) and sometimes the object before it (人爭).
11. 長 = "head, elder, to grow" (zoeng2) against "long" (coeng4). ToJyutping reads titles it has no entry for (廠長 組長 館長 縣長 團長 ...) and the words 長兄
    長高 長得 長滿 with coeng4, and a 長 that pydips cut off its neighbour (佢係長女 -> 長 | 女, 小朋友長高咗 -> 長 | 高咗) has no context at all. Rules: (a) a 長
    that ends its word (or is followed only by 們) after a unit in TITLE_UNITS: zoeng2. pydips also cuts titles in two (艙 | 長, 農場 | 長), the same way as
    "the ... is long" (呢條艇 | 長 | 五米), so a 長 cut off its unit is a title only at the end of the clause or before one of PERSON_NEXT (艙長話, 幫長好惡);
    (b) a lone 長 word before one of ZOENG2_NEXT (`^長[官子老女孫輩者幼進高大出滿兄]`): zoeng2; (c) the word entries in TOKENS. 所長 is also "what someone is good
    at" (各有所長, 發揮所長), so it is a title only at the start of a clause (我哋所長 ... too), after an institute in INSTITUTES (研究所長) or after a word matched by
    SUO_TITLE_BEFORE (副所長, 研究所所長, 呢位所長, 同所長). The true "long" words (長短 長洲 長途 長期 擅長 最長 好長 ...) are not touched, and neither are titles
    ToJyutping already reads zoeng2 (校長 市長 局長 ...): each rule fires only on the coeng4 it was written to correct.
12. 太 = "Mrs": the changed tone taai2 (ToJyutping: taai3, "too") when it ends a segmented word and follows a surname there (陳太 查太 歐陽太; SURNAMES, COMPOUND_SURNAMES).
    猶太 亞太 老太 師太 太太 are not surnames + 太, and 阿太 闊太 are already read taai2. pydips glues the adverb onto 高 and 何 (高太貴, 相煎何太急):
    TOO_AFTER keeps those taai3. When the surname is typed Jyutping (a <phoneme> tag) there is no word to look at: see opens_with_title.
13. 會 "meeting": wui2 where it is a word on its own (ToJyutping: wui5, "will") and the clause before it ends with the verb 開 "to hold": 開 | 會, 開緊 | 會,
    開咗 | 個 | 會, 開咗三個鐘會 (MEETING_VERB; 開 must start its word, so not 打開 公開 離開). Before 自動 or 令到 (WILL_NEXT: 部機一開會自動熄) it is "will"
    and stays wui5. In speech-dataset-final the speakers say wui2 for 96% of 1,017 cases of 開會. Not covered: a device switched on, named before 開
    (盞燈開咗會好光 reads wui2), and the noun without 開 (我有個會 stays wui5).
14. 會 "club or organisation": wui2 (ToJyutping: wui5) where a segmented word has 會 on the end of 體育會 or one of CLUB_NAMES (校友會 青年會 基金會 遊艇會
    獅子會 足球總會), in 家長教師會 however it is cut, and in a 球會 that pydips cut in two (個 | 球 | 會; the word 球會 is already wui2). In speech-dataset-final
    the speakers say wui2 for 87-100% of each name. pydips mostly cuts the name apart where 會 is "will" (呢啲基金 | 會 | 蝕, 地球 | 會), and those stay wui5,
    as does any of these but 體育會 and 家長教師會 before WILL_NEXT. When it glues them anyway, NOT_A_CLUB keeps "will": the Exchange Fund (外匯基金會採取), a fund
    counted with 隻 (呢隻基金會升), 踢 足球總會 "playing football always". Not covered: a name that pydips cuts apart (我哋嘅校友 | 會) stays wui5, and other
    "will" uses it glues (廣大青年會支持) read wui2.
15. 蝕 "to lose (money), to lose out, to wear away": sit6 (蝕錢 蝕咗 蝕晒 好蝕 虧蝕), where ToJyutping reads the literary sik6. sik6 stays in the written words
    for erosion in LITERARY_SIK (侵蝕 腐蝕 蛀蝕 蝕刻) and for an eclipse (ECLIPSE: 日蝕 月全蝕, where the 日 / 月 does not end a time such as 今日 or 個月, and
    what only a loss can take, LOSS_NEXT, does not follow).
16. 嗎, the question particle (你係學生嗎, 好嗎, 咁我哋仲可以返屋企嗎): maa3 (ToJyutping: maa1, the reading inside 嗎啡 "morphine"; pycantonese reads the character on its own
    maa5; the maintainer chose maa3, the spoken question-particle tone, 2026-12-03). Every 嗎 is changed except one before 啡 (嗎啡, 嗎啡針), however the segmenter cuts it.
17. 返: faan1 everywhere ("go back" 返屋企 返工, and after a verb: 提供返 畀返 睇返 攞返), faan2 only inside a literary word of LITERARY_FAAN (返回 往返 重返 遣返 返航
    返老還童 返射 返影 返港 返國 返家 ...; not 返港島 返國內), matched on the characters of the clause, so a word the segmenter cut apart (返 | 航) still counts (maintainer, 2026-12-03). ToJyutping reads
    faan2 in every word that glues 返 to a verb (提供返, 畀返); the lone word 返 is faan1 in TOKENS. Note: run22's heard tone in
    speech-dataset-final follows ToJyutping (睇返 / 講返 / 畀返 heard faan2 in 86-95%), which may be the recogniser repeating its training labels; HKCanCor's manual
    transcription has faan1 after verbs (講返).
18. 鋪 = "shop" (店鋪 商鋪 鋪頭 鋪位 間鋪 F鋪): pou3, as its variant 舖 is read, and pou2 in the shop names of POU2_SHOPS (當鋪 金鋪 雜貨鋪, as ToJyutping reads
    當舖 金舖 雜貨舖); ToJyutping reads every 鋪 pou1. pou1 stays for "to spread, to pave" and bedding: a 鋪 starting one of POU1_AFTER (鋪路 鋪設 鋪排 鋪天蓋地 鋪平 鋪滿
    鋪咗 ...) or ending one of POU1_BEFORE (床鋪 被鋪 臥鋪 打地鋪 平鋪 一鋪), across segmentation cuts (maintainer: 三樓F鋪 is pou3, 2026-12-03). In speech-dataset-final
    run22 hears the shop words pou3 (店鋪 77%, 商鋪 82%, 鋪頭 63-71%, 鋪位 73%), the spread / bedding words pou1 (鋪路 75%, 鋪設 85%, 鋪排 92%, 床鋪 97%, 被鋪 85%,
    一鋪 79%) and 當舖 / 金舖 / 雜貨舖 pou2 (83-100%); pou3 is against ToJyutping's pou1, so the recogniser is not just repeating it.
19. 房 "room": the lone word 房 is fong2 (TOKENS), except right after 品 住 樓 (FONG4_BEFORE: 商品房 住房 樓房, which pydips cuts into 商品 | 房 ...): those are the
    compound words and stay fong4 (maintainer's ear, 2026-12-08: 商品房 is fong4; run22 hears fong2 on 72% of the 43 lone 房 it changed, but 0 of 2 after 品 and 0 of 2 after 樓).
20. 差 "errand, official" (caai1): ToJyutping has no entry for 差役 衙差 苦差 美差 欽差 解差 差使 and reads 差 caa1 (the "differ" reading). Matched on the characters
    (CAAI1_WORDS), so a word the segmenter cut apart still counts; fires only on caa1. 差人 郵差 信差 差事 差遣 出差 官差 當差 差佬 are already caai1. Not included on purpose:
    公差 (also "tolerance", gung1 caa1) and 參差 (ci1).
"""
import re

COLLOQUIAL_READINGS = True

TOKENS = {
    "返": ["faan1"], "即刻": ["zik1", "haak1"], "使": ["sai2"], "位": ["wai2"], "轉": ["zyun3"], "聲": ["seng1"],
    "哩啲": ["ni1", "di1"], "今年": ["gam1", "nin2"], "坐": ["co5"], "房": ["fong2"], "袋": ["doi2"], "魚": ["jyu2"], "相": ["soeng2"],
    # ToJyutping has no entry for these and reads the characters apart (haang4 coeng4, "walk" + "long"); 行長 = bank president (pydips cuts it as a word)
    "行長": ["hong4", "zoeng2"], "行長們": ["hong4", "zoeng2", "mun4"],
    # 長 = head / to grow (zoeng2), read coeng4 by ToJyutping
    "長兄": ["zoeng2", "hing1"], "長高": ["zoeng2", "gou1"], "長得": ["zoeng2", "dak1"], "長滿": ["zoeng2", "mun5"], "場長": ["coeng4", "zoeng2"],
    # Hong Kong place names where ToJyutping's word entry disagrees with Wiktionary + pycantonese (2026-11-30 check of Category:zh:Places_in_Hong_Kong, 6/202)
    "小瀝源": ["siu2", "lik1", "jyun4"], "東平洲": ["dung1", "ping4", "zau1"], "汀九": ["ding1", "gau2"], "汀角": ["ding1", "gok3"],
    "馬頭涌": ["maa5", "tau4", "cung1"], "鯉魚門": ["lei5", "jyu4", "mun4"],
    # changed tone (變音 tong4 -> tong2) in the familiar proper noun; both dicts give the underlying tong4
    "位元堂": ["wai6", "jyun4", "tong2"],
    # 薑糖 tong4 -> tong2 (user ear 2026-11-30); 糖水 落糖 血糖 冰糖 keep tong4, formal terms
    # (糖尿病 糖廠 ...) are not listed.
    "薑糖": ["goeng1", "tong2"],
}
# 長 as "head": the unit before it in a title (廠長 艦長 組長 館長 區長 縣長 室長 團長 營長 連長 旅長 軍長 鎮長 鄉長 庭長 台長 臺長 艇長 族長 園長 場長 艙長 倉長 堂長 幫長) ...
TITLE_UNITS = set("廠艦組館區縣室團營連旅軍鎮鄉庭台臺艇族園場艙倉堂幫")
# ... what follows such a title when the segmenter has cut it off its unit: something a person does or is called with, never a length (長五米, 長約, 長到睇唔到尾) ...
PERSON_NEXT = (
    "話", "叫", "問下", "問咗", "問我", "問你", "問佢", "講", "帶", "要求", "會", "想", "請", "俾", "畀", "知", "返", "嚟", "親", "受", "落", "喺", "同我", "同你", "同佢", "呢", "啦", "呀", "喇", "嘅", "今",
    "好惡", "好好", "好忙", "好嚴", "唔喺", "唔係度", "唔畀", "唔俾", "唔知", "唔准", "唔肯", "唔會", "到咗", "到喇", "到未", "到場", "過嚟",
    "有事", "有個", "有冇", "決定", "表示", "指示", "宣布", "先生", "小姐",
)
# ... 所長 (the head of an institute, against "what someone is good at"): the text before the 所 at the start of a clause or after these words ...
SUO_TITLE_BEFORE = re.compile(r"(?:^|[所副前任位個叫搵]|(?<![不唔相共])同)$")
SUO_PRONOUN = re.compile(r"[我你佢]哋")  # 我哋所長 好好人, when the clause goes on (發揮我哋所長 is "what we are good at")
INSTITUTES = ("研究所", "事務所", "派出所", "診療所", "交易所", "招待所", "衛生所", "看守所", "拘留所", "收容所", "托兒所", "療養所", "懲教所")
# ... and the characters a lone 長 (cut off by the segmenter) is "head / elder / to grow" before: 長官 長子 長老 長女 長孫 長輩 長者 長幼 長進 長高 長大 長出 長滿 長兄
ZOENG2_NEXT = set("官子老女孫輩者幼進高大出滿兄")
LITERARY_WU = {
    "無論", "無限", "無窮", "無奈", "無比", "無所", "無數", "無敵", "無辜", "無疑", "無可", "無情", "無形", "無聊", "無恥", "無知",
    "無端", "無謂", "無效", "無關", "無非", "無法", "無緣", "無需", "無故", "無私", "無暇", "無視", "無盡", "無名", "無畏", "無妨",
    "無礙", "無異", "無從", "無補", "無罪", "無價", "無憂", "無完", "無動", "無地", "無微", "無影", "無中", "無能", "無濟",
    "無綫", "無縫", "無蹤", "無家", "無反", "無憚", "無啦",
}
LITERARY_PREFIX = set("毫並絕了全別更體")
COLLOQUIAL_WU_NEXT = set("咁得咗嘢乜話錢事辦問嚟到晒有")  # 無 before one of these is the negator 冇 (mou5); before anything else it keeps mou4 (rule 2)
COLLOQUIAL_WU_WORDS = {"無品"}  # 無品 = 冇品 "no class / bad manners": mou5 (maintainer, 2026-12-08). 無印良品 (the brand) stays mou4: 印 is not in COLLOQUIAL_WU_NEXT
FONG4_BEFORE = set("品住樓")  # a lone 房 right after one of these is the compound (商品房 住房 樓房): fong4, not the colloquial fong2 (rule 19)
HOLIDAY_PREV = set("放請病年暑寒休事婚產例補度長短大日")
CONNECTIVE_NEXT = set("我你佢呢嗰點就仲係")  # a clause-initial 咁 before one of these is the connective "then" (gam2); not 唔 (咁唔捨得: degree)
GREAT_PREV = set("好幾撚真咁超")
GREAT_NEXT_BLOCK = set("常式確義在面當")
IMPERATIVE_NEXT = set("話傻講理郁走動嘈吵再亂驚拎去做玩搞望睇聽急慌")
DOU2_PREV = set("睇見聽搵揾攞拎買收諗")
# 爭 stays zang1 only in these written words (HKCanCor: 爭 on its own 33 of 33 zaang1, 爭啲 / 爭在 zaang1; 競爭 爭取 戰爭 zang1)
LITERARY_ZANG = {
    "爭取", "競爭", "戰爭", "爭議", "爭論", "紛爭", "爭奪", "爭執", "鬥爭", "抗爭", "爭辯", "爭端", "爭霸", "爭鳴", "爭先", "力爭", "爭光", "爭吵",
    "爭拗", "相爭", "爭相", "爭雄", "爭權", "爭產", "論爭", "爭勝", "爭持", "爭分", "爭艷", "爭妍", "黨爭", "政爭", "爭奇", "爭戰", "爭氣", "息爭", "爭寵",
}
# 返 words read faan2 (rule 17); everything else is faan1
LITERARY_FAAN = (
    "返回", "往返", "重返", "遣返", "折返", "返航", "返程", "返還", "返抵", "返射", "返影", "返照", "返祖", "返老還童", "返璞歸真",
    "流連忘返", "樂而忘返", "一去不返", "去而復返", "迴光返照", "回光返照",
    "返港", "返國", "返家",  # "return to Hong Kong / home country / home" (maintainer, 2026-12-03)
)
FAAN1_EXCEPT = ("返港島", "返國內")  # everyday "go back to Hong Kong Island / the Mainland": faan1 although they start with 返港 / 返國
# 鋪 (rule 18): pou1 when it starts one of POU1_AFTER or ends one of POU1_BEFORE; pou2 inside POU2_SHOPS; otherwise pou3 ("shop")
POU1_AFTER = (
    "鋪路", "鋪設", "鋪排", "鋪陳", "鋪平", "鋪滿", "鋪墊", "鋪列", "鋪張", "鋪天", "鋪蓋", "鋪上", "鋪喺", "鋪落", "鋪咗", "鋪緊", "鋪埋", "鋪晒", "鋪返",
    "鋪住", "鋪過", "鋪磚", "鋪瓷磚", "鋪草", "鋪沙", "鋪石", "鋪軌", "鋪橋", "鋪床", "鋪被", "鋪地氈", "鋪地毯", "鋪枱布", "鋪成",
)
POU1_BEFORE = ("床鋪", "被鋪", "臥鋪", "卧鋪", "打地鋪", "平鋪", "一鋪")
POU2_SHOPS = ("當鋪", "金鋪", "雜貨鋪")
DOU3_NEXT = set("好幾咁半晚夜朝日最勁盡嘔甩累暈到唔想要成晒曬死")

# learned from HKCanCor: (kind, context, corrected reading, reading it corrects); kinds: c3 (prev, char, next), c2r (char, next), c2l (prev, char)
CONTEXT_RULES = [
    ('c2l', ('#', '使'), 'sai2', 'si2'),
    ('c2l', ('#', '重'), 'zung6', 'cung5'),
    ('c2l', ('今', '年'), 'nin2', 'nin4'),
    ('c2l', ('個', '樣'), 'joeng2', 'joeng6'),
    ('c2l', ('唔', '到'), 'dou2', 'dou3'),
    ('c2l', ('問', '下'), 'haa5', 'haa6'),
    ('c2l', ('揾', '到'), 'dou2', 'dou3'),
    ('c2l', ('攞', '到'), 'dou2', 'dou3'),
    ('c2l', ('收', '到'), 'dou2', 'dou3'),
    ('c2l', ('玩', '下'), 'haa5', 'haa6'),
    ('c2l', ('睇', '下'), 'haa5', 'haa6'),
    ('c2l', ('見', '到'), 'dou2', 'dou3'),
    ('c2l', ('試', '下'), 'haa5', 'haa6'),
    ('c2l', ('諗', '下'), 'haa5', 'haa6'),
    ('c2l', ('講', '下'), 'haa5', 'haa6'),
    ('c2r', ('下', '你'), 'haa5', 'haa6'),
    ('c2r', ('下', '佢'), 'haa5', 'haa6'),
    ('c2r', ('下', '先'), 'haa5', 'haa6'),
    ('c2r', ('下', '啲'), 'haa5', 'haa6'),
    ('c2r', ('下', '噉'), 'haa5', 'haa6'),
    ('c2r', ('使', '唔'), 'sai2', 'si2'),
    ('c2r', ('坐', '喺'), 'co5', 'zo6'),
    ('c2r', ('轉', '#'), 'zyun3', 'zyun2'),
    ('c2r', ('重', '係'), 'zung6', 'cung5'),
    ('c2r', ('重', '好'), 'zung6', 'cung5'),
    ('c3', ('#', '重', '係'), 'zung6', 'cung5'),
    ('c3', ('#', '重', '有'), 'zung6', 'cung5'),
    ('c3', ('#', '重', '要'), 'zung6', 'cung5'),
    ('c3', ('個', '樣', '#'), 'joeng2', 'joeng6'),
    ('c3', ('唔', '到', '#'), 'dou2', 'dou3'),
    ('c3', ('唔', '到', '啊'), 'dou2', 'dou3'),
    ('c3', ('唔', '到', '工'), 'dou2', 'dou3'),
    ('c3', ('問', '下', '你'), 'haa5', 'haa6'),
    ('c3', ('睇', '下', '#'), 'haa5', 'haa6'),
    ('c3', ('睇', '下', '你'), 'haa5', 'haa6'),
    ('c3', ('睇', '下', '先'), 'haa5', 'haa6'),
    ('c3', ('見', '到', '#'), 'dou2', 'dou3'),
    ('c3', ('見', '到', '佢'), 'dou2', 'dou3'),
    ('c3', ('見', '到', '有'), 'dou2', 'dou3'),
    ('c3', ('都', '重', '係'), 'zung6', 'cung5'),
]
_RULES = {(kind, key): (new, old) for kind, key, new, old in CONTEXT_RULES}
_HAN = re.compile(r"[㐀-䶿一-鿿]")


def _han(c):
    return c if c and _HAN.match(c) else "#"


def _chief(chars, i, word, k):
    """Is the 長 at chars[i] (position k of its word) a title: the head of the unit before it?"""
    if not i or word[k + 1:] not in ("", "們"):
        return False
    after = "".join(chars[i + 1:]).removeprefix("們")
    person = k > 0 or not after[:1].isalnum() or after.startswith(PERSON_NEXT)  # k == 0: cut off its unit by the segmenter
    if chars[i - 1] != "所":
        return person and chars[i - 1] in TITLE_UNITS
    before = "".join(chars[:i - 1])
    named = SUO_TITLE_BEFORE.search(before) or (before + "所").endswith(INSTITUTES) or (SUO_PRONOUN.fullmatch(before) and i + 1 < len(chars))
    return person and bool(named)


# 太 "Mrs": Hong Kong surnames (left out: characters that are mostly ordinary words before 太, such as 老 師 平 全 常 向 安) ...
SURNAMES = set(
    "陳李張黃何王林梁劉吳鄭蔡葉楊周徐朱郭馬胡高曾鄧蕭許馮趙袁潘余鍾鐘譚盧鄺羅蘇廖方蔣沈韋姚江黎呂魏邱邵鄒熊孟秦白龍段雷錢湯尹易武喬賀賴龔文區歐岑麥莫霍容關冼甄鮑柯翁阮殷嚴單查仇任伍翟彭田丘凌卓古倪莊董程薛閻康汪施洪邢"
    "房詹樊紀舒項祝梅童柳辛左卜盛符車官艾苗俞毛姜崔陸金石韓唐曹傅宋戴范賈夏付史顧侯佘湛駱簡練繆藍路聶耿焦寧甘厲戚祁鄔郝覃植巫鞠談吉裴賓池雲于謝孫衛蒙溫葛尤孔屈游"
)
COMPOUND_SURNAMES = ("歐陽", "司徒")
# ... and what follows 太 when it is "too" glued onto the surname by the segmenter
TOO_AFTER = {"高": set("多貴"), "何": set("急過")}


def _title(word, after):
    """Is the 太 that ends `word` the title: a surname before it in the same word, and not the "too" of 高太貴?"""
    name = word[:-1]
    return (name[-1:] in SURNAMES or name.endswith(COMPOUND_SURNAMES)) and after not in TOO_AFTER.get(name[-1:], set())


def opens_with_title(text):
    """`text` is segmented text that directly follows typed Jyutping (a <phoneme> tag hides the surname from `apply`): does it open with a 太 on its own, at the
    end of its clause? That 太 is the title (taai2)."""
    words = text.split()
    return COLLOQUIAL_READINGS and words[:1] == ["太"] and not "".join(words[1:2])[:1].isalnum()


# 會 "meeting": 開 with what can stand between it and its object (aspect, how long, which one, how many) ...
MEETING_VERB = re.compile(r"開(?:唔開|緊|完|咗|過|住|下|埋|晒)?(?:成日|成晚|好耐)?(?:乜嘢|乜|咩)?(?:呢|嗰)?(?:[一二兩三四五六七八九十幾半成]*(?:個鐘頭?|個|次|場))?$")
# ... and what follows 會 when it is "will" after all
WILL_NEXT = ("自動", "令到")
# 會 "club or organisation": the names ToJyutping reads wui5 (besides 體育會 and 家長教師會) ...
CLUB_NAMES = ("校友會", "青年會", "基金會", "遊艇會", "獅子會", "足球總會")
# ... and what stands before a name when its letters are something else followed by "will"
NOT_A_CLUB = {"基金會": ("外匯", "隻"), "足球總會": ("踢", "打", "睇", "玩")}


def _meeting(chars, i, off):
    """Is the 會 at chars[i] the object of 開 "to hold"? `off`: the position of each character in its word."""
    held = MEETING_VERB.search("".join(chars[:i]))
    return bool(held) and off[held.start()] == 0 and not "".join(chars[i + 1:]).startswith(WILL_NEXT)


def _club(chars, i, tok, off):
    """Is the 會 at chars[i] a club or organisation?"""
    held, said, will = tok[i][:off[i] + 1], "".join(chars[:i + 1]), "".join(chars[i + 1:]).startswith(WILL_NEXT)
    if held.endswith("體育會") or (said.endswith("家長教師會") and not will):
        return True
    for name in CLUB_NAMES:
        if held.endswith(name):
            return not (will or said.removesuffix(name).endswith(NOT_A_CLUB.get(name, ())))
    return tok[i] == "會" and i > 0 and tok[i - 1] == "球" and not will


# 蝕 stays sik6 in the written words for erosion ...
LITERARY_SIK = ("侵蝕", "腐蝕", "剝蝕", "海蝕", "風蝕", "水蝕", "溶蝕", "沖蝕", "浸蝕", "銹蝕", "鏽蝕", "蛀蝕", "蠶蝕", "酸蝕", "蝕刻", "蝕骨", "白蝕", "刻蝕", "消蝕", "殘蝕")
# ... and in an eclipse: the text before the 蝕 ends in a 日 / 月 that is not the end of a time (今日 星期日 日日 個月 十二月 本月) ...
ECLIPSE = re.compile(r"(?:(?<![今尋琴聽昨明每日一二兩三四五六七八九十幾嗰呢成翌當前後半第期拜假節平整])日|(?<![個每月一二三四五六七八九十正本上下當近前後年半第幾整])月)[全偏環]?$")
# ... that is not followed by what only a loss can take (我生日蝕咗錢)
LOSS_NEXT = ("咗", "晒", "緊", "錢", "底", "讓")


def _literary_sik(chars, i):
    """Is the 蝕 at chars[i] the written word for erosion or an eclipse?"""
    said = "".join(chars)
    if any(said.startswith(w, i - w.index("蝕")) for w in LITERARY_SIK):  # (a start of -1 leaves one character: no match)
        return True
    return bool(ECLIPSE.search(said[:i])) and not said[i + 1:].startswith(LOSS_NEXT)


def _literary_faan(chars, i):
    """Is the 返 at chars[i] inside one of LITERARY_FAAN (and not at the start of one of FAAN1_EXCEPT), across segmentation cuts?"""
    if any("".join(chars[i:i + len(w)]) == w for w in FAAN1_EXCEPT):
        return False
    for w in LITERARY_FAAN:
        for k, c in enumerate(w):
            if c == "返" and i - k >= 0 and "".join(chars[i - k:i - k + len(w)]) == w:
                return True
    return False


CAAI1_WORDS = ("差役", "衙差", "苦差", "美差", "欽差", "解差", "差使")


def _covers(chars, i, words, ch):
    """Is chars[i] (the character `ch`) inside an occurrence of one of `words`, across segmentation cuts?"""
    for w in words:
        for k, c in enumerate(w):
            if c == ch and i - k >= 0 and "".join(chars[i - k:i - k + len(w)]) == w:
                return True
    return False


def apply(words, per_word):
    """words: segmented words of one clause; per_word: [[syllable per character] per word] (ToJyutping readings).
    -> the same structure with colloquial readings."""
    out = [list(j) for j in per_word]
    if any(len(o) != len(w) for o, w in zip(out, words)):  # unexpected shape: leave ToJyutping's readings alone
        return per_word
    for k, w in enumerate(words):
        if w in TOKENS and len(TOKENS[w]) == len(w) and not (w == "房" and k and words[k - 1][-1:] in FONG4_BEFORE):
            out[k] = list(TOKENS[w])
        # bank president with a prefix (副行長, 分行行長, 總行行長 ...): ToJyutping reads the
        # suffix 行長 haang4 coeng4 in every probe; fix it to hong4 zoeng2, leave earlier
        # characters (分行's hong2, 銀行's hong4) alone. Fires only on the readings it corrects.
        elif w.endswith("行長") or w.endswith("行長們"):
            j = len(w) - (3 if w.endswith("行長們") else 2)  # position of 行
            if out[k][j] == "haang4":
                out[k][j] = "hong4"
            if out[k][j + 1] == "coeng4":
                out[k][j + 1] = "zoeng2"
    chars, flat = list("".join(words)), [x for o in out for x in o]
    tok = [w for w in words for _ in w]  # the segmented word each character belongs to
    off = [k for w in words for k in range(len(w))]  # the position of each character in its word
    default = [x for j in per_word for x in j]
    for i, ch in enumerate(chars):  # 返 (rule 17), before the lexicon check: the lone word 返 is faan1 in TOKENS, but 返 | 航 is literary
        if ch == "返" and flat[i] in ("faan1", "faan2"):
            flat[i] = "faan2" if _literary_faan(chars, i) else "faan1"
    for i, ch in enumerate(chars):
        if ch == "返" or flat[i] != default[i]:  # 返 is settled above; others: already changed by the word lexicon
            continue
        p, n = _han(chars[i - 1] if i else ""), _han(chars[i + 1] if i + 1 < len(chars) else "")
        cur = flat[i]
        if ch == "無" and cur == "mou4":
            if "".join(chars[i:i + 2]) in LITERARY_WU or p in LITERARY_PREFIX:
                continue
            if "".join(chars[i:i + 2]) not in COLLOQUIAL_WU_WORDS and (chars[i + 1] if i + 1 < len(chars) else "") not in COLLOQUIAL_WU_NEXT:
                continue  # looks across segmentation cuts: pydips cuts 無 | 人機, 無 | 症狀 ...
            flat[i] = "mou5"
        elif ch == "咁" and cur == "gam3" and (n == "#" or (p == "#" and n in CONNECTIVE_NEXT)):
            flat[i] = "gam2"
        elif ch == "假" and cur == "gaa2" and tok[i] == "假" and (
            p in HOLIDAY_PREV or (i >= 2 and chars[i - 2] in "放請" and p in "咗緊過埋返")
        ):
            flat[i] = "gaa3"
        elif ch == "正" and cur == "zing3" and tok[i] == "正" and p in GREAT_PREV and n not in GREAT_NEXT_BLOCK:
            flat[i] = "zeng3"
        elif ch == "咪" and cur == "mai5" and tok[i] == "咪" and n not in IMPERATIVE_NEXT:
            flat[i] = "mai6"
        elif ch == "到" and cur == "dou3" and p in "呢嗰":  # typo for 度: 呢度 / 嗰度 (place words)
            flat[i] = "dou6"
        elif ch == "到" and cur == "dou3" and p in DOU2_PREV and n not in DOU3_NEXT:
            flat[i] = "dou2"
        elif ch == "爭" and cur == "zang1" and p + ch not in LITERARY_ZANG and ch + n not in LITERARY_ZANG:
            flat[i] = "zaang1"
        elif ch == "長" and cur == "coeng4" and (
            (tok[i] == "長" and n in ZOENG2_NEXT)  # 長 | 女: cut off by the segmenter
            or _chief(chars, i, tok[i], off[i])  # 廠長, 副組長, 組長們, 艙 | 長, 研究所長
        ):
            flat[i] = "zoeng2"
        elif ch == "太" and cur == "taai3" and off[i] == len(tok[i]) - 1 and _title(tok[i], chars[i + 1] if i + 1 < len(chars) else ""):
            flat[i] = "taai2"
        elif ch == "會" and cur == "wui5" and ((tok[i] == "會" and _meeting(chars, i, off)) or _club(chars, i, tok, off)):
            flat[i] = "wui2"
        elif ch == "蝕" and cur == "sik6" and not _literary_sik(chars, i):
            flat[i] = "sit6"
        elif ch == "嗎" and cur == "maa1" and n != "啡":  # the question particle (maa3); maa1 is the 嗎 of 嗎啡 "morphine"
            flat[i] = "maa3"
        elif ch == "鋪" and cur == "pou1" and not _covers(chars, i, POU1_AFTER + POU1_BEFORE, "鋪"):  # rule 18: the shop
            flat[i] = "pou2" if _covers(chars, i, POU2_SHOPS, "鋪") else "pou3"
        elif ch == "差" and cur == "caa1" and _covers(chars, i, CAAI1_WORDS, "差"):  # rule 20: errand / official
            flat[i] = "caai1"
        elif ch == "六" and cur == "luk1":  # ToJyutping's words 二六 / 四六 (so 二零二六年); 六 is luk6 in every dictionary and in speech
            flat[i] = "luk6"
        else:
            for kind, key in (("c3", (p, ch, n)), ("c2r", (ch, n)), ("c2l", (p, ch))):
                r = _RULES.get((kind, key))
                if r and r[1] == cur:
                    flat[i] = r[0]
                    break
    res, k = [], 0
    for w in words:
        res.append(flat[k:k + len(w)])
        k += len(w)
    return res
