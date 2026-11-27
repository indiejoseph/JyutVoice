# Hong Kong vs Taiwan vs Mainland written forms with the same Cantonese sound

Reference list for the speech-dataset-final labels (maintainer 2026-11-22: "create a doc about hk vs tw vs china terms use, only for those
same sound but different text"). Labels follow Hong Kong usage (memory rule `feedback-hk-terms`). Scope: only words where the Hong Kong
form and the Taiwan or Mainland form are read the same in Cantonese (or differ only by tone or a common lazy-sound habit). Where the
words sound different (悉尼 / 雪梨, 單車 / 自行車), the label must follow what the speaker said; those are out of scope here and deferred.

**How this was checked.** Readings are ToJyutping word readings (so colloquial readings appear, e.g. 排 paa2 in 豬排); "same" = identical
Jyutping, "tone only" = same syllables, other tones, "near" = differs only by n/l, ng-, -ng/-n or -k/-p/-t. Counts are raw substring
counts in the full v28 text (final_v27 + the v28 delta, 1,119,446 clips), so they include accidental matches across word boundaries
(single characters such as 讚 / 贊 count every 贊成). Source files: `tmp/entities/hkterms/` (terms_checked.tsv, counts.json, make_doc.py).

**How to use.** A same-reading pair is a spelling choice, so the audio does not decide it: convert by context (the word must mean the same
thing; check boundaries such as 簡短信號). A tone-only or near pair can still be a different word the speaker said: decide each occurrence by
the heard Jyutping. Nothing in this list is applied except where noted (v28 `+hkterm`: 安士, 短訊; `+mian`: 麵).

## 1. Words and names (same or near-same reading)

| Meaning | Hong Kong | Taiwan | Mainland | Cantonese (HK form) | Reading vs HK | Status |
|---|---|---|---|---|---|---|
| SMS | 短訊 (624) | 簡訊 (27) | 短信 (0) | dyun2 seon3 | TW: different; CN: same | v28 `+hkterm` (611 occ.) |
| laser | 鐳射 (0) | 雷射 (74) | 激光 (154) | leoi4 se6 | TW: same; CN: different | not applied |
| Italy | 意大利 (2,320) | 義大利 (149) | = | ji3 daai6 lei6 | TW: tone only | not applied |
| Brunei | 汶萊 (1) | = | 文萊 (46) | man4 loi4 | CN: same | not applied |
| Malta | 馬耳他 (7) | 馬爾他 (78) | = | maa5 ji5 taa1 | TW: same | not applied |
| Mauritius | 毛里裘斯 (0) | 模里西斯 (0) | 毛里求斯 (16) | mou4 lei5 kau4 si1 | TW: different; CN: same | not applied |
| Guinea | 畿內亞 (43) | 幾內亞 (81) | 幾內亞 (81) | gei1 noi6 aa3 | TW: tone only; CN: tone only | not applied |
| Papua New Guinea | 巴布亞新畿內亞 (39) | 巴布亞紐幾內亞 (0) | 巴布亞新幾內亞 (40) | baa1 bou3 aa3 san1 gei1 noi6 aa3 | TW: different; CN: tone only | not applied |
| Hillary | 希拉莉 (9) | 希拉蕊 (0) | 希拉里 (103) | hei1 laai1 lei6 | TW: different; CN: tone only | not applied |
| Mozart | 莫扎特 (140) | 莫札特 (0) | = | mok6 zaat3 dak6 | TW: same | not applied |
| sardine | 沙甸魚 (3) | 沙丁魚 (9) | 沙丁魚 (9) | saa1 din1 jyu2 | TW: near; CN: near | not applied |
| pudding | 布甸 (6) | 布丁 (40) | 布丁 (40) | bou3 din1 | TW: near; CN: near | not applied |
| egg tart | 蛋撻 (15) | 蛋塔 (25) | = | daan6 taat1 | TW: near | not applied |
| curry | 咖喱 (54) | 咖哩 (43) | = | gaa3 lei1 | TW: same | not applied |
| durian | 榴槤 (2) | = | 榴蓮 (107) | lau4 lin4 | CN: same | not applied |
| pork chop | 豬扒 (45) | 豬排 (1) | 豬排 (1) | zyu1 paa2 | TW: same; CN: same | not applied |
| walnut | 合桃 (0) | 核桃 (34) | 核桃 (34) | hap6 tou4 | TW: near; CN: near | not applied |
| bread | 麵包 (494) | = | 面包 (91) | min6 baau1 | CN: same | v28 `+mian` (by context, 76 places) |
| cigarette | 香煙 (225) | 香菸 (0) | = | hoeng1 jin1 | TW: same | not applied |
| plan | 計劃 (25,920) | 計畫 (1) | = | gai3 waak6 | TW: same | not applied |
| part | 部份 (294) | 部分 (36,391) | 部分 (36,391) | bou6 fan6 | TW: same; CN: same | not applied |
| understand | 了解 (12,220) | 瞭解 (2,836) | = | liu5 gaai2 | TW: same | not applied |
| weekend | 週末 (2,072) | = | 周末 (752) | zau1 mut6 | CN: same | not applied |
| secret | 秘密 (2,450) | 祕密 (0) | = | bei3 mat6 | TW: same | not applied |
| arrange | 佈置 (264) | = | 布置 (138) | bou3 zi3 | CN: same | not applied |
| register | 註冊 (2,953) | = | 注冊 (0) | zyu3 caak3 | CN: same | not applied |
| miracle | 奇蹟 (140) | = | 奇跡 (780) | kei4 zik1 | CN: same | not applied |
| what | 甚麼 (17) | 什麼 (1,959) | 什麼 (1,959) | sam6 mo1 | TW: same; CN: same | not applied |
| praise/like | 讚 (3,132) | = | 贊 (3,163) | zaan3 | CN: same | not applied |
| Taiwan | 台灣 (10,245) | 臺灣 (0) | = | toi4 waan1 | TW: same | not applied |
| huge sum | 鉅額 (2) | = | 巨額 (251) | geoi6 ngaak2 | CN: same | not applied |
| ounce | 安士 (3,808) | 盎司 (0) | 盎司 (0) | on1 si2 | TW: same; CN: same | v28 `+hkterm` (3,243 occ.) |

`=` means the same form as Hong Kong. Notes:
- 意大利 (2,320) vs 義大利 (149), 希拉莉 (9) vs 希拉里 (103), 畿內亞 (43) vs 幾內亞 (81), 沙甸魚 (3) vs 沙丁魚 (9), 布甸 (6) vs 布丁 (40),
  榴槤 (2) vs 榴蓮 (107), 合桃 (0) vs 核桃 (34), 甚麼 (17) vs 什麼 (1,959), 部份 (294) vs 部分 (36,391): the labels mostly use the
  Taiwan / Mainland form today.
- 了解 / 瞭解 (12,220 / 2,836), 奇蹟 / 奇跡 (140 / 780), 佈置 / 布置 (264 / 138), 週末 / 周末 (2,072 / 752): mixed.
- 計劃 (25,920), 秘密 (2,450), 香煙 (225), 台灣 (10,245), 註冊 (2,953), 莫扎特 (140) already follow Hong Kong.
- 鐳射 (HK) vs 雷射 (TW, 74 in the labels): same reading leoi4 se6.
- Some "Hong Kong" forms are themselves split in Hong Kong print (部份 / 部分, 了解 / 瞭解, 番茄 / 蕃茄): the maintainer should pick one per pair.

## 2. Checked and out of scope (different reading)

These looked like spelling pairs but ToJyutping reads them differently, so the speaker's word decides; they belong to the deferred
different-word list.

| Meaning | Hong Kong | Taiwan | Mainland | Why out |
|---|---|---|---|---|
| Kenya | 肯雅 hang2 ngaa5 | 肯亞 hang2 aa3 | 肯尼亞 hang2 nei4 aa3 | TW: different; CN: different length |
| Ghana | 加納 gaa1 nap6 | 迦納 gaa1 naap6 | 加納 gaa1 nap6 | TW: different |
| Barcelona | 巴塞隆拿 baa1 coi3 lung4 naa4 | 巴塞隆納 baa1 coi3 lung4 naap6 | 巴塞羅那 baa1 coi3 lo4 naa5 | TW: different; CN: different |
| Mauritania | 毛里塔尼亞 mou4 lei5 taap3 nei4 aa3 | 茅利塔尼亞 maau4 lei6 taap3 nei4 aa3 | 毛里塔尼亞 mou4 lei5 taap3 nei4 aa3 | TW: different |
| Picasso | 畢加索 bat1 gaa1 sok3 | 畢卡索 bat1 kaa1 sok3 | 畢加索 bat1 gaa1 sok3 | TW: different |
| soda | 梳打 so1 daa2 | 蘇打 sou1 daa2 | 蘇打 sou1 daa2 | TW: different; CN: different |
| steak | 牛扒 ngau4 paa2 | 牛排 ngau4 paai4 | 牛排 ngau4 paai4 | TW: different; CN: different |
| tomato (蕃茄 variant) | 番茄 faan1 ke2 | 番茄 faan1 ke2 | 番茄 faan1 ke2 | all same |
| guitar | 結他 git3 taa1 | 吉他 gat1 taa1 | 吉他 gat1 taa1 | TW: different; CN: different |

## 3. Glyph variants of the same character (same reading)

Taiwan print forms and Hong Kong's standard character forms (常用字字形表, as encoded in OpenCC `TWVariants` / `HKVariants`) differ for
57 characters. The standard is not always what Hong Kong people actually write: it has 麪 and 揾, while everyday Hong Kong writing uses
麵 (maintainer: 麵包) and 搵. **The labels are mixed today.** Earlier layers (Traditional conversion v20, glyph normalization v21, the typofixC
glyph step 2026-11-22) wrote 溫 稅 說 啟 悅 脫 閱 蘊 醞, the Taiwan forms, while 裏 台 煙 濕 枱 污 mostly follow Hong Kong. A decision per row
is needed. Counts in the v28 text (rows with >= 50 uses):

| Taiwan | HK standard | count Taiwan form | count HK form | labels today |
|---|---|---|---|---|
| 臺 | 台 | 44 | 74,643 | Hong Kong |
| 裡 | 裏 | 2,908 | 53,220 | Hong Kong |
| 參 | 蔘 | 33,704 | 15 | Taiwan; 蔘 only for ginseng (人蔘); 參 is the general character |
| 溫 | 温 | 32,850 | 6 | Taiwan |
| 說 | 説 | 29,260 | 254 | Taiwan |
| 著 | 着 | 10,146 | 17,038 | mixed; not a pure variant: 着 zoek6 (wear, aspect) vs 著 zyu3 (write, 著名) |
| 搵 | 揾 | 26,916 | 40 | Taiwan; everyday Cantonese writing uses 搵 |
| 衛 | 衞 | 11,229 | 6,559 | mixed |
| 戶 | 户 | 9,807 | 7,182 | mixed |
| 啟 | 啓 | 12,922 | 0 | Taiwan |
| 稅 | 税 | 12,167 | 1 | Taiwan |
| 群 | 羣 | 10,964 | 98 | Taiwan |
| 溼 | 濕 | 0 | 10,884 | Hong Kong |
| 峰 | 峯 | 8,227 | 339 | Taiwan |
| 菸 | 煙 | 0 | 8,030 | Hong Kong |
| 脫 | 脱 | 7,509 | 0 | Taiwan |
| 閱 | 閲 | 5,546 | 19 | Taiwan |
| 汙 | 污 | 75 | 5,015 | Hong Kong |
| 床 | 牀 | 3,846 | 987 | Taiwan |
| 敘 | 敍 | 1,570 | 1,091 | mixed |
| 悅 | 悦 | 2,085 | 1 | Taiwan |
| 兌 | 兑 | 2,073 | 0 | Taiwan |
| 麵 | 麪 | 1,654 | 365 | Taiwan; maintainer uses 麵 (麵包) |
| 洩 | 泄 | 350 | 1,025 | mixed |
| 檯 | 枱 | 24 | 958 | Hong Kong |
| 臥 | 卧 | 33 | 690 | Hong Kong |
| 銳 | 鋭 | 119 | 543 | Hong Kong |
| 鉤 | 鈎 | 9 | 561 | Hong Kong |
| 蘊 | 藴 | 219 | 0 | Taiwan |
| 痺 | 痹 | 10 | 161 | Hong Kong |
| 蔥 | 葱 | 12 | 150 | Hong Kong |
| 醞 | 醖 | 133 | 8 | Taiwan |
| 簷 | 檐 | 8 | 117 | Hong Kong |
| 蛻 | 蜕 | 73 | 0 | Taiwan |
| 柺 | 枴 | 0 | 54 | Hong Kong |
| 嫻 | 嫺 | 49 | 1 | Taiwan |

## 4. Next

1. Maintainer picks the Hong Kong form for each split pair in section 1 and decides the glyph standard (section 3).
2. Same-reading pairs then convert by context (structural guard + blind check), like 短訊 and 麵.
3. Tone-only / near pairs and the deferred different-word list (`tmp/entities/hkterms/pairs_use.tsv`) are decided per occurrence by the heard Jyutping.
