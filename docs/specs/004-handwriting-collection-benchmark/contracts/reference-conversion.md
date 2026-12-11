# Reference Conversion Contract

Policy ID: `washington-readable-v1`. This is a declared readable-transcription convention for this transfer benchmark, not an assertion of an official exhaustive Unicode mapping.

## CVL

Retain manifest plain_text verbatim. Exclude CVL text code 6 based on page identity propagated to descendants. Retain accented names in English texts. No transliteration, lowercase, punctuation removal or whitespace repair based on predictions.

## Washington grammar

Split raw reference on `|` into words; split each word on `-` into source tokens. Tokens must be one ASCII letter or one enumerated special token. Join rendered tokens with no inserted character; join words with one ASCII space. Empty words/tokens and unknown tokens fail with sample key. A hyphen emitted by `s_mi` is retained: do not remove hyphens after joining. Freeze table and hash before inference; preserve raw text in predictions.

### Full observed special-token map (33 keys)

| Tokens | Output |
| --- | --- |
| s_0, s_1, s_2, s_3, s_4, s_5, s_6, s_7, s_8, s_9 | corresponding decimal digit |
| s_0th, s_1th, s_5th, s_6th, s_7th, s_8th, s_9th | literal suffix text after `s_`: 0th, 1th, 5th, 6th, 7th, 8th, 9th |
| s_1st, s_2nd, s_3rd | 1st, 2nd, 3rd |
| s_pt | . |
| s_cm | , |
| s_mi | - |
| s_sq | ; |
| s_qo | : |
| s_qt | ' (ASCII apostrophe) |
| s_bl | ( |
| s_br | ) |
| s_lb | £ (U+00A3) |
| s_sl | / |
| s_et | & |
| s_s | ſ (U+017F, long s) |
| s_GW | G.W. |

Do not generically strip every `s_` prefix: only keys above are valid. Preserve unusual ordinal spellings such as 1th rather than correcting them to 1st. Historical ordinal typography is flattened to baseline text by this declared policy. Long s is retained rather than collapsed to s; it contributes to the OOV audit. Signature `s_GW` uses the explicit initials expansion G.W.; this editorial convention is not an exact transcription of individual signature strokes. Historical ampersand `s_et` is rendered & rather than the v used by one external converter.

### Evidence

- Bundled `sources/washingtondb/README.txt`: token grammar, period/comma, long s and ordinal examples. [Official dataset page](https://fki.tic.heia-fr.ch/databases/washington-database).
- [Flor/Sarah converter](https://github.com/arthurflor23/handwritten-text-recognition/blob/master/sarah/data/source/washington.py): corroborates period, comma, hyphen, colon, semicolon, apostrophe, round brackets and G.W. It normalizes long s to s and uses v for s_et; those choices are not copied.
- Local visual evidence (source image paths under `sources/washingtondb/data/word_images_normalized/`): `270-07-08.png` semicolon, `270-14-02.png` colon, `270-11-01.png` apostrophe, `271-34-02.png` left parenthesis, `271-34-07.png` right parenthesis, `278-19-01.png` pound, `306-03-04.png` slash, `271-10-04.png` historical ampersand, `270-12-03.png` initials signature. These glyph interpretations are project inferences from images, disclosed as such.

## Scoring

Compare canonical reference and decoded hypothesis verbatim. No second blanket `replace('|',' ')` or token normalization in score function. CER operates on Unicode code points; WER uses whitespace splitting. Keep all OOV references without generating CTC targets. Empty/whitespace-only reference fails. Metrics are micro percentages and can exceed 100%.
