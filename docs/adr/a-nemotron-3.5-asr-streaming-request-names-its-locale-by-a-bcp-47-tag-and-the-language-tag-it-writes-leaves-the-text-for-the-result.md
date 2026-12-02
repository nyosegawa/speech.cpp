# A Nemotron 3.5 ASR Streaming request names its locale by a BCP 47 tag, and the language tag it writes leaves the text for the result

## Context

nemotron-3.5-asr-streaming-0.6b is told its language by a prompt: NeMo's `target_lang` names one of the locales of the
checkpoint's prompt dictionary (`ja-JP` is 10, `en-US` 0), or `auto`, and a one-hot vector of the locale, concatenated
with each frame of the encoder's output and projected, is what the joint takes. The model writes the locale as a tag
(`<ja-JP>`) after the text's last punctuation, the one it was given or, with `auto`, the one it hears; both model cards
run NeMo's script with `strip_lang_tags=true`, which removes the tags from the text. NVIDIA's card lists 19
transcription-ready locales, 13 broad-coverage ones, which it says transcribe out of the box, and 8 adaptation-ready
ones, which it says need fine-tuning. Some languages have several locales: `en-US` and `en-GB`, `es-US` and `es-ES`,
`fr-FR` and `fr-CA`, `pt-BR` and `pt-PT`. DeNA's fine-tune, nemotron-3.5-asr-streaming-0.6b-ja-dialogue, was trained
on Japanese, and its card runs it with `ja-JP`.

OpenAI's clients send `language` as an ISO 639-1 code, and a request's `language` in speech.cpp is a BCP 47 tag of the
model's languages or `auto` ([the record of languages](languages-are-shortest-iso-639-codes-in-the-file-and-bcp-47-tags-in-requests.md)).

## Decision

- **The file's languages are those the card says the model transcribes**: the 28 languages of the 32
  transcription-ready and broad-coverage locales for NVIDIA's model, `ja` alone for DeNA's. The file maps each locale
  of those languages to its prompt, in the card's order, and steers by the language (`speech.language_use`).
- **A request's tag picks the locale**: a tag with a region the model has a prompt for takes that locale (`en-GB`); a
  bare language, or a region it has none for, takes the first locale the card lists for the language (`en` and `en-AU`
  take `en-US`, `ja` takes `ja-JP`).
- **A request without a language takes the file's default prompt**: `auto` for NVIDIA's model, `ja-JP` for DeNA's,
  whose card gives it. `auto` gives DeNA's model `ja-JP` too, its one language.
- **The tags leave the text and become the result's languages.** The text drops every language tag, as
  `strip_lang_tags` does, and the result carries the language of the last tag the model wrote as a tag of the file's
  languages (`ja`), as a Qwen3-ASR result carries the language it heard
  ([the record of results](a-recognition-result-carries-its-stop-reason-times-segments-and-languages.md)). A tag of a
  locale outside the file's languages gives no language and a warning in the log.

The alternatives were turned down:

- NeMo's locales in requests. OpenAI's clients send bare codes, and a caller would have to know which locale of a
  language the model has.
- The 8 adaptation-ready locales among the languages. The card says the model does not transcribe them without
  fine-tuning.
- Every language NVIDIA's model knows for DeNA's model. It was trained on Japanese alone, and its card evaluates
  nothing else.
- Keeping the tags in the text. Both cards remove them, and a caller would have to know the model's tag syntax.
- The locale (`en-GB`) in the result. A result's languages are tags of the file's languages for every model.
