// MarianMT X→English translation (Chinese→English and Turkish→English).
// Autoregressive greedy decoding: DECODER_START=pad id of the model
// (32000 zho-eng, 62388 tur-eng), EOS=0, ≤255 steps,
// argmax over the last position's logits each step.

import 'dart:io' show File;

import 'package:logging/logging.dart';
import 'package:picquery_app/src/engine/ort_engine.dart';
import 'package:picquery_app/src/engine/sp_tokenizer.dart';

final _log = Logger('engine.translator');

const int eosTokenId = 0;
const int decoderStartTokenId = 32000;

/// opus-mt-tr-en: decoder_start_token_id = pad_token_id = 62388.
const int turkishDecoderStartTokenId = 62388;
const int maxPositionEmbeddings = 256;
const int maxDecoderSteps = maxPositionEmbeddings - 1;

/// SentencePiece-style input cleanup (strip + collapse whitespace), as the
/// Marian SentencePiece models do before segmentation.
String normalizeTranslationInput(String text) =>
    text.trim().replaceAll(RegExp(r'\s+'), ' ');

/// Manages one translation model session (one language pair) and its
/// source/target SentencePiece tokenizers.
class Translator {
  Translator._(this.pair, this.decoderStartId);

  /// Chinese→English (original bundled model).
  static final Translator instance = Translator._(
    defaultTranslationPair,
    decoderStartTokenId,
  );

  /// Turkish→English (Helsinki-NLP/opus-mt-tr-en).
  static final Translator turkish = Translator._(
    'tur-eng',
    turkishDecoderStartTokenId,
  );

  final String pair;
  final int decoderStartId;

  SpTokenizer? _sourceTokenizer;
  SpTokenizer? _targetTokenizer;

  bool get isLoaded =>
      OrtEngine.instance.isTranslationLoaded(pair) &&
      _sourceTokenizer != null &&
      _targetTokenizer != null;

  /// Load the translation ONNX model and the SentencePiece tokenizers from
  /// the given file paths. Skips when already loaded and [force] is false.
  Future<void> load({
    required String modelPath,
    required String sourceSpPath,
    required String targetSpPath,
    required bool force,
  }) async {
    if (isLoaded && !force) {
      _log.fine('Translation model is already initialized.');
      return;
    }

    // Load tokenizers first so a failure here doesn't leave a half-initialized
    // session state.
    final source = SpTokenizer();
    final target = SpTokenizer();
    try {
      source.initFromString(await File(sourceSpPath).readAsString());
      target.initFromString(await File(targetSpPath).readAsString());
    } catch (_) {
      _log.severe('Failed to load SentencePiece tokenizers.');
      throw Exception('Failed to load SentencePiece tokenizers.');
    }

    await OrtEngine.instance.loadTranslationModel(
      modelPath: modelPath,
      force: force,
      pair: pair,
    );

    _sourceTokenizer = source;
    _targetTokenizer = target;
  }

  /// Translate a source-language sentence to English via greedy decoding.
  Future<String> translate(String sentence) async {
    final source = _sourceTokenizer;
    final target = _targetTokenizer;
    if (source == null || target == null) {
      throw StateError(
        'Translation model not initialized. Call loadTranslationModel() first.',
      );
    }

    sentence = normalizeTranslationInput(sentence);
    if (sentence.isEmpty) {
      return '';
    }

    // 1. Tokenize source text. MarianMT expects the source sequence to end
    // with EOS; the raw SentencePiece tokenizer does not add it automatically.
    final inputIds = source.encode(sentence)..add(eosTokenId);
    if (inputIds.length > maxPositionEmbeddings) {
      inputIds.length = maxPositionEmbeddings;
    }
    final srcLen = inputIds.length;

    if (srcLen == 0) {
      throw Exception('Tokenization produced empty input');
    }

    // 2. Source attention mask.
    final attentionMask = List<int>.filled(srcLen, 1);

    // 3. Autoregressive greedy decoding.
    final decoderInputIds = <int>[decoderStartId];
    for (var step = 0; step < maxDecoderSteps; step++) {
      final decLen = decoderInputIds.length;
      final logits = await OrtEngine.instance.runTranslationStep(
        inputIds: inputIds,
        attentionMask: attentionMask,
        decoderInputIds: decoderInputIds,
        pair: pair,
      );

      // logits flat length = decLen * vocabSize; take the last position's
      // slice and argmax.
      final vocabSize = logits.length ~/ decLen;
      final lastPosStart = (decLen - 1) * vocabSize;

      var nextToken = eosTokenId;
      var bestValue = double.negativeInfinity;
      for (var i = 0; i < vocabSize; i++) {
        final v = logits[lastPosStart + i];
        if (v > bestValue) {
          bestValue = v;
          nextToken = i;
        }
      }

      if (nextToken == eosTokenId) {
        break;
      }

      decoderInputIds.add(nextToken);
    }

    // 4. Decode output tokens (skip the initial decoder_start_token).
    final outputIds = decoderInputIds.sublist(1);
    if (outputIds.isEmpty) {
      return '';
    }

    return target.decode(outputIds);
  }
}
