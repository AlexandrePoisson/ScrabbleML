// Dart binding for the Rust move engine (mobile/rust/scrabble_core/src/ffi.rs).

import 'dart:convert';
import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

typedef _NewC = Pointer<Void> Function(Pointer<Uint8>, IntPtr, Pointer<Utf8>);
typedef _NewD = Pointer<Void> Function(Pointer<Uint8>, int, Pointer<Utf8>);
typedef _FreeC = Void Function(Pointer<Void>);
typedef _FreeD = void Function(Pointer<Void>);
typedef _CountC = Uint32 Function(Pointer<Void>);
typedef _CountD = int Function(Pointer<Void>);
typedef _BestC = Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>, Pointer<Utf8>, Uint32, Int32);
typedef _BestD = Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>, Pointer<Utf8>, int, int);
typedef _ValidC = Int32 Function(Pointer<Void>, Pointer<Utf8>);
typedef _ValidD = int Function(Pointer<Void>, Pointer<Utf8>);
typedef _SearchC = Pointer<Utf8> Function(Pointer<Void>, Int32, Pointer<Utf8>, Uint32);
typedef _SearchD = Pointer<Utf8> Function(Pointer<Void>, int, Pointer<Utf8>, int);
typedef _StrFreeC = Void Function(Pointer<Utf8>);
typedef _StrFreeD = void Function(Pointer<Utf8>);

/// Opens the native library: bundled in the APK on Android, linked into the
/// app on iOS, or the path in SCRABBLE_CORE_LIB (desktop tests).
DynamicLibrary openScrabbleCore() {
  final override = Platform.environment['SCRABBLE_CORE_LIB'];
  if (override != null && override.isNotEmpty) return DynamicLibrary.open(override);
  if (Platform.isAndroid || Platform.isLinux) return DynamicLibrary.open('libscrabble_core.so');
  if (Platform.isIOS) return DynamicLibrary.process();
  if (Platform.isMacOS) return DynamicLibrary.open('libscrabble_core.dylib');
  if (Platform.isWindows) return DynamicLibrary.open('scrabble_core.dll');
  throw UnsupportedError('unsupported platform');
}

class EngineMove {
  EngineMove({
    required this.word,
    required this.row,
    required this.col,
    required this.horizontal,
    required this.score,
    required this.tiles,
  });

  /// Full main word: board letters as on the board, placed tiles uppercase,
  /// placed blanks lowercase.
  final String word;
  final int row;
  final int col;
  final bool horizontal;
  final int score;
  final int tiles;

  factory EngineMove.fromJson(Map<String, dynamic> j) => EngineMove(
        word: j['word'] as String,
        row: j['row'] as int,
        col: j['col'] as int,
        horizontal: j['dir'] == 'H',
        score: j['score'] as int,
        tiles: j['tiles'] as int,
      );

  /// Cells covered by the word, in order.
  List<(int, int)> get cells => [
        for (var i = 0; i < word.length; i++) horizontal ? (row, col + i) : (row + i, col),
      ];

  /// Human-readable position, e.g. "H8 →" (column letter, row number).
  String get position {
    final colLetter = String.fromCharCode('A'.codeUnitAt(0) + col);
    return '$colLetter${row + 1} ${horizontal ? '→' : '↓'}';
  }
}

class EngineResult {
  EngineResult(this.moves, this.total, this.engineMicros, this.wallMicros);
  final List<EngineMove> moves;

  /// Number of legal moves found.
  final int total;

  /// Time spent in the Rust generator.
  final int engineMicros;

  /// Time including the FFI call and JSON decoding.
  final int wallMicros;
}

class EngineException implements Exception {
  EngineException(this.message);
  final String message;
  @override
  String toString() => message;
}

class ScrabbleEngine {
  ScrabbleEngine._(DynamicLibrary lib, this._handle, this.wordCount)
      : _best = lib.lookupFunction<_BestC, _BestD>('scrabble_best_moves_json'),
        _strFree = lib.lookupFunction<_StrFreeC, _StrFreeD>('scrabble_string_free'),
        _free = lib.lookupFunction<_FreeC, _FreeD>('scrabble_engine_free'),
        _valid = lib.lookupFunction<_ValidC, _ValidD>('scrabble_word_valid'),
        _search = lib.lookupFunction<_SearchC, _SearchD>('scrabble_search_json');

  Pointer<Void> _handle;
  final int wordCount;
  final _BestD _best;
  final _StrFreeD _strFree;
  final _FreeD _free;
  final _ValidD _valid;
  final _SearchD _search;

  /// Load a dictionary (bytes of a `.dawg` file). [lang] is "FR" or "EN".
  static ScrabbleEngine load(Uint8List dawg, String lang, {DynamicLibrary? lib}) {
    final l = lib ?? openScrabbleCore();
    final create = l.lookupFunction<_NewC, _NewD>('scrabble_engine_new');
    final count = l.lookupFunction<_CountC, _CountD>('scrabble_engine_word_count');
    final data = malloc<Uint8>(dawg.length);
    final langPtr = lang.toNativeUtf8();
    try {
      data.asTypedList(dawg.length).setAll(0, dawg);
      final handle = create(data, dawg.length, langPtr);
      if (handle == nullptr) throw EngineException('dictionnaire invalide');
      return ScrabbleEngine._(l, handle, count(handle));
    } finally {
      malloc.free(data);
      malloc.free(langPtr);
    }
  }

  /// [board]: 15 lines of 15 chars ('.' empty, 'A'-'Z' tile, 'a'-'z' blank).
  /// [rack]: letters and '?' for blanks.
  EngineResult bestMoves(String board, String rack, {int limit = 10, int bingoBonus = 50}) {
    if (_handle == nullptr) throw EngineException('moteur libéré');
    final sw = Stopwatch()..start();
    final b = board.toNativeUtf8();
    final r = rack.toNativeUtf8();
    Pointer<Utf8> out = nullptr;
    try {
      out = _best(_handle, b, r, limit, bingoBonus);
      if (out == nullptr) throw EngineException('erreur interne du moteur');
      final j = jsonDecode(out.toDartString()) as Map<String, dynamic>;
      if (j['ok'] != true) throw EngineException(j['error'] as String? ?? 'erreur');
      final moves = (j['moves'] as List).map((m) => EngineMove.fromJson(m as Map<String, dynamic>)).toList();
      sw.stop();
      return EngineResult(moves, j['total'] as int, j['micros'] as int, sw.elapsedMicroseconds);
    } finally {
      if (out != nullptr) _strFree(out);
      malloc.free(b);
      malloc.free(r);
    }
  }

  /// Is [word] in the dictionary? Throws on characters other than letters.
  bool isValid(String word) {
    if (_handle == nullptr) throw EngineException('moteur libéré');
    final w = word.toNativeUtf8();
    try {
      final r = _valid(_handle, w);
      if (r < 0) throw EngineException('Lettres A-Z uniquement');
      return r == 1;
    } finally {
      malloc.free(w);
    }
  }

  /// Dictionary search (see [SearchMode]). Joker letters come back lowercase.
  SearchResult search(SearchMode mode, String query, {int limit = 500}) {
    if (_handle == nullptr) throw EngineException('moteur libéré');
    final q = query.toNativeUtf8();
    Pointer<Utf8> out = nullptr;
    try {
      out = _search(_handle, mode.index, q, limit);
      if (out == nullptr) throw EngineException('erreur interne du moteur');
      final j = jsonDecode(out.toDartString()) as Map<String, dynamic>;
      if (j['ok'] != true) throw EngineException(j['error'] as String? ?? 'erreur');
      return SearchResult((j['words'] as List).cast<String>(), j['total'] as int, j['micros'] as int);
    } finally {
      if (out != nullptr) _strFree(out);
      malloc.free(q);
    }
  }

  void dispose() {
    if (_handle != nullptr) {
      _free(_handle);
      _handle = nullptr;
    }
  }
}

/// Order matters: the index is the mode passed to `scrabble_search_json`.
enum SearchMode {
  /// '?' = one letter, '*' = any letters.
  pattern,

  /// Words using every letter of the draw ('?' = joker).
  anagrams,

  /// Every word made from some of the letters.
  subAnagrams,
}

class SearchResult {
  SearchResult(this.words, this.total, this.micros);
  final List<String> words;

  /// Number of matches before the limit.
  final int total;
  final int micros;
}
