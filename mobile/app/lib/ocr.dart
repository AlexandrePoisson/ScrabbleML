// Dart binding for the board/rack OCR (mobile/rust/scrabble_ocr/src/ffi.rs).
//
// The work runs in a background isolate: the photo is decoded by the
// platform (Flutter's codec, libjpeg-turbo on Android), passed as RGBA
// pixels, and the Rust side warps, cuts and classifies with ONNX Runtime.

import 'dart:async';
import 'dart:convert';
import 'dart:ffi';
import 'dart:io';
import 'dart:isolate';

import 'package:ffi/ffi.dart';
import 'package:flutter/services.dart';

typedef _NewC = Pointer<Void> Function(Pointer<Uint8>, IntPtr, Pointer<Utf8>, Pointer<Utf8>);
typedef _NewD = Pointer<Void> Function(Pointer<Uint8>, int, Pointer<Utf8>, Pointer<Utf8>);
typedef _FreeC = Void Function(Pointer<Void>);
typedef _FreeD = void Function(Pointer<Void>);
typedef _ReadC = Pointer<Utf8> Function(
  Pointer<Void>,
  Pointer<Uint8>,
  Uint32,
  Uint32,
  Uint32,
  Uint32,
  Pointer<Double>,
  Uint32,
  Float,
);
typedef _ReadD = Pointer<Utf8> Function(
  Pointer<Void>,
  Pointer<Uint8>,
  int,
  int,
  int,
  int,
  Pointer<Double>,
  int,
  double,
);
typedef _DetectC = Pointer<Utf8> Function(Pointer<Uint8>, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32);
typedef _DetectD = Pointer<Utf8> Function(Pointer<Uint8>, int, int, int, int, int, int);
typedef _DetectYuvC = Pointer<Utf8> Function(
  Pointer<Uint8>,
  Pointer<Uint8>,
  Pointer<Uint8>,
  Uint32,
  Uint32,
  Uint32,
  Uint32,
  Uint32,
  Uint32,
  Pointer<Double>,
);
typedef _DetectYuvD = Pointer<Utf8> Function(
  Pointer<Uint8>,
  Pointer<Uint8>,
  Pointer<Uint8>,
  int,
  int,
  int,
  int,
  int,
  int,
  Pointer<Double>,
);
typedef _FindRackC = Pointer<Utf8> Function(
  Pointer<Void>,
  Pointer<Uint8>,
  Pointer<Uint8>,
  Pointer<Uint8>,
  Uint32,
  Uint32,
  Uint32,
  Uint32,
  Uint32,
  Uint32,
);
typedef _FindRackD = Pointer<Utf8> Function(
  Pointer<Void>,
  Pointer<Uint8>,
  Pointer<Uint8>,
  Pointer<Uint8>,
  int,
  int,
  int,
  int,
  int,
  int,
);
typedef _SetDictC = Bool Function(Pointer<Void>, Pointer<Uint8>, IntPtr);
typedef _SetDictD = bool Function(Pointer<Void>, Pointer<Uint8>, int);
typedef _StrFreeC = Void Function(Pointer<Utf8>);
typedef _StrFreeD = void Function(Pointer<Utf8>);

/// Opens libscrabble_ocr (bundled in the APK on Android, or the path in
/// SCRABBLE_OCR_LIB for desktop tests). ONNX Runtime is opened first so the
/// Rust side finds it already loaded (onnxruntime-android AAR on Android,
/// ORT_DYLIB_PATH on desktop).
DynamicLibrary openScrabbleOcr() {
  final ort = Platform.environment['ORT_DYLIB_PATH'];
  if (ort != null && ort.isNotEmpty) {
    DynamicLibrary.open(ort);
  } else if (Platform.isAndroid) {
    DynamicLibrary.open('libonnxruntime.so');
  }
  final override = Platform.environment['SCRABBLE_OCR_LIB'];
  if (override != null && override.isNotEmpty) return DynamicLibrary.open(override);
  if (Platform.isAndroid || Platform.isLinux) return DynamicLibrary.open('libscrabble_ocr.so');
  if (Platform.isIOS) return DynamicLibrary.process();
  if (Platform.isMacOS) return DynamicLibrary.open('libscrabble_ocr.dylib');
  if (Platform.isWindows) return DynamicLibrary.open('scrabble_ocr.dll');
  throw UnsupportedError('unsupported platform');
}

class OcrException implements Exception {
  OcrException(this.message);
  final String message;
  @override
  String toString() => message;
}

/// What the OCR read on the board.
class BoardReading {
  BoardReading(this.rows, this.probs, this.micros, this.turns, this.read, this.alts, this.fixed, this.doubtful);

  /// 15 strings of 15 chars: '.' empty, 'A'-'Z', '?' blank tile, after
  /// the dictionary correction.
  final List<String> rows;

  /// What the network read, before the dictionary correction.
  final List<String> read;

  /// The network's 3 best labels per square (225 strings), best first.
  final List<String> alts;

  /// Squares changed by the dictionary correction (row-major indices).
  final Set<int> fixed;

  /// Squares of words still not in the dictionary.
  final Set<int> doubtful;

  /// 225 probabilities, row-major.
  final List<double> probs;

  /// Time spent in Rust (warp, 225 cells, CNN).
  final int micros;

  /// Quarter turns (clockwise) applied so that the letters stand upright.
  final int turns;

  double prob(int r, int c) => probs[r * 15 + c];
}

/// What the OCR read on the rack.
class RackReading {
  RackReading(this.letters, this.probs, this.micros, [this.corners = const []]);

  /// Tiles left to right, '?' for a blank.
  final String letters;
  final List<double> probs;
  final int micros;

  /// Around the tiles in photo or frame pixels, when the OCR found them by
  /// itself ([RackFinder]).
  final List<(double, double)> corners;
}

/// Decoded photo: RGBA pixels as the platform decoded them.
class RgbaPhoto {
  RgbaPhoto(this.rgba, this.width, this.height);
  final Uint8List rgba;
  final int width;
  final int height;
}

/// The model files shipped as assets (mobile/assets/models).
class OcrModel {
  OcrModel(this.onnx, this.json, [this.dictionary]);
  final Uint8List onnx;
  final String json;

  /// A `.dawg` dictionary: the reading is corrected so that its words are
  /// in it. null: no correction.
  final Uint8List? dictionary;

  static Future<OcrModel> load({String? dictionary = 'assets/fr_ods8.dawg'}) async {
    final onnx = await rootBundle.load('assets/cnn_ocr.onnx');
    final json = await rootBundle.loadString('assets/cnn_ocr.json');
    Uint8List? dawg;
    if (dictionary != null) {
      final d = await rootBundle.load(dictionary);
      dawg = d.buffer.asUint8List(d.offsetInBytes, d.lengthInBytes);
    }
    return OcrModel(onnx.buffer.asUint8List(onnx.offsetInBytes, onnx.lengthInBytes), json, dawg);
  }
}

enum OcrTarget { board, rack }

/// Read the board or the rack. [corners] are 4 points (x, y) in photo
/// pixels, any order: the corners of the 15x15 grid, or around the rack
/// tiles. Runs in a background isolate.
Future<Object> readPhoto(OcrModel model, RgbaPhoto photo, List<(double, double)> corners, OcrTarget target) {
  final onnx = TransferableTypedData.fromList([model.onnx]);
  final dict = model.dictionary == null ? null : TransferableTypedData.fromList([model.dictionary!]);
  final pixels = TransferableTypedData.fromList([photo.rgba]);
  final json = model.json;
  final (w, h) = (photo.width, photo.height);
  final flat = [
    for (final c in corners) ...[c.$1, c.$2],
  ];
  return Isolate.run(() {
    final out = _readSync(
      onnx.materialize().asUint8List(),
      json,
      dict?.materialize().asUint8List(),
      pixels.materialize().asUint8List(),
      w,
      h,
      flat,
      target,
    );
    final j = jsonDecode(out) as Map<String, dynamic>;
    if (j['ok'] != true) throw OcrException(j['error'] as String? ?? 'erreur OCR');
    final probs = [for (final p in j['probs'] as List) (p as num).toDouble()];
    if (target == OcrTarget.board) {
      final rows = [for (final r in j['rows'] as List) r as String];
      List<String>? strings(String key) => (j[key] as List?)?.map((e) => e as String).toList();
      Set<int> ints(String key) => {for (final v in (j[key] as List?) ?? const []) v as int};
      return BoardReading(
        rows,
        probs,
        j['micros'] as int,
        j['turns'] as int? ?? 0,
        strings('read') ?? rows,
        strings('alts') ?? [for (var i = 0; i < 225; i++) rows[i ~/ 15][i % 15]],
        ints('fixed'),
        ints('doubtful'),
      );
    }
    return RackReading(j['letters'] as String, probs, j['micros'] as int);
  });
}

String _readSync(
  Uint8List onnx,
  String json,
  Uint8List? dictionary,
  Uint8List rgba,
  int w,
  int h,
  List<double> corners,
  OcrTarget target,
) {
  final lib = openScrabbleOcr();
  final create = lib.lookupFunction<_NewC, _NewD>('scrabble_ocr_new');
  final free = lib.lookupFunction<_FreeC, _FreeD>('scrabble_ocr_free');
  final strFree = lib.lookupFunction<_StrFreeC, _StrFreeD>('scrabble_ocr_string_free');
  final read = lib.lookupFunction<_ReadC, _ReadD>(
    target == OcrTarget.board ? 'scrabble_ocr_read_pixels' : 'scrabble_ocr_read_rack_pixels',
  );

  final model = malloc<Uint8>(onnx.length);
  final info = json.toNativeUtf8();
  final pix = malloc<Uint8>(rgba.length);
  final cs = malloc<Double>(8);
  Pointer<Void> ocr = nullptr;
  Pointer<Utf8> out = nullptr;
  try {
    model.asTypedList(onnx.length).setAll(0, onnx);
    ocr = create(model, onnx.length, info, nullptr);
    if (ocr == nullptr) throw OcrException('impossible de charger le modèle OCR (ONNX Runtime absent ?)');
    if (dictionary != null && target == OcrTarget.board) {
      final setDict = lib.lookupFunction<_SetDictC, _SetDictD>('scrabble_ocr_set_dictionary');
      final d = malloc<Uint8>(dictionary.length);
      try {
        d.asTypedList(dictionary.length).setAll(0, dictionary);
        setDict(ocr, d, dictionary.length);
      } finally {
        malloc.free(d);
      }
    }
    pix.asTypedList(rgba.length).setAll(0, rgba);
    cs.asTypedList(8).setAll(0, corners);
    // max_side 0: full resolution, as the web app (the CNN was trained so).
    out = read(ocr, pix, w, h, w * 4, 4, cs, 0, 0.0);
    if (out == nullptr) throw OcrException('erreur interne OCR');
    return out.toDartString();
  } finally {
    if (out != nullptr) strFree(out);
    if (ocr != nullptr) free(ocr);
    malloc.free(model);
    malloc.free(info);
    malloc.free(pix);
    malloc.free(cs);
  }
}

/// Grid found in a photo: 4 corners (x, y) in photo pixels, clockwise from
/// the top-left as seen, and a quality score (higher is better).
class GridDetection {
  GridDetection(this.corners, this.score, this.micros);
  final List<(double, double)> corners;
  final double score;
  final int micros;
}

/// Find the board's grid. [fineSide] 1600 refines on a larger image (still
/// photo); 0 skips it (camera preview). Returns null when no board is
/// found. Runs in a background isolate.
Future<GridDetection?> detectGrid(RgbaPhoto photo, {int workSide = 800, int fineSide = 1600}) {
  final pixels = TransferableTypedData.fromList([photo.rgba]);
  final (w, h) = (photo.width, photo.height);
  return Isolate.run(() {
    final rgba = pixels.materialize().asUint8List();
    final lib = openScrabbleOcr();
    final detect = lib.lookupFunction<_DetectC, _DetectD>('scrabble_ocr_detect_pixels');
    final strFree = lib.lookupFunction<_StrFreeC, _StrFreeD>('scrabble_ocr_string_free');
    final pix = malloc<Uint8>(rgba.length);
    Pointer<Utf8> out = nullptr;
    try {
      pix.asTypedList(rgba.length).setAll(0, rgba);
      out = detect(pix, w, h, w * 4, 4, workSide, fineSide);
      if (out == nullptr) throw OcrException('erreur interne OCR');
      final j = jsonDecode(out.toDartString()) as Map<String, dynamic>;
      if (j['ok'] != true) return null;
      final c = [for (final v in j['corners'] as List) (v as num).toDouble()];
      return GridDetection(
        [for (var i = 0; i < 4; i++) (c[2 * i], c[2 * i + 1])],
        (j['score'] as num).toDouble(),
        j['micros'] as int,
      );
    } finally {
      if (out != nullptr) strFree(out);
      malloc.free(pix);
    }
  });
}

/// A camera frame in YUV 4:2:0 (three planes, as the camera plugin gives
/// them on Android).
class YuvFrame {
  YuvFrame(this.y, this.u, this.v, this.width, this.height, this.yRowStride, this.uvRowStride, this.uvPixelStride);
  final Uint8List y, u, v;
  final int width, height, yRowStride, uvRowStride, uvPixelStride;
}

/// Grid found in a preview frame; [tracked] when it was followed from the
/// previous frame rather than searched for.
class FrameDetection extends GridDetection {
  FrameDetection(super.corners, super.score, super.micros, this.tracked);
  final bool tracked;
}

/// Finds the grid in preview frames in one long-lived background isolate
/// (the library is opened once). Pass the previous frame's corners to
/// follow the grid, which is several times faster than a full search.
class FrameDetector {
  FrameDetector._(this._isolate, this._requests, this._replies);

  final Isolate _isolate;
  final SendPort _requests;
  final ReceivePort _replies;
  final _queue = <Completer<FrameDetection?>>[];

  static Future<FrameDetector> start() async {
    final replies = ReceivePort();
    final isolate = await Isolate.spawn(_worker, replies.sendPort);
    final events = replies.asBroadcastStream();
    final requests = await events.first as SendPort;
    final d = FrameDetector._(isolate, requests, replies);
    events.listen((msg) {
      if (d._queue.isEmpty) return;
      final c = d._queue.removeAt(0);
      if (msg is String) {
        c.completeError(OcrException(msg));
      } else {
        c.complete(msg as FrameDetection?);
      }
    });
    return d;
  }

  /// Corners in frame pixels, sensor orientation; null when no board.
  Future<FrameDetection?> detect(YuvFrame f, {List<(double, double)>? previous, int workSide = 640}) {
    final c = Completer<FrameDetection?>();
    _queue.add(c);
    _requests.send([
      TransferableTypedData.fromList([f.y]),
      TransferableTypedData.fromList([f.u]),
      TransferableTypedData.fromList([f.v]),
      [f.width, f.height, f.yRowStride, f.uvRowStride, f.uvPixelStride, workSide],
      previous == null
          ? null
          : [
              for (final p in previous) ...[p.$1, p.$2],
            ],
    ]);
    return c.future;
  }

  void dispose() {
    _isolate.kill(priority: Isolate.immediate);
    _replies.close();
    for (final c in _queue) {
      if (!c.isCompleted) c.complete(null);
    }
    _queue.clear();
  }

  static void _worker(SendPort replies) {
    final requests = ReceivePort();
    replies.send(requests.sendPort);
    final lib = openScrabbleOcr();
    final detect = lib.lookupFunction<_DetectYuvC, _DetectYuvD>('scrabble_ocr_detect_yuv420');
    final strFree = lib.lookupFunction<_StrFreeC, _StrFreeD>('scrabble_ocr_string_free');
    requests.listen((msg) {
      final m = msg as List;
      final bytes = [for (var i = 0; i < 3; i++) (m[i] as TransferableTypedData).materialize().asUint8List()];
      final dims = (m[3] as List).cast<int>();
      final prev = (m[4] as List?)?.cast<double>();
      final ptrs = [for (final b in bytes) malloc<Uint8>(b.length)];
      final prevPtr = prev == null ? nullptr : malloc<Double>(8);
      Pointer<Utf8> out = nullptr;
      try {
        for (var i = 0; i < 3; i++) {
          ptrs[i].asTypedList(bytes[i].length).setAll(0, bytes[i]);
        }
        if (prev != null) prevPtr.asTypedList(8).setAll(0, prev);
        out = detect(ptrs[0], ptrs[1], ptrs[2], dims[0], dims[1], dims[2], dims[3], dims[4], dims[5], prevPtr);
        if (out == nullptr) {
          replies.send('erreur interne OCR');
          return;
        }
        final j = jsonDecode(out.toDartString()) as Map<String, dynamic>;
        if (j['ok'] != true) {
          replies.send(null);
          return;
        }
        final c = [for (final v in j['corners'] as List) (v as num).toDouble()];
        replies.send(
          FrameDetection(
            [for (var i = 0; i < 4; i++) (c[2 * i], c[2 * i + 1])],
            (j['score'] as num).toDouble(),
            j['micros'] as int,
            j['tracked'] == true,
          ),
        );
      } catch (e) {
        replies.send('$e');
      } finally {
        if (out != nullptr) strFree(out);
        for (final p in ptrs) {
          malloc.free(p);
        }
        if (prevPtr != nullptr) malloc.free(prevPtr);
      }
    });
  }
}

/// Finds the rack in camera frames and reads it, in one long-lived background
/// isolate that keeps the model loaded.
class RackFinder {
  RackFinder._(this._requests, this._replies);

  final SendPort _requests;
  final ReceivePort _replies;
  final _queue = <Completer<RackReading?>>[];

  static Future<RackFinder> start(OcrModel model) async {
    final replies = ReceivePort();
    await Isolate.spawn(_worker, (
      replies.sendPort,
      TransferableTypedData.fromList([model.onnx]),
      model.json,
    ));
    final events = replies.asBroadcastStream();
    final first = await events.first;
    if (first is! SendPort) {
      replies.close();
      throw OcrException('$first');
    }
    final finder = RackFinder._(first, replies);
    events.listen((msg) {
      if (finder._queue.isEmpty) return;
      final c = finder._queue.removeAt(0);
      if (msg is String) {
        c.completeError(OcrException(msg));
      } else {
        c.complete(msg as RackReading?);
      }
    });
    return finder;
  }

  /// The rack in a frame, corners in frame pixels; null when there is none.
  /// [rotation]: clockwise turn that shows the frame upright (the camera's
  /// sensor orientation).
  Future<RackReading?> find(YuvFrame f, {required int rotation}) {
    final c = Completer<RackReading?>();
    _queue.add(c);
    _requests.send([
      TransferableTypedData.fromList([f.y]),
      TransferableTypedData.fromList([f.u]),
      TransferableTypedData.fromList([f.v]),
      [f.width, f.height, f.yRowStride, f.uvRowStride, f.uvPixelStride, rotation],
    ]);
    return c.future;
  }

  void dispose() {
    // The isolate frees the model after the frame it is reading, and exits.
    _requests.send(null);
    _replies.close();
    for (final c in _queue) {
      c.complete(null);
    }
    _queue.clear();
  }

  static void _worker((SendPort, TransferableTypedData, String) args) {
    final (replies, onnx, json) = args;
    final Pointer<Void> ocr;
    final DynamicLibrary lib;
    try {
      lib = openScrabbleOcr();
      final bytes = onnx.materialize().asUint8List();
      final model = malloc<Uint8>(bytes.length);
      final info = json.toNativeUtf8();
      model.asTypedList(bytes.length).setAll(0, bytes);
      ocr = lib.lookupFunction<_NewC, _NewD>('scrabble_ocr_new')(model, bytes.length, info, nullptr);
      malloc.free(model);
      malloc.free(info);
      if (ocr == nullptr) throw OcrException('impossible de charger le modèle OCR (ONNX Runtime absent ?)');
    } catch (e) {
      replies.send('$e');
      return;
    }
    final find = lib.lookupFunction<_FindRackC, _FindRackD>('scrabble_ocr_find_rack_yuv420');
    final free = lib.lookupFunction<_FreeC, _FreeD>('scrabble_ocr_free');
    final strFree = lib.lookupFunction<_StrFreeC, _StrFreeD>('scrabble_ocr_string_free');
    final requests = ReceivePort();
    replies.send(requests.sendPort);
    requests.listen((msg) {
      if (msg == null) {
        free(ocr);
        requests.close();
        return;
      }
      final m = msg as List;
      final bytes = [for (var i = 0; i < 3; i++) (m[i] as TransferableTypedData).materialize().asUint8List()];
      final dims = (m[3] as List).cast<int>();
      final ptrs = [for (final b in bytes) malloc<Uint8>(b.length)];
      Pointer<Utf8> out = nullptr;
      try {
        for (var i = 0; i < 3; i++) {
          ptrs[i].asTypedList(bytes[i].length).setAll(0, bytes[i]);
        }
        out = find(ocr, ptrs[0], ptrs[1], ptrs[2], dims[0], dims[1], dims[2], dims[3], dims[4], dims[5]);
        if (out == nullptr) throw OcrException('erreur interne OCR');
        final j = jsonDecode(out.toDartString()) as Map<String, dynamic>;
        if (j['ok'] != true) {
          if (j['error'] != 'no rack') throw OcrException(j['error'] as String? ?? 'erreur OCR');
          replies.send(null);
          return;
        }
        List<double> doubles(String key) => [for (final v in j[key] as List) (v as num).toDouble()];
        final c = doubles('corners');
        replies.send(
          RackReading(j['letters'] as String, doubles('probs'), j['micros'] as int, [
            for (var i = 0; i < 4; i++) (c[2 * i], c[2 * i + 1]),
          ]),
        );
      } catch (e) {
        replies.send('$e');
      } finally {
        if (out != nullptr) strFree(out);
        for (final p in ptrs) {
          malloc.free(p);
        }
      }
    });
  }
}
