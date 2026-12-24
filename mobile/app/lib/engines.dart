// The loaded dictionaries, shared by the pages for the app's lifetime.

import 'package:flutter/services.dart';

import 'engine.dart';
import 'settings.dart';

final Map<String, ScrabbleEngine> _engines = {};

Future<ScrabbleEngine> engineFor(DictChoice d) async {
  final cached = _engines[d.asset];
  if (cached != null) return cached;
  final data = await rootBundle.load(d.asset);
  // Another page may have loaded it in the meantime.
  return _engines[d.asset] ??= ScrabbleEngine.load(
    data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes),
    d.lang,
  );
}
