// Runs the real Rust library on the desktop VM. Build it first:
//   (cd ../rust/scrabble_core && cargo build --release)
// then: SCRABBLE_CORE_LIB=../rust/scrabble_core/target/release/libscrabble_core.so flutter test
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:scrabbleml/engine.dart';

void main() {
  final lib = Platform.environment['SCRABBLE_CORE_LIB'];
  final skip = (lib == null || lib.isEmpty) ? 'SCRABBLE_CORE_LIB not set' : null;

  test('finds READING on an empty board with the 7-tile bonus', () {
    final e = ScrabbleEngine.load(File('assets/en_small.dawg').readAsBytesSync(), 'EN');
    final empty = List.filled(15, '.' * 15).join('\n');
    final r = e.bestMoves(empty, 'READING', limit: 3);
    expect(r.moves.first.word, 'READING');
    expect(r.moves.first.score, 72);
    expect(r.moves.first.cells, contains((7, 7)));
    expect(e.bestMoves(empty, 'READING', bingoBonus: 0).moves.first.score, 22);
    e.dispose();
  }, skip: skip);

  test('reports invalid boards', () {
    final e = ScrabbleEngine.load(File('assets/en_small.dawg').readAsBytesSync(), 'EN');
    expect(() => e.bestMoves('nope', 'A'), throwsA(isA<EngineException>()));
    e.dispose();
  }, skip: skip);

  test('rejects a corrupt dictionary', () {
    expect(() => ScrabbleEngine.load(utf8.encode('not a dawg'), 'FR'), throwsA(isA<EngineException>()));
  }, skip: skip);

  test('reference positions: never worse than Python (ODS8)', () {
    final fr = ScrabbleEngine.load(File('assets/fr_ods8.dawg').readAsBytesSync(), 'FR');
    expect(fr.wordCount, 402325);
    final cases = (jsonDecode(File('assets/best_moves.json').readAsStringSync())['cases'] as List)
        .cast<Map<String, dynamic>>()
        .where((c) => c['dict'] == 'fr_ods8');
    for (final c in cases) {
      final r = fr.bestMoves(c['board'] as String, c['rack'] as String, limit: 1, bingoBonus: 0);
      final py = c['python_best'] as Map<String, dynamic>;
      expect(r.moves.first.score, greaterThanOrEqualTo(py['score'] as int), reason: c['name'] as String);
    }
    fr.dispose();
  }, skip: skip);
}
