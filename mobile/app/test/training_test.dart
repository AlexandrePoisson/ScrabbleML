// Shooting mode: storage, the list of views, and labels copied from one view
// of a board to the others (needs the OCR library, see mobile/app/README.md).

import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'package:scrabbleml/ocr.dart';
import 'package:scrabbleml/shot_labeler.dart';
import 'package:scrabbleml/training_page.dart';
import 'package:scrabbleml/training_store.dart';

const pictures = '../../pictures';

List<String> boardOf(String game) {
  final labels = jsonDecode(File('$pictures/labels.json').readAsStringSync()) as Map<String, dynamic>;
  return ((labels['games'] as Map<String, dynamic>)[game] as List).cast<String>();
}

Future<Shot> add(String photo, String position) async {
  final shot = await TrainingStore.addShot(File('$pictures/$photo').readAsBytesSync(), position);
  // Names are times in milliseconds.
  await Future<void>.delayed(const Duration(milliseconds: 3));
  return shot;
}

Future<void> label(Shot shot, List<String> board) => TrainingStore.saveLabel(
  shot,
  width: 1512,
  height: 2016,
  corners: const [(0, 0), (1, 0), (1, 1), (0, 1)],
  readRows: board,
  rows: board,
  probs: List.filled(225, 1),
  turns: 0,
);

void main() {
  late Directory tmp;
  setUp(() {
    tmp = Directory.systemTemp.createTempSync('training');
    TrainingStore.root = tmp;
  });
  tearDown(() {
    TrainingStore.root = null;
    tmp.deleteSync(recursive: true);
  });

  test('keeps views by board and finds the checked board again', () async {
    final a = await add('A40_20261223_185143.jpeg', 'p1');
    await add('A40_20261223_185148.jpeg', 'p1');
    final c = await add('A40_20261223_192113.jpeg', 'p2');
    expect([for (final s in await TrainingStore.shots()) s.position], ['p1', 'p1', 'p2']);
    expect(await TrainingStore.boardOf('p1'), isNull);
    final board = boardOf('game_c_1851');
    await label(a, board);
    expect(await TrainingStore.boardOf('p1'), board);
    expect(await TrainingStore.boardOf('p2'), isNull);
    await TrainingStore.delete(c);
    expect(await TrainingStore.shots(), hasLength(2));
  });

  test('a board with more tiles is another board', () {
    final mid = boardOf('game_c_1851');
    expect(sameBoard(mid, mid), isTrue);
    expect(sameBoard(mid, boardOf('game_c_1840')), isFalse);
    expect(sameBoard(boardOf('game_c_1921'), mid), isFalse);
  });

  testWidgets('lists the views with their state', (tester) async {
    tester.view.physicalSize = const Size(1080, 2340);
    tester.view.devicePixelRatio = 3;
    addTearDown(tester.view.reset);
    await tester.runAsync(() async {
      await label(await add('A40_20261223_185143.jpeg', 'p1'), boardOf('game_c_1851'));
      await add('A40_20261223_192113.jpeg', 'p2');
      await tester.pumpWidget(const MaterialApp(home: TrainingPage()));
      await Future<void>.delayed(const Duration(milliseconds: 300));
    });
    await tester.pump();
    expect(find.textContaining('2 vue(s), 1 prête(s)'), findsOneWidget);
    expect(find.text('Plateau 2'), findsOneWidget);
    expect(find.byIcon(Icons.check_rounded), findsOneWidget);
    expect(find.byIcon(Icons.edit_rounded), findsOneWidget);
  });

  testWidgets('labels the other views of a checked board', (tester) async {
    await tester.runAsync(() async {
      final model = await OcrModel.load();
      final board = boardOf('game_c_1851');
      // Same board from two angles, then after more moves.
      final same = await add('A40_20261223_185148.jpeg', 'p1');
      final turned = await add('A40_20261223_185351.jpeg', 'p1');
      final later = await add('A40_20261223_192113.jpeg', 'p1');
      expect(await labelLike(same, board, model), isTrue);
      expect(await labelLike(turned, board, model), isTrue);
      expect(await labelLike(later, board, model), isFalse);
      expect([for (final s in await TrainingStore.shots()) s.board != null], [true, true, false]);
    });
  }, skip: Platform.environment['SCRABBLE_OCR_LIB'] == null);
}
