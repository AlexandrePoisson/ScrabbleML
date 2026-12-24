// Reading the rack with the camera: the button next to the field, when a
// reading is accepted, and the native finder on a frame (needs the OCR
// library, see mobile/app/README.md).

import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'package:scrabbleml/game.dart';
import 'package:scrabbleml/main.dart';
import 'package:scrabbleml/ocr.dart';
import 'package:scrabbleml/rack_camera_page.dart';

RackReading reading(String letters, [double p = 0.99]) => RackReading(letters, List.filled(letters.length, p), 1000);

void main() {
  test('a full rack read twice the same way is settled', () {
    final a = RackAgreement()..add(reading('BESGQUH'));
    expect(a.settled, isFalse);
    a.add(reading('BESGQUH'));
    expect(a.settled, isTrue);
  });

  test('a changing, unsure, or partial reading is not', () {
    final a = RackAgreement()
      ..add(reading('BESGQUH'))
      ..add(reading('EESGQUH'));
    expect(a.settled, isFalse);
    a
      ..add(reading('BESGQUH', 0.5))
      ..add(reading('BESGQUH', 0.5));
    expect(a.settled, isFalse);
    a
      ..add(reading('BES'))
      ..add(reading('BES'));
    expect(a.settled, isFalse);
    expect(a.shown?.letters, 'BES');
    a
      ..add(null)
      ..add(null);
    expect(a.shown?.letters, 'BES');
    a.add(null);
    expect(a.shown, isNull);
  });

  testWidgets('the camera button is right of the rack field', (tester) async {
    tester.view.physicalSize = const Size(1080, 2340);
    tester.view.devicePixelRatio = 3;
    addTearDown(tester.view.reset);
    game.rack = 'EIRRLSB';
    addTearDown(game.clear);
    await tester.pumpWidget(const MaterialApp(home: GamePage()));
    final field = tester.getRect(find.widgetWithText(TextField, 'EIRRLSB'));
    final button = tester.getRect(find.byTooltip('Lire le chevalet avec la caméra'));
    expect(button.left, greaterThanOrEqualTo(field.right));
    expect((button.center.dy - field.center.dy).abs(), lessThan(8));
  });

  testWidgets('shows the letters and accepts them', (tester) async {
    var used = 0;
    Widget bar(RackReading? r) => MaterialApp(
      home: Scaffold(body: RackReadingBar(reading: r, onUse: () => used++)),
    );
    await tester.pumpWidget(bar(null));
    await tester.tap(find.text('Utiliser ces lettres'));
    expect(used, 0);
    await tester.pumpWidget(bar(reading('BE?')));
    expect(find.text('?'), findsOneWidget);
    await tester.tap(find.text('Utiliser ces 3 lettre(s)'));
    expect(used, 1);
  });

  test('the finder answers frame after frame', () async {
    final model = OcrModel(
      File('assets/cnn_ocr.onnx').readAsBytesSync(),
      File('assets/cnn_ocr.json').readAsStringSync(),
    );
    final finder = await RackFinder.start(model);
    // A dark table: no rack.
    const w = 640, h = 480;
    final chroma = Uint8List(w * h ~/ 2)..fillRange(0, w * h ~/ 2, 128);
    final frame = YuvFrame(Uint8List(w * h)..fillRange(0, w * h, 30), chroma, chroma, w, h, w, w, 2);
    expect(await finder.find(frame, rotation: 90), isNull);
    expect(await finder.find(frame, rotation: 90), isNull);
    finder.dispose();
  }, skip: Platform.environment['ORT_DYLIB_PATH'] == null ? 'needs ONNX Runtime' : false);
}
