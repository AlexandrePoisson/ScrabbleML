// Home, settings and game pages. The searches need the engine library, see
// engine_test.dart.

import 'dart:convert';
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:scrabbleml/game.dart';
import 'package:scrabbleml/main.dart';
import 'package:scrabbleml/settings.dart';

void main() {
  final lib = Platform.environment['SCRABBLE_CORE_LIB'];
  final noEngine = lib == null || lib.isEmpty;
  late Directory tmp;

  setUp(() {
    tmp = Directory.systemTemp.createTempSync('settings');
    AppSettings.root = tmp;
    settings
      ..dict = dicts.first
      ..bingo = true
      ..moveLimit = 10
      ..themeMode = ThemeMode.system;
    game.clear();
  });
  tearDown(() {
    AppSettings.root = null;
    tmp.deleteSync(recursive: true);
  });

  Future<void> start(WidgetTester tester) async {
    // Galaxy A40 screen: 1080x2340 px at 3x.
    tester.view.physicalSize = const Size(1080, 2340);
    tester.view.devicePixelRatio = 3;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(const ScrabbleApp());
  }

  testWidgets('home page leads to a new, empty game', (tester) async {
    await start(tester);
    expect(find.text('Photographier le plateau'), findsOneWidget);
    expect(find.text('Dictionnaire'), findsOneWidget);
    expect(find.text('Continuer la partie'), findsNothing);
    await tester.tap(find.text('Nouvelle partie'));
    await tester.pumpAndSettle();
    expect(find.text('Meilleur coup'), findsOneWidget);
    expect(find.text('★'), findsOneWidget);
  });

  testWidgets('photographing the board opens the reading page', (tester) async {
    await start(tester);
    await tester.tap(find.text('Photographier le plateau'));
    await tester.pumpAndSettle();
    expect(find.text('Prendre une photo du plateau'), findsOneWidget);
  });

  testWidgets('the game is kept, and erased only after a confirmation', (tester) async {
    await start(tester);
    await tester.tap(find.text('Nouvelle partie'));
    await tester.pumpAndSettle();
    await tester.enterText(find.byType(TextField), 'ZOUAVES');
    await tester.pageBack();
    await tester.pumpAndSettle();
    await tester.tap(find.text('Continuer la partie'));
    await tester.pumpAndSettle();
    expect(find.widgetWithText(TextField, 'ZOUAVES'), findsOneWidget);
    await tester.pageBack();
    await tester.pumpAndSettle();

    await tester.tap(find.text('Nouvelle partie'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Annuler'));
    await tester.pumpAndSettle();
    expect(game.rack, 'ZOUAVES');
    await tester.tap(find.text('Nouvelle partie'));
    await tester.pumpAndSettle();
    await tester.tap(find.widgetWithText(FilledButton, 'Nouvelle partie'));
    await tester.pumpAndSettle();
    expect(find.text('Meilleur coup'), findsOneWidget);
    expect(game.isEmpty, isTrue);
  });

  testWidgets('settings change the dictionary, the bonus and the theme', (tester) async {
    await start(tester);
    await tester.tap(find.byTooltip('Réglages'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Bonus de 50 points'));
    await tester.tap(find.text('Dictionnaire'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('English (petit dico de test)'));
    await tester.pumpAndSettle();
    await tester.drag(find.byType(ListView), const Offset(0, -300));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Thème'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Sombre'));
    await tester.pumpAndSettle();
    expect(settings.bingo, isFalse);
    expect(settings.dict.lang, 'EN');
    expect(Theme.of(tester.element(find.text('Thème'))).brightness, Brightness.dark);
  });

  testWidgets('settings show which build is installed', (tester) async {
    const channel = MethodChannel('scrabbleml/build');
    tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
      channel,
      (_) async => {'version': '1.0.0', 'source': 'main · commit ca7f37c', 'date': '24/12/2026 à 11:30'},
    );
    addTearDown(() => tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(channel, null));
    await start(tester);
    await tester.tap(find.byTooltip('Réglages'));
    await tester.pumpAndSettle();
    await tester.drag(find.byType(ListView), const Offset(0, -2000));
    await tester.pumpAndSettle();
    expect(find.text('1.0.0 · main · commit ca7f37c\nCompilée le 24/12/2026 à 11:30'), findsOneWidget);
  });

  testWidgets('changing the bonus searches again', (tester) async {
    // An empty board and 7 letters that make a word.
    game.rack = 'ZOUAVES';
    await start(tester);
    await tester.tap(find.text('Continuer la partie'));
    await tester.pumpAndSettle();
    await tester.runAsync(() async {
      await tester.tap(find.text('Meilleur coup'));
      await Future<void>.delayed(const Duration(milliseconds: 500));
    });
    await tester.pumpAndSettle();
    int best() => int.parse(tester.widget<Text>(find.descendant(of: find.byType(ListTile).first, matching: find.byType(Text)).first).data!);
    final withBonus = best();
    await tester.tap(find.byTooltip('Réglages'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Bonus de 50 points'));
    await tester.pumpAndSettle();
    await tester.pageBack();
    await tester.pumpAndSettle();
    expect(best(), lessThan(withBonus));
  }, skip: noEngine);

  test('settings are saved, and a damaged file gives the defaults', () async {
    final written = AppSettings();
    written.update((s) => s.moveLimit = 5);
    await written.update((s) => s.bingo = false);
    final read = AppSettings();
    await read.load();
    expect((read.moveLimit, read.bingo, read.autoCapture), (5, false, true));

    final file = File('${tmp.path}/settings.json');
    file.writeAsStringSync(jsonEncode({'moveLimit': 7, 'dict': 'gone', 'bingo': 'yes'}));
    final odd = AppSettings();
    await odd.load();
    expect((odd.moveLimit, odd.dict, odd.bingo), (10, dicts.first, true));

    file.writeAsStringSync('{');
    await AppSettings().load();
  });
}
