import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'package:scrabbleml/main.dart';

void main() {
  testWidgets('shows the sample board, the rack and the actions', (tester) async {
    // Galaxy A40 screen: 1080x2340 px at 3x.
    tester.view.physicalSize = const Size(1080, 2340);
    tester.view.devicePixelRatio = 3;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(const ScrabbleApp());
    expect(find.text('ScrabbleML (test moteur)'), findsOneWidget);
    expect(find.text('Meilleur coup'), findsOneWidget);
    expect(find.widgetWithText(TextField, 'EIRRLSB'), findsOneWidget);
    // Letters of the sample board are drawn on the grid.
    expect(find.text('M'), findsWidgets);
    expect(find.text('★'), findsNothing); // centre is covered by AUREOLA
  });
}
