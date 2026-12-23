// Labels for the other views of a board once one view has been checked.

import 'ocr.dart';
import 'photo.dart';
import 'training_store.dart';

/// Whether [read] is a reading of [board]: nearly the same squares occupied
/// (a forgotten "board changed" shows there), and most letters the same.
bool sameBoard(List<String> read, List<String> board) {
  var occupied = 0, letters = 0, tiles = 0;
  for (var r = 0; r < 15; r++) {
    for (var c = 0; c < 15; c++) {
      final a = read[r][c], b = board[r][c];
      if ((a == '.') == (b == '.')) occupied++;
      if (b != '.') {
        tiles++;
        if (a == b) letters++;
      }
    }
  }
  // At most 2 squares out of 225: less than most moves add.
  return occupied >= 223 && letters >= 0.7 * tiles;
}

/// Find the grid on [shot], read it, and save [board] as its label if the
/// reading agrees. False when the view has to be checked by hand.
Future<bool> labelLike(Shot shot, List<String> board, OcrModel model) async {
  final (image, photo) = await decodePhoto(await shot.photo.readAsBytes());
  image.dispose();
  final grid = await detectGrid(photo);
  if (grid == null) return false;
  final reading = await readPhoto(model, photo, grid.corners, OcrTarget.board) as BoardReading;
  if (!sameBoard(reading.rows, board)) return false;
  await TrainingStore.saveLabel(
    shot,
    width: photo.width,
    height: photo.height,
    corners: grid.corners,
    readRows: reading.read,
    rows: board,
    probs: reading.probs,
    turns: reading.turns,
    automatic: true,
  );
  return true;
}
