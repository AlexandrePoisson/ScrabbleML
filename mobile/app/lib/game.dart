// The game in progress: it stays when leaving the game page for the home page.

const int boardSize = 15;

class Game {
  /// Rows of squares: '' empty, 'A'-'Z' a tile, 'a'-'z' a blank.
  List<List<String>> board = _emptyBoard();

  /// Letters of the rack, '?' for a blank.
  String rack = '';

  static List<List<String>> _emptyBoard() => List.generate(boardSize, (_) => List.filled(boardSize, ''));

  bool get isEmpty => rack.isEmpty && tilesOnBoard == 0;

  int get tilesOnBoard => board.expand((row) => row).where((c) => c.isNotEmpty).length;

  void clearBoard() => board = _emptyBoard();

  void clear() {
    clearBoard();
    rack = '';
  }
}

final game = Game();
