// Colours and small widgets shared by the pages: everything looks like the
// board (its green, its coloured squares) and its ivory tiles.

import 'package:material_ui/material_ui.dart';

const boardGreen = Color(0xFF1F5A41);

/// The badges of the menus, after the premium squares.
const badgeRed = Color(0xFFC8493F);
const badgeBlue = Color(0xFF2F7DB5);
const badgeAmber = Color(0xFFB9770E);
const badgeGreen = Color(0xFF3B7F5C);
const badgePlum = Color(0xFF86527F);

ThemeData appTheme(Brightness brightness) {
  final light = brightness == Brightness.light;
  final scheme = ColorScheme.fromSeed(seedColor: boardGreen, brightness: brightness);
  final background = light ? const Color(0xFFF7F4EA) : const Color(0xFF111713);
  return ThemeData(
    colorScheme: scheme.copyWith(surface: background),
    appBarTheme: AppBarTheme(backgroundColor: background, scrolledUnderElevation: 0),
    cardTheme: CardThemeData(
      elevation: 0,
      margin: EdgeInsets.zero,
      color: light ? Colors.white : const Color(0xFF1C2620),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(18)),
      clipBehavior: Clip.antiAlias,
    ),
  );
}

/// An ivory tile with its letter and its points.
class LetterTile extends StatelessWidget {
  const LetterTile(this.letter, {super.key, this.points, required this.size});
  final String letter;
  final int? points;
  final double size;

  @override
  Widget build(BuildContext context) {
    const ink = Color(0xFF2B2A24);
    return Container(
      width: size,
      height: size,
      decoration: BoxDecoration(
        gradient: const LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [Color(0xFFFFF8E4), Color(0xFFEBD9AE)],
        ),
        borderRadius: BorderRadius.circular(size * 0.18),
        boxShadow: [
          BoxShadow(color: const Color(0xFFB99F68), offset: Offset(0, size * 0.06)),
          BoxShadow(color: Colors.black38, offset: Offset(0, size * 0.12), blurRadius: size * 0.12),
        ],
      ),
      child: Stack(
        children: [
          Center(
            child: Text(
              letter,
              textScaler: TextScaler.noScaling,
              style: TextStyle(fontSize: size * 0.62, height: 1, fontWeight: FontWeight.w700, color: ink),
            ),
          ),
          if (points != null)
            Positioned(
              right: size * 0.09,
              bottom: size * 0.07,
              child: Text(
                '$points',
                textScaler: TextScaler.noScaling,
                style: TextStyle(fontSize: size * 0.2, height: 1, fontWeight: FontWeight.w600, color: ink),
              ),
            ),
        ],
      ),
    );
  }
}

/// A white icon on a coloured square.
class IconBadge extends StatelessWidget {
  const IconBadge(this.icon, this.color, {super.key, this.size = 48});
  final IconData icon;
  final Color color;
  final double size;

  @override
  Widget build(BuildContext context) => Container(
    width: size,
    height: size,
    decoration: BoxDecoration(
      gradient: LinearGradient(
        begin: Alignment.topLeft,
        end: Alignment.bottomRight,
        colors: [Color.lerp(color, Colors.white, 0.18)!, color],
      ),
      borderRadius: BorderRadius.circular(size * 0.28),
    ),
    child: Icon(icon, color: Colors.white, size: size * 0.56),
  );
}
