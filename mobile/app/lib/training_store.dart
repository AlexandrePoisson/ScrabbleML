// Debug mode: keep board photos with their corrected reading, to retrain
// the tile CNN later. Each sample is a folder in the app's documents:
//
//   training/<time>/photo.jpg   the photo as read (after the picker's resize)
//   training/<time>/label.json  corners, the CNN's reading, the corrected
//                                board (upright), probabilities, turns
//
// "Exporter" zips them all and opens the Android share sheet. On a PC,
// unzip next to pictures/ and add the entries to pictures/labels.json
// (same format: a game per sample, a photo entry with its corners), then
// `python -m scrabble.photo_dataset`.

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:archive/archive.dart';
import 'package:path_provider/path_provider.dart';
import 'package:share_plus/share_plus.dart';

class TrainingStore {
  /// Debug mode is on for the app's lifetime once switched on.
  static bool debugMode = false;

  static Future<Directory> _dir() async {
    final docs = await getApplicationDocumentsDirectory();
    final d = Directory('${docs.path}/training');
    await d.create(recursive: true);
    return d;
  }

  static Future<int> count() async {
    final d = await _dir();
    return d.listSync().whereType<Directory>().length;
  }

  /// Save one sample. [rows] is the corrected board, upright (15 strings of
  /// 15: '.', 'A'-'Z', '?' for a blank); [readRows] what the CNN read.
  static Future<String> save({
    required Uint8List photo,
    required int width,
    required int height,
    required List<(double, double)> corners,
    required List<String> readRows,
    required List<String> rows,
    required List<double> probs,
    required int turns,
  }) async {
    final d = await _dir();
    final now = DateTime.now();
    String two(int v) => v.toString().padLeft(2, '0');
    final name = '${now.year}${two(now.month)}${two(now.day)}_${two(now.hour)}${two(now.minute)}${two(now.second)}';
    final sample = Directory('${d.path}/$name');
    await sample.create(recursive: true);
    await File('${sample.path}/photo.jpg').writeAsBytes(photo);
    final label = {
      'photo': 'photo.jpg',
      'width': width,
      'height': height,
      'corners': [
        for (final c in corners) ...[c.$1, c.$2],
      ],
      'board': rows,
      'read': readRows,
      'probs': probs,
      'turns': turns,
      'corrected': [
        for (var r = 0; r < 15; r++)
          for (var c = 0; c < 15; c++)
            if (rows[r][c] != readRows[r][c]) [r, c, readRows[r][c], rows[r][c]],
      ],
    };
    await File('${sample.path}/label.json').writeAsString(const JsonEncoder.withIndent(' ').convert(label));
    return name;
  }

  /// Zip all samples and open the share sheet. Returns the number shared.
  static Future<int> export() async {
    final d = await _dir();
    final archive = Archive();
    var n = 0;
    for (final sample in d.listSync().whereType<Directory>()) {
      final name = sample.path.split('/').last;
      for (final f in sample.listSync().whereType<File>()) {
        archive.add(ArchiveFile.bytes('scrabble_training/$name/${f.path.split('/').last}', await f.readAsBytes()));
      }
      n++;
    }
    if (n == 0) return 0;
    final tmp = await getTemporaryDirectory();
    final zip = File('${tmp.path}/scrabble_training.zip');
    await zip.writeAsBytes(ZipEncoder().encodeBytes(archive));
    await SharePlus.instance.share(
      ShareParams(
        files: [XFile(zip.path, mimeType: 'application/zip')],
        text: 'ScrabbleML : $n photo(s) de plateau avec leur lecture corrigée',
      ),
    );
    return n;
  }
}
